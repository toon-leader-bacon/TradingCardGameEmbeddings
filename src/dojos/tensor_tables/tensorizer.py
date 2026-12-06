"""Tensorizer: a MetricDeclaration's source -> SplitTables.

The pipeline, batch by batch and game by game: encode the inputs (one per
row) and the label (which picks the examples: drops and fan-out) ->
gather the inputs per example -> assign each example's split (the one
match over SplitRule) -> per split, the tier rule and each input's
policy (card_usability.usable_examples) -> accumulate. Then each split's
examples are concatenated, sorted by game, and the TRAIN label
statistics fitted.

stamp_of gives the TableStamp to look the tables up in the TableStore
before tensorizing; tables builds them. Both read the same opened
source: tables refuses a file that changed in between.
"""

from collections import defaultdict
from typing import Mapping

import numpy as np
import pyarrow as pa

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.stamps import CardSnapshotStamp
from src.dojos.tensor_tables.card_row_index import CardRowIndex
from src.dojos.tensor_tables.card_usability import (
    UsabilityContext,
    UsableExamples,
    anchor_rows_of,
    ranks_of,
    usable_examples,
)
from src.dojos.tensor_tables.column_encoding import EncodingContext, input_encoding_of
from src.dojos.tensor_tables.columns import (
    ByCardTier,
    ByDeck,
    ByGroupColumn,
    ByRow,
    DeckColumn,
)
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.card_tiers import tier_ranks
from src.dojos.tensor_tables.deck_table import DeckTable, DeckTables
from src.dojos.tensor_tables.input_tables import (
    DeckInputTable,
    ExampleLabels,
    InputTable,
    concatenated_tables,
)
from src.dojos.tensor_tables.label_encoding import EncodedLabels, label_encoding_of
from src.dojos.tensor_tables.metric_declaration import MetricDeclaration
from src.dojos.tensor_tables.metric_source import MetricSource
from src.dojos.tensor_tables.split_assignment import hashed, tier_split_codes
from src.dojos.tensor_tables.split_tables import (
    NO_COUNTS,
    ExampleTable,
    InputCounts,
    SplitTables,
    TensorizeReport,
)
from src.dojos.tensor_tables.table_stamp import TableStamp
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import NO_SPLIT, SPLIT_ORDER, Split

# The version of the tables' layout and meaning; bumped when either changes
TENSORIZER_VERSION = 1


class Tensorizer:
    """Builds a run's metric tables: one per declaration."""

    def __init__(
        self,
        card_rows: CardRowIndex,
        card_snapshots: Mapping[GameId, CardSnapshot],
        deck_tables: DeckTables,
        holdout: HoldoutSpec,
    ) -> None:
        """Inputs: card_rows (the run's index), card_snapshots (every run
            game's: stamps, Unknown rows and tiers), deck_tables (the run's
            shared registry), holdout.
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> Tensorizer(CardRowIndex.of(snapshots), snapshots, deck_tables, holdout)
        """
        self._card_rows = card_rows
        self._card_snapshots = card_snapshots
        self._deck_tables = deck_tables
        self._holdout = holdout
        self._tier_ranks: dict[GameId, np.ndarray] = {}
        self._sources: dict[str, MetricSource] = {}

    def stamp_of(self, declaration: MetricDeclaration) -> TableStamp:
        """What declaration's tables depend on: the source's version, the
        card snapshot stamps of its run games, the deck snapshot stamps of
        its deck sources, the holdout, the declaration's fingerprint and
        TENSORIZER_VERSION.

        Inputs: declaration.
        Output: TableStamp.
        Side effects: opens the source (kept for tables); builds the deck
            tables its deck inputs read (DeckTables.table_of).
        Exceptions: as MetricSource.open and DeckTables.table_of.

        Example:
            >>> store.tables_for(name, tensorizer.stamp_of(d), SplitTables, ...)
        """
        source = MetricSource.open(declaration, self._card_stamps())
        self._sources[declaration.fingerprint()] = source

        # Card and deck snapshot stamps of what the tables index
        deck_sources = set(self._deck_sources_of(declaration, source).values())
        return TableStamp(
            source_version=source.version,
            card_snapshots={
                game: self._card_snapshots[game].stamp for game in source.games
            },
            deck_snapshots={
                deck_source: self._deck_tables.table_of(deck_source).stamp
                for deck_source in deck_sources
            },
            holdout=self._holdout.to_json(),
            declaration=declaration.fingerprint(),
            builder_version=TENSORIZER_VERSION,
        )

    def tables(self, declaration: MetricDeclaration) -> SplitTables:
        """declaration's examples, tensorized.

        Inputs: declaration.
        Output: SplitTables, each split's examples sorted by game.
        Side effects: streams the source once; builds the deck tables its
            deck inputs read.
        Exceptions: as MetricSource.open and batches; ValueError if the
            file changed since stamp_of, for a column an encoder cannot
            read, or when no example survives in any split.

        Example:
            >>> tensorizer.tables(declaration).splits[Split.TRAIN].count
            181220
        """
        source = self._current_source(declaration)
        deck_sources = self._deck_sources_of(declaration, source)
        accumulator = _ExampleAccumulator(declaration)

        # Each batch, game by game
        for batch in source.batches():
            first_row = accumulator.count_rows_read(batch.num_rows)
            for game, rows, row_numbers in self._rows_by_game(
                batch, declaration, source.games, first_row, accumulator
            ):
                deck_table = self._deck_table_of(deck_sources, game)
                self._add_game_rows(
                    declaration, game, rows, row_numbers, deck_table, accumulator
                )

        # Per split tables, then TRAIN statistics
        splits = {split: accumulator.table_of(split) for split in SPLIT_ORDER}
        statistics = label_encoding_of(declaration.label).statistics(
            splits[Split.TRAIN].labels
        )
        by_input = {
            column.name: dict(deck_sources)
            for column in declaration.inputs
            if isinstance(column.encoder, DeckColumn)
        }
        return SplitTables(splits, by_input, statistics, accumulator.report())

    def _add_game_rows(
        self,
        declaration: MetricDeclaration,
        game: GameId,
        rows: pa.RecordBatch,
        row_numbers: np.ndarray,
        deck_table: DeckTable | None,
        accumulator: "_ExampleAccumulator",
    ) -> None:
        """One game's rows of a batch through the pipeline into accumulator.

        Inputs: declaration, game, rows, row_numbers (int64, each row's
            place in the file), deck_table (the game's, for deck inputs),
            accumulator.
        Output: none. Side effects: adds to accumulator.
        Exceptions: as the encoders.
        """
        context = EncodingContext(game, self._card_rows, deck_table)

        # Encode: inputs per row, then the label picks the examples
        raw = {
            column.name: input_encoding_of(column, declaration.inputs).encoded(
                rows, context
            )
            for column in declaration.inputs
        }
        encoded = label_encoding_of(declaration.label).encoded(rows, raw, context)
        accumulator.count_label_dropped(encoded.candidates - len(encoded.source_rows))
        examples = {
            name: table.gathered(encoded.source_rows) for name, table in raw.items()
        }

        # Each example's split, then each split's usable examples
        codes = self._split_codes(
            declaration, game, rows, row_numbers, examples, encoded, deck_table
        )
        accumulator.count_unsplit(int(np.count_nonzero(codes == NO_SPLIT)))
        for code, split in enumerate(SPLIT_ORDER):
            chosen = np.flatnonzero(codes == code)
            if len(chosen) == 0:
                continue
            context_of_split = UsabilityContext.of(
                split,
                self._tier_ranks_of(game),
                self._holdout,
                self._card_snapshots[game].unknown_index,
                deck_table,
            )
            usable = usable_examples(
                declaration,
                {name: table.gathered(chosen) for name, table in examples.items()},
                encoded.labels.gathered(chosen),
                context_of_split,
            )
            accumulator.add(split, game, usable)

    def _split_codes(
        self,
        declaration: MetricDeclaration,
        game: GameId,
        rows: pa.RecordBatch,
        row_numbers: np.ndarray,
        examples: Mapping[str, InputTable],
        encoded: EncodedLabels,
        deck_table: DeckTable | None,
    ) -> np.ndarray:
        """Each example's split code under the declaration's rule (the one
        match over SplitRule).

        Inputs: declaration, game, rows (for a group column),
            row_numbers (each batch row's file row), examples (inputs per
            example), encoded (labels and each example's batch row),
            deck_table.
        Output: uint8 [examples]. Side effects: none.
        Exceptions: UnknownDeckSplitError for a hashed rule under a
            holdout without deck split ratios.
        """
        rule = declaration.split_rule
        labels, source_rows = encoded.labels, encoded.source_rows
        match rule:
            case ByCardTier():
                anchors = anchor_rows_of(declaration, examples, labels)
                ranks = ranks_of(anchors, self._tier_ranks_of(game))
                return tier_split_codes(ranks)
            case ByDeck():
                decks = examples[rule.input]
                assert isinstance(decks, DeckInputTable) and deck_table is not None
                known = decks.deck_ids >= 0
                codes = deck_table.split_codes[np.where(known, decks.deck_ids, 0)]
                return np.where(known, codes, NO_SPLIT).astype(np.uint8)
            case ByRow():
                hashes = hashed(row_numbers[source_rows], rule.seed)
                return self._holdout.split_codes_of(hashes, game)
            case ByGroupColumn():
                values = rows.column(rule.column).take(pa.array(source_rows))
                hashes = hashed(values, self._holdout.seed)
                return self._holdout.split_codes_of(hashes, game)

    def _current_source(self, declaration: MetricDeclaration) -> MetricSource:
        """declaration's source, opened now; the same version stamp_of saw,
        when it was called.

        Inputs: declaration. Output: MetricSource. Side effects: reads the
            footer. Exceptions: as MetricSource.open; ValueError if the
            file changed since stamp_of.
        """
        source = MetricSource.open(declaration, self._card_stamps())
        stamped = self._sources.get(declaration.fingerprint())
        if stamped is not None and stamped.version != source.version:
            raise ValueError(
                f"{declaration.name}: the metric file changed between stamp_of and "
                "tables; rerun"
            )
        return source

    def _card_stamps(self) -> dict[GameId, CardSnapshotStamp]:
        """The run's card snapshot stamps by game.

        Inputs: none. Output: dict. Side effects: none. Exceptions: none.
        """
        return {game: snapshot.stamp for game, snapshot in self._card_snapshots.items()}

    def _deck_sources_of(
        self, declaration: MetricDeclaration, source: MetricSource
    ) -> dict[GameId, DeckSourceId]:
        """Per run game of the source, the deck source its footer names
        (empty without deck inputs).

        Inputs: declaration, source. Output: dict. Side effects: none.
        Exceptions: none (the source checked the boxes).
        """
        if not declaration.deck_inputs():
            return {}
        return {
            game: DeckSourceId(game, source.footer.deck_boxes[game])
            for game in source.games
        }

    def _deck_table_of(
        self, deck_sources: Mapping[GameId, DeckSourceId], game: GameId
    ) -> DeckTable | None:
        """game's deck table, or None without deck inputs.

        Inputs: deck_sources, game. Output: DeckTable or None.
        Side effects: may build the table. Exceptions: as table_of.
        """
        source = deck_sources.get(game)
        return None if source is None else self._deck_tables.table_of(source)

    def _tier_ranks_of(self, game: GameId) -> np.ndarray:
        """game's card rows' tier ranks, computed once.

        Inputs: game. Output: uint8 [card rows]. Side effects: caches.
        Exceptions: none.
        """
        if game not in self._tier_ranks:
            self._tier_ranks[game] = tier_ranks(
                self._card_snapshots[game], self._holdout
            )
        return self._tier_ranks[game]

    def _rows_by_game(
        self,
        batch: pa.RecordBatch,
        declaration: MetricDeclaration,
        games: tuple[GameId, ...],
        first_row: int,
        accumulator: "_ExampleAccumulator",
    ) -> list[tuple[GameId, pa.RecordBatch, np.ndarray]]:
        """batch's rows per run game, with their file row numbers; rows of
        other games are counted and skipped.

        Inputs: batch, declaration (its source's game or game column),
            games (the run's in the file), first_row (the batch's first
            file row), accumulator (counts other games).
        Output: list of (game, its rows, int64 row numbers).
        Side effects: counts. Exceptions: none.
        """
        numbers = np.arange(first_row, first_row + batch.num_rows, dtype=np.int64)
        game = declaration.source.game
        if game is not None:
            return [(game, batch, numbers)]

        # A multi-game file: each row's game from the game column
        assert declaration.source.game_column is not None
        names = batch.column(declaration.source.game_column).to_numpy(
            zero_copy_only=False
        )
        result = []
        claimed = np.zeros(batch.num_rows, dtype=bool)
        for run_game in games:
            mask = names == run_game.value
            claimed |= mask
            if mask.any():
                result.append((run_game, batch.filter(pa.array(mask)), numbers[mask]))
        accumulator.count_other_games(int(np.count_nonzero(~claimed)))
        return result


class _ExampleAccumulator:
    """Collects one declaration's usable examples per split and game, and
    the report's counts. Private - its single user is Tensorizer.tables.
    """

    def __init__(self, declaration: MetricDeclaration) -> None:
        """Inputs: declaration. Output: none. Side effects: none.
        Exceptions: none."""
        self._rows_read = 0
        self._other_games = 0
        self._label_dropped = 0
        self._unsplit = 0
        self._names = [column.name for column in declaration.inputs]
        self._parts: dict[Split, dict[GameId, list[UsableExamples]]] = {
            split: defaultdict(list) for split in SPLIT_ORDER
        }
        self._counts: dict[str, dict[Split, InputCounts]] = {
            name: {split: NO_COUNTS for split in SPLIT_ORDER} for name in self._names
        }
        self._examples = {split: 0 for split in SPLIT_ORDER}
        self._template: UsableExamples | None = None

    def count_rows_read(self, rows: int) -> int:
        """Count a batch's rows read; return the batch's first file row.

        Inputs: rows. Output: int. Side effects: counts. Exceptions: none.
        """
        first_row = self._rows_read
        self._rows_read += rows
        return first_row

    def count_other_games(self, rows: int) -> None:
        """Count rows of games outside the run. Inputs: rows. Output: none.
        Side effects: counts. Exceptions: none."""
        self._other_games += rows

    def count_label_dropped(self, examples: int) -> None:
        """Count candidate examples the label dropped. Inputs: examples.
        Output: none. Side effects: counts. Exceptions: none."""
        self._label_dropped += examples

    def count_unsplit(self, examples: int) -> None:
        """Count examples no split holds. Inputs: examples. Output: none.
        Side effects: counts. Exceptions: none."""
        self._unsplit += examples

    def add(self, split: Split, game: GameId, usable: UsableExamples) -> None:
        """One game's usable examples of split, and their counts.

        Inputs: split, game, usable. Output: none.
        Side effects: appends; counts. Exceptions: none.
        """
        for name, counts in usable.counts.items():
            self._counts[name][split] = self._counts[name][split].plus(counts)
        self._examples[split] += usable.example_count
        if usable.example_count:
            self._parts[split][game].append(usable)
            if self._template is None:
                self._template = usable

    def table_of(self, split: Split) -> ExampleTable:
        """split's examples as one ExampleTable, games in GameId order (an
        empty table of the same kinds when it has none).

        Inputs: split. Output: ExampleTable.
        Side effects: releases the split's parts.
        Exceptions: ValueError when no split has any example.
        """
        if self._template is None:
            raise ValueError(
                "no example survived in any split; check the report's counts"
            )
        parts: list[UsableExamples] = []
        game_ranges: dict[GameId, tuple[int, int]] = {}

        # Games in GameId order, each a contiguous range
        for game in sorted(self._parts[split]):
            start = sum(part.example_count for part in parts)
            parts.extend(self._parts[split][game])
            game_ranges[game] = (start, sum(part.example_count for part in parts))
        self._parts[split] = defaultdict(list)
        if not parts:
            parts = [_emptied(self._template)]

        inputs = {
            name: concatenated_tables([part.inputs[name] for part in parts])
            for name in self._names
        }
        labels = ExampleLabels.concatenated([part.labels for part in parts])
        return ExampleTable(inputs, labels, game_ranges)

    def report(self) -> TensorizeReport:
        """The TensorizeReport of everything added.

        Inputs: none. Output: TensorizeReport. Side effects: none.
        Exceptions: none.
        """
        return TensorizeReport(
            self._rows_read,
            self._other_games,
            self._label_dropped,
            self._unsplit,
            self._counts,
            dict(self._examples),
        )


def _emptied(usable: UsableExamples) -> UsableExamples:
    """usable with no examples, its tables' kinds kept.

    Private helper - single caller is _ExampleAccumulator.table_of.
    Inputs: usable. Output: UsableExamples. Side effects: none.
    Exceptions: none.
    """
    none = np.zeros(0, dtype=np.int64)
    return UsableExamples(
        {name: table.gathered(none) for name, table in usable.inputs.items()},
        usable.labels.gathered(none),
        {},
    )
