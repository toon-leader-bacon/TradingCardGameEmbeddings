"""SplitTables: a metric declaration's examples as typed per-split tables
(input_tables.py), with the deck sources their deck ids index, TRAIN
label statistics and a TensorizeReport. A StoredTable (table_store.py):
one .npz of arrays plus a JSON header.

Every per-example array of an ExampleTable can be gathered for any set
of example ids into a smaller ExampleTable of the same types
(ExampleTable.gathered), so a StageManager slice brings an example's
inputs and labels together. Deck inputs keep their deck ids into the
shared DeckTable. Arrays live on the host; a dojo copies them to the
device.
"""

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Self

import numpy as np

from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.input_tables import (
    INPUT_TABLE_KINDS,
    ExampleLabels,
    InputTable,
)
from src.schema.game_id import GameId
from src.schema.splits import Split

# The layout of saved tables; bumped when it changes
SPLIT_TABLES_VERSION = 1

_ARRAYS_FILE = "arrays.npz"
_HEADER_FILE = "header.json"

# Separates split, input and field in an array's key (names may hold ".")
_KEY_SEPARATOR = "|"
_LABELS = "labels"


@dataclass(frozen=True, eq=False)
class ExampleTable:
    """One split's examples, sorted by game.

    inputs: by input name. labels: one per example.
    game_ranges: per game with examples, its [start, stop), in GameId
        order.
    """

    inputs: Mapping[str, InputTable]
    labels: ExampleLabels
    game_ranges: Mapping[GameId, tuple[int, int]]

    @property
    def count(self) -> int:
        """Examples (the labels' length). Inputs: none. Output: int.
        Side effects: none. Exceptions: none.

        Example:
            >>> table.count
            812
        """
        return len(self.labels.values)

    def gathered(self, example_ids: np.ndarray) -> "ExampleTable":
        """The examples example_ids, in ascending id order, as a smaller
        table of the same types (lists re-packed).

        Inputs: example_ids (integers [k], distinct, in [0, count)).
        Output: ExampleTable of k examples; game_ranges recomputed.
        Side effects: none (new arrays).
        Exceptions: ValueError for an id outside [0, count) or a repeat.

        Example:
            >>> table.gathered(np.array([4, 0])).count
            2
        """
        ids = _sorted_distinct_ids(example_ids, self.count)

        # Each input and the labels, gathered by the same ids
        inputs = {name: table.gathered(ids) for name, table in self.inputs.items()}
        return ExampleTable(
            inputs,
            self.labels.gathered(ids),
            _game_ranges_of(self.game_ranges, ids),
        )


class InputCounts(NamedTuple):
    """One input's card references on one split, after the split was
    assigned, over the examples still alive when its stage ran (the
    anchor's tier rule, then each input in declaration order): usable
    (usable references, including those of examples a later stage
    drops), unknown (no card row or deck), hidden (tier not visible to
    the split), off_tier (an anchor not of the split's tier), and
    examples_dropped, the examples this stage dropped (by policy,
    max_missing_fraction, min_cards, the tier rule, or for a pick's
    options a removed pick or too few options left). Each example is
    dropped by exactly one stage."""

    usable: int
    unknown: int
    hidden: int
    off_tier: int
    examples_dropped: int

    def plus(self, other: "InputCounts") -> "InputCounts":
        """Field-wise sum.

        Inputs: other. Output: InputCounts. Side effects: none.
        Exceptions: none.

        Example:
            >>> InputCounts(1, 0, 0, 0, 0).plus(InputCounts(1, 1, 0, 0, 1))
            InputCounts(usable=2, unknown=1, hidden=0, off_tier=0, examples_dropped=1)
        """
        return InputCounts(*(mine + theirs for mine, theirs in zip(self, other)))


NO_COUNTS = InputCounts(0, 0, 0, 0, 0)


class TensorizeReport(NamedTuple):
    """What tensorizing kept and dropped.

    rows_read: source rows read. other_games: rows of games outside the
        run. label_dropped: candidate examples the label dropped (null,
        unmatched, too few options; a many pick list's candidates are
        its picks). unsplit: examples the split rule could not place
        (an unknown anchor under ByCardTier, an unknown deck under
        ByDeck). inputs: per input and split, InputCounts.
        examples: per split, examples kept.
    """

    rows_read: int
    other_games: int
    label_dropped: int
    unsplit: int
    inputs: Mapping[str, Mapping[Split, InputCounts]]
    examples: Mapping[Split, int]


@dataclass(frozen=True)
class LabelStatistics:
    """TRAIN label statistics, for the readouts' scaling and baselines.

    count: TRAIN examples. mean, std: of a FloatLabel's values
        (population std; 0 for a constant label: a regression readout
        refuses it), else None. class_weights: per class or dimension,
        TRAIN weight (class counts; summed multi-hot or distribution
        rows; observed buckets), else None.
    """

    count: int
    mean: float | None
    std: float | None
    class_weights: tuple[float, ...] | None


@dataclass(frozen=True)
class SplitTables:
    """One declaration's tables. Satisfies StoredTable.

    splits: per split, its examples. deck_sources: per deck input, per
        game, the deck source its deck ids index. statistics: TRAIN's.
    report: what tensorizing kept and dropped.
    """

    splits: Mapping[Split, ExampleTable]
    deck_sources: Mapping[str, Mapping[GameId, DeckSourceId]]
    statistics: LabelStatistics
    report: TensorizeReport

    def of_games(
        self,
        games: frozenset[GameId],
        statistics_of: Callable[[ExampleLabels], LabelStatistics],
    ) -> "SplitTables":
        """These tables with only games' examples and deck sources, the
        TRAIN statistics refit over what is left (the report is kept: it
        describes the tensorizing).

        Inputs: games, statistics_of (the label's encoding's statistics,
            label_encoding.LabelEncoding.statistics).
        Output: SplitTables (self when every game is kept).
        Side effects: none (new arrays). Exceptions: none.

        Example:
            >>> tables.of_games(frozenset({GameId.MTG}), encoding.statistics).splits
        """
        if all(
            game in games
            for table in self.splits.values()
            for game in table.game_ranges
        ):
            return self
        splits = {
            split: _of_games(table, games) for split, table in self.splits.items()
        }
        deck_sources = {
            name: {game: source for game, source in by_game.items() if game in games}
            for name, by_game in self.deck_sources.items()
        }
        statistics = statistics_of(splits[Split.TRAIN].labels)
        return SplitTables(splits, deck_sources, statistics, self.report)

    def save(self, path: Path) -> None:
        """Write the tables to the directory path: arrays.npz (every
        array, keyed split|input|field) and header.json (layout version,
        counts, game ranges, input kinds, deck sources, statistics,
        report).

        Inputs: path (absent or empty; created).
        Output: none. Side effects: writes two files.
        Exceptions: OSError on a write failure.

        Example:
            >>> tables.save(staging / "table")
        """
        path.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        splits: dict[str, Any] = {}

        # Each split's arrays, and its shape in the header
        for split, table in self.splits.items():
            splits[split.value] = _split_header(table)
            arrays.update(_split_arrays(split, table))

        header = {
            "version": SPLIT_TABLES_VERSION,
            "splits": splits,
            "deck_sources": _deck_sources_json(self.deck_sources),
            "statistics": dataclasses.asdict(self.statistics),
            "report": _report_json(self.report),
        }
        np.savez(path / _ARRAYS_FILE, **arrays)  # type: ignore[arg-type]
        (path / _HEADER_FILE).write_text(json.dumps(header, sort_keys=True))

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read tables save wrote.

        Inputs: path. Output: SplitTables.
        Side effects: reads two files (the arrays fully).
        Exceptions: OSError if missing; ValueError for another layout
            version or a malformed file (the store then rebuilds).

        Example:
            >>> SplitTables.load(entry / "table").splits[Split.TRAIN].count
            181220
        """
        header = json.loads((path / _HEADER_FILE).read_text())
        if (
            not isinstance(header, dict)
            or header.get("version") != SPLIT_TABLES_VERSION
        ):
            raise ValueError(
                f"{path}: not split tables of layout {SPLIT_TABLES_VERSION}"
            )

        # A malformed header or a missing array is a ValueError: rebuild
        try:
            with np.load(path / _ARRAYS_FILE, allow_pickle=False) as stored:
                arrays = {key: stored[key] for key in stored.files}
            splits = {
                Split(name): _split_of(Split(name), shape, arrays)
                for name, shape in header["splits"].items()
            }
            return cls(
                splits,
                _deck_sources_of(header["deck_sources"]),
                _statistics_of(header["statistics"]),
                _report_of(header["report"]),
            )
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"{path}: malformed split tables ({error!r})") from error


def _sorted_distinct_ids(example_ids: np.ndarray, count: int) -> np.ndarray:
    """example_ids sorted, checked distinct and in [0, count).

    Private helper - single caller is ExampleTable.gathered.
    Inputs: example_ids, count. Output: int64 [k], ascending.
    Side effects: none. Exceptions: ValueError.
    """
    result = np.sort(np.asarray(example_ids, dtype=np.int64))
    if len(result) and (result[0] < 0 or result[-1] >= count):
        raise ValueError(f"example ids must lie in [0, {count})")
    if len(result) > 1 and bool(np.any(result[1:] == result[:-1])):
        raise ValueError("example ids must be distinct")
    return result


def _game_ranges_of(
    ranges: Mapping[GameId, tuple[int, int]], ids: np.ndarray
) -> dict[GameId, tuple[int, int]]:
    """Each game's range among the sorted ids (games keep their order).

    Private helper - single caller is ExampleTable.gathered.
    Inputs: ranges (the source table's), ids (sorted).
    Output: dict of the games with kept examples. Side effects: none.
    Exceptions: none.
    """
    result: dict[GameId, tuple[int, int]] = {}
    for game, (start, stop) in ranges.items():
        first = int(np.searchsorted(ids, start))
        last = int(np.searchsorted(ids, stop))
        if last > first:
            result[game] = (first, last)
    return result


def _split_header(table: ExampleTable) -> dict[str, Any]:
    """One split's header part: count, game ranges, each input's kind,
    whether labels carry a mask.

    Private helper - single caller is SplitTables.save.
    Inputs: table. Output: JSON-ready dict. Side effects: none.
    Exceptions: none.
    """
    return {
        "game_ranges": {
            game.value: list(span) for game, span in table.game_ranges.items()
        },
        "inputs": {
            name: input_table.KIND for name, input_table in table.inputs.items()
        },
        "has_mask": table.labels.mask is not None,
    }


def _split_arrays(split: Split, table: ExampleTable) -> dict[str, np.ndarray]:
    """One split's arrays keyed split|input|field and split|labels|field.

    Private helper - single caller is SplitTables.save.
    Inputs: split, table. Output: dict. Side effects: none.
    Exceptions: none.
    """
    result: dict[str, np.ndarray] = {}
    for name, input_table in table.inputs.items():
        for field, array in input_table.arrays().items():
            result[_key(split, name, field)] = array
    result[_key(split, _LABELS, "values")] = table.labels.values
    if table.labels.mask is not None:
        result[_key(split, _LABELS, "mask")] = table.labels.mask
    return result


def _split_of(
    split: Split, shape: Any, arrays: Mapping[str, np.ndarray]
) -> ExampleTable:
    """One split rebuilt from its header part and the arrays.

    Private helper - single caller is SplitTables.load.
    Inputs: split, shape (its header part), arrays.
    Output: ExampleTable. Side effects: none.
    Exceptions: KeyError, TypeError for a malformed part (load turns
        them into ValueError).
    """
    inputs: dict[str, InputTable] = {}
    for name, kind in shape["inputs"].items():
        prefix = _key(split, name, "")
        fields = {
            key.removeprefix(prefix): array
            for key, array in arrays.items()
            if key.startswith(prefix)
        }
        inputs[name] = INPUT_TABLE_KINDS[kind].from_arrays(fields)
    mask = arrays[_key(split, _LABELS, "mask")] if shape["has_mask"] else None
    labels = ExampleLabels(arrays[_key(split, _LABELS, "values")], mask)
    game_ranges = {
        GameId(game): (int(span[0]), int(span[1]))
        for game, span in shape["game_ranges"].items()
    }
    return ExampleTable(inputs, labels, game_ranges)


def _key(split: Split, name: str, field: str) -> str:
    """An array's key in arrays.npz.

    Private helper - callers are _split_arrays and _split_of.
    Inputs: split, name (an input or "labels"), field ("" for a prefix).
    Output: str. Side effects: none. Exceptions: none.
    """
    return _KEY_SEPARATOR.join((split.value, name, field))


def _deck_sources_json(
    deck_sources: Mapping[str, Mapping[GameId, DeckSourceId]],
) -> dict[str, dict[str, str]]:
    """deck_sources as {input: {game: box}}.

    Private helper - single caller is SplitTables.save.
    Inputs: deck_sources. Output: dict. Side effects: none.
    Exceptions: none.
    """
    return {
        name: {game.value: source.box for game, source in by_game.items()}
        for name, by_game in deck_sources.items()
    }


def _deck_sources_of(payload: Any) -> dict[str, dict[GameId, DeckSourceId]]:
    """The deck sources _deck_sources_json wrote.

    Private helper - single caller is SplitTables.load.
    Inputs: payload. Output: dict. Side effects: none.
    Exceptions: KeyError, TypeError, ValueError for a malformed payload.
    """
    return {
        name: {
            GameId(game): DeckSourceId(GameId(game), box)
            for game, box in by_game.items()
        }
        for name, by_game in payload.items()
    }


def _report_json(report: TensorizeReport) -> dict[str, Any]:
    """report as JSON-ready data.

    Private helper - single caller is SplitTables.save.
    Inputs: report. Output: dict. Side effects: none. Exceptions: none.
    """
    return {
        "rows_read": report.rows_read,
        "other_games": report.other_games,
        "label_dropped": report.label_dropped,
        "unsplit": report.unsplit,
        "inputs": {
            name: {split.value: list(counts) for split, counts in by_split.items()}
            for name, by_split in report.inputs.items()
        },
        "examples": {split.value: count for split, count in report.examples.items()},
    }


def _report_of(payload: Any) -> TensorizeReport:
    """The report _report_json wrote.

    Private helper - single caller is SplitTables.load.
    Inputs: payload. Output: TensorizeReport. Side effects: none.
    Exceptions: KeyError, TypeError, ValueError for a malformed payload.
    """
    inputs = {
        name: {Split(split): InputCounts(*counts) for split, counts in by_split.items()}
        for name, by_split in payload["inputs"].items()
    }
    examples = {
        Split(split): int(count) for split, count in payload["examples"].items()
    }
    return TensorizeReport(
        int(payload["rows_read"]),
        int(payload["other_games"]),
        int(payload["label_dropped"]),
        int(payload["unsplit"]),
        inputs,
        examples,
    )


def _statistics_of(payload: Any) -> LabelStatistics:
    """The statistics save wrote.

    Private helper - single caller is SplitTables.load.
    Inputs: payload. Output: LabelStatistics. Side effects: none.
    Exceptions: KeyError, TypeError for a malformed payload.
    """
    weights = payload["class_weights"]
    return LabelStatistics(
        int(payload["count"]),
        payload["mean"],
        payload["std"],
        None if weights is None else tuple(float(weight) for weight in weights),
    )


def _of_games(table: ExampleTable, games: frozenset[GameId]) -> ExampleTable:
    """table's examples of games (their ranges are contiguous).

    Private helper - single caller is SplitTables.of_games.
    Inputs: table, games. Output: ExampleTable. Side effects: none.
    Exceptions: none.
    """
    spans = [span for game, span in table.game_ranges.items() if game in games]
    ids = [np.arange(start, stop, dtype=np.int64) for start, stop in spans]
    return table.gathered(np.concatenate(ids) if ids else np.zeros(0, dtype=np.int64))
