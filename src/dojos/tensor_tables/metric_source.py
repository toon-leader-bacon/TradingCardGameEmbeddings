"""MetricSource: one metric parquet file, opened for tensorizing.

Opening reads only the footer and checks it: its card binder version(s)
must be the run's card snapshots' (a deck snapshot is checked against the
same card snapshot by DeckTables, so the decks agree too), and a
declaration with a DeckColumn needs a footer that names its deck box.
Metric footers carry no deck box version by design, only its name, which
picks the deck source. Batches are streamed: no source must fit in
memory.
"""

from pathlib import Path
from typing import Iterator, Mapping, NamedTuple

import pyarrow as pa
import pyarrow.parquet as pq

from src.data_refinement.metrics.version_metadata import (
    metadata_from_schema,
    multi_game_versions_from_schema,
)
from src.data_refinement.snapshots.stamps import CardSnapshotStamp
from src.dojos.tensor_tables.columns import (
    ByGroupColumn,
    CardColumn,
    CardListColumn,
    DeckColumn,
    DistributionLabel,
    LabelColumn,
    MaskedVectorLabel,
    PickIndexLabel,
)
from src.dojos.tensor_tables.metric_declaration import MetricDeclaration
from src.schema.game_id import GameId

# Rows per streamed batch
DEFAULT_BATCH_ROWS = 1 << 18


class SourceFooter(NamedTuple):
    """What a metric file's footer says, over single- and multi-game
    files alike.

    binder_versions: per game in the file, its card binder version.
    deck_boxes: per game whose rows hold deck ids, the box's name.
    """

    binder_versions: Mapping[GameId, str]
    deck_boxes: Mapping[GameId, str]


class MetricSource:
    """One declaration's metric file, checked and ready to stream.

    footer: its footer. games: the file's run games, in GameId order.
    version: the footer's versions and boxes plus the file's size and
        modification time.
    """

    def __init__(
        self,
        declaration: MetricDeclaration,
        footer: SourceFooter,
        games: tuple[GameId, ...],
        version: str,
    ) -> None:
        """Hold an opened source; use open() to open one.

        Inputs: as the class docstring. Output: none. Side effects: none.
        Exceptions: none.
        """
        self._declaration = declaration
        self.footer = footer
        self.games = games
        self.version = version

    @classmethod
    def open(
        cls,
        declaration: MetricDeclaration,
        card_stamps: Mapping[GameId, CardSnapshotStamp],
    ) -> "MetricSource":
        """Open declaration's source and check its footer against the
        run's card snapshots.

        Inputs: declaration; card_stamps (the run's, by game).
        Output: MetricSource.
        Side effects: reads the file's footer; stats the file.
        Exceptions: FileNotFoundError for a missing file; ValueError for
            a footer without version metadata, of the wrong game shape
            (single vs multi-game), without a run game, whose binder
            version differs from a run game's card snapshot, or, for a
            declaration with deck inputs, that names no deck box for a
            run game.

        Example:
            >>> source = MetricSource.open(declaration, card_stamps)
        """
        path = declaration.source.path
        footer = _footer_of(declaration, pq.read_schema(path))
        games = tuple(sorted(set(footer.binder_versions) & set(card_stamps)))

        # Validate against the run: games, binder versions, deck boxes
        if not games:
            raise ValueError(f"{declaration.name}: {path} holds no run game's rows")
        _require_run_binders(declaration.name, footer, games, card_stamps)
        if declaration.deck_inputs():
            _require_deck_boxes(declaration.name, footer, games)
        return cls(declaration, footer, games, _version_of(path, footer))

    def batches(self, batch_rows: int = DEFAULT_BATCH_ROWS) -> Iterator[pa.RecordBatch]:
        """The file's declared columns, batch by batch, in file order.

        Inputs: batch_rows (> 0).
        Output: Iterator of RecordBatch holding only the columns the
            declaration reads.
        Side effects: reads the file.
        Exceptions: ValueError for a declared column missing from the
            file (before the first batch).

        Example:
            >>> sum(batch.num_rows for batch in source.batches())
            181220
        """
        columns = declared_columns(self._declaration)
        file = pq.ParquetFile(self._declaration.source.path)
        _require_columns(self._declaration.name, file.schema_arrow, columns)
        yield from file.iter_batches(batch_size=batch_rows, columns=list(columns))


def declared_columns(declaration: MetricDeclaration) -> tuple[str, ...]:
    """Every column declaration reads (game column, inputs, label, split
    rule), each once, in first-mention order.

    Inputs: declaration. Output: tuple of names. Side effects: none.
    Exceptions: none.

    Example:
        >>> declared_columns(declaration)
        ('nocab_uuid', 'win_rate')
    """
    names: list[str] = []
    if declaration.source.game_column is not None:
        names.append(declaration.source.game_column)
    for column in declaration.inputs:
        names.extend(_encoder_columns(column.encoder))
    names.extend(_label_columns(declaration.label))
    if isinstance(declaration.split_rule, ByGroupColumn):
        names.append(declaration.split_rule.column)
    return tuple(dict.fromkeys(names))


def _encoder_columns(encoder: CardColumn | CardListColumn | DeckColumn) -> list[str]:
    """The columns one input encoder reads.

    Private helper - single caller is declared_columns.
    Inputs: encoder. Output: list. Side effects: none. Exceptions: none.
    """
    match encoder:
        case CardColumn():
            return [encoder.column]
        case CardListColumn():
            return [encoder.column] + (
                [encoder.copies_column] if encoder.copies_column else []
            )
        case DeckColumn():
            return [encoder.column] + (
                [encoder.always_included] if encoder.always_included else []
            )


def _label_columns(label: LabelColumn) -> list[str]:
    """The columns one label reads.

    Private helper - single caller is declared_columns.
    Inputs: label. Output: list. Side effects: none. Exceptions: none.
    """
    match label:
        case DistributionLabel():
            return [label.classes_column, label.probabilities_column]
        case MaskedVectorLabel():
            columns = [label.values_column, label.counts_column]
            return columns + (
                [] if label.buckets_column is None else [label.buckets_column]
            )
        case PickIndexLabel():
            return [label.pick_column]
        case _:
            return [label.column]


def _footer_of(declaration: MetricDeclaration, schema: pa.Schema) -> SourceFooter:
    """The footer as a SourceFooter: a single-game file for a declaration
    with a game, a multi-game one for a game column.

    Private helper - single caller is MetricSource.open.
    Inputs: declaration, schema. Output: SourceFooter.
    Side effects: none. Exceptions: ValueError naming what is missing or
        mismatched.
    """
    name = declaration.name
    game = declaration.source.game
    if game is not None:
        single = metadata_from_schema(schema)
        if single is None:
            raise ValueError(
                f"{name}: the metric file has no single-game version metadata"
            )
        if single.game is not game:
            raise ValueError(
                f"{name}: the metric file is {single.game.value}'s, not {game.value}'s"
            )
        boxes = {} if single.deck_box is None else {game: single.deck_box}
        return SourceFooter({game: single.card_binder_version}, boxes)
    multi = multi_game_versions_from_schema(schema)
    if multi is None:
        raise ValueError(f"{name}: the metric file has no multi-game version metadata")
    return SourceFooter(dict(multi.card_binder_versions), dict(multi.deck_boxes))


def _require_run_binders(
    name: str,
    footer: SourceFooter,
    games: tuple[GameId, ...],
    card_stamps: Mapping[GameId, CardSnapshotStamp],
) -> None:
    """Raise unless every run game in the file has the run's binder
    version.

    Private helper - single caller is MetricSource.open.
    Inputs: name, footer, games, card_stamps. Output: none.
    Side effects: none. Exceptions: ValueError naming the game and both
        versions.
    """
    for game in games:
        built = footer.binder_versions[game]
        run = card_stamps[game].card_binder_version
        if built != run:
            raise ValueError(
                f"{name}: the metric's {game.value} rows were built against card "
                f"binder {built!r}, the run's snapshot is {run!r}; re-run the metric"
            )


def _require_deck_boxes(
    name: str, footer: SourceFooter, games: tuple[GameId, ...]
) -> None:
    """Raise unless the footer names a deck box for every run game in the
    file (a file written before footers named their box has none).

    Private helper - single caller is MetricSource.open.
    Inputs: name, footer, games. Output: none. Side effects: none.
    Exceptions: ValueError naming the game.
    """
    for game in games:
        if game not in footer.deck_boxes:
            raise ValueError(
                f"{name}: the metric file names no deck box for {game.value} (written "
                "before metric footers named their box); re-run the metric"
            )


def _version_of(path: Path, footer: SourceFooter) -> str:
    """The source's version: its per-game binder versions and boxes, the
    file's size and modification time (ns).

    Private helper - single caller is MetricSource.open.
    Inputs: path, footer. Output: str. Side effects: stats the file.
    Exceptions: OSError.
    """
    stat = path.stat()
    versions = ",".join(
        f"{game.value}={version}"
        for game, version in sorted(footer.binder_versions.items())
    )
    boxes = ",".join(
        f"{game.value}={box}" for game, box in sorted(footer.deck_boxes.items())
    )
    return f"binders[{versions}] boxes[{boxes}] size={stat.st_size} mtime={stat.st_mtime_ns}"


def _require_columns(name: str, schema: pa.Schema, columns: tuple[str, ...]) -> None:
    """Raise unless schema has every column.

    Private helper - single caller is MetricSource.batches.
    Inputs: name, schema, columns. Output: none. Side effects: none.
    Exceptions: ValueError naming the missing columns.
    """
    missing = [column for column in columns if column not in schema.names]
    if missing:
        raise ValueError(f"{name}: the metric file lacks columns {missing}")
