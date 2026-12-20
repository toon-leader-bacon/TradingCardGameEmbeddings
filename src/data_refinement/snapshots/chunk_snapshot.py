"""ChunkSnapshot: the reader of one game's level-2 chunk snapshot under
one chunker.

Three files under data/derived/chunk_snapshots/<game>/<chunker>/, each
carrying the same ChunkSnapshotStamp:

- chunks.arrow: one row per distinct chunk text of the game (row = chunk
  id): text string, key_id int32 (keys.arrow's row; -1 for a keyless
  chunk: a root), child_ids list<int32> (its children in the chunk tree,
  in tree order; empty for a leaf). Includes one masked chunk per key
  (no children).
- keys.arrow: one row per distinct key (row = local key id): key string,
  masked_chunk_id int32.
- card_chunks.arrow: one row per card snapshot row, in cards.arrow's
  order: chunk_ids list<int32>, in the card's key order (a tree
  chunker's depth-1 nodes), and root_chunk_id int32 (its tree's root;
  -1 when the chunker's trees have none, FieldChunker). The Unknown
  sentinel's list is empty and its root -1.

Ids are local to one game and one build; only training's X build reads
them, and it maps keys by their text.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import Chunker
from src.data_refinement.snapshots.card_snapshot import (
    CardSnapshot,
    open_snapshot_table,
)
from src.data_refinement.snapshots.columns import (
    CARD_CHUNKS_SCHEMA,
    CHILD_IDS_COLUMN,
    CHUNK_IDS_COLUMN,
    CHUNK_KEY_ID_COLUMN,
    CHUNK_TEXT_COLUMN,
    CHUNKS_SCHEMA,
    KEY_TEXT_COLUMN,
    KEYS_SCHEMA,
    MASKED_CHUNK_ID_COLUMN,
    NO_LOCAL_KEY_ID,
    NO_ROOT_CHUNK_ID,
    ROOT_CHUNK_ID_COLUMN,
)
from src.data_refinement.snapshots.stamps import (
    BUILD_COMMAND,
    CHUNK_SNAPSHOT_FORMAT_VERSION,
    SNAPSHOT_ROOT,
    ChunkSnapshotStamp,
    StaleSnapshotError,
)
from src.schema.game_id import GameId

CHUNKS_FILE_NAME = "chunks.arrow"
KEYS_FILE_NAME = "keys.arrow"
CARD_CHUNKS_FILE_NAME = "card_chunks.arrow"


@dataclass(frozen=True, eq=False)
class ChunkSnapshot:
    """One game's chunk snapshot under one chunker, memory-mapped and
    checked against its card snapshot and chunker. Read with open().

    card_snapshot: the card snapshot whose rows it indexes.
    stamp: what the files were built from.
    chunk_texts: chunk id -> text.
    chunk_key_ids: int32 (chunk_count,), chunk id -> local key id
        (NO_LOCAL_KEY_ID for a whole-card chunk); read-only view.
    key_texts: local key id -> key.
    masked_chunk_ids: int32 (key_count,), local key id -> the chunk id of
        its masked chunk; read-only view.
    card_offsets: int32 (card_count + 1,); card row r's chunks are
        card_chunk_ids[card_offsets[r]:card_offsets[r + 1]]; read-only.
    card_chunk_ids: int32, every card's chunk ids back to back; read-only.
    card_root_ids: int32 (card_count,), card row -> its tree's root chunk
        id (NO_ROOT_CHUNK_ID for none); read-only.
    child_offsets: int32 (chunk_count + 1,); chunk c's children are
        child_ids[child_offsets[c]:child_offsets[c + 1]]; read-only.
    child_ids: int32, every chunk's children back to back; read-only.
    tables: the three mapped tables the views point into.
    """

    card_snapshot: CardSnapshot
    stamp: ChunkSnapshotStamp
    chunk_texts: list[str]
    chunk_key_ids: np.ndarray
    key_texts: list[str]
    masked_chunk_ids: np.ndarray
    card_offsets: np.ndarray
    card_chunk_ids: np.ndarray
    card_root_ids: np.ndarray
    child_offsets: np.ndarray
    child_ids: np.ndarray
    # The mapped tables, kept so the views' files stay mapped
    tables: tuple[pa.Table, ...] = field(repr=False)

    @property
    def source_game(self) -> GameId:
        """The game (its card snapshot's). Inputs: none. Output: GameId.
        Side effects: none. Exceptions: none."""
        return self.card_snapshot.source_game

    @property
    def card_count(self) -> int:
        """Card rows (the card snapshot's). Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return len(self.card_offsets) - 1

    @property
    def chunk_count(self) -> int:
        """Distinct chunks, masked ones included. Inputs: none.
        Output: int. Side effects: none. Exceptions: none."""
        return len(self.chunk_texts)

    @staticmethod
    def default_directory(source_game: GameId, chunker: ChunkerKind) -> Path:
        """Where source_game's chunk snapshot under chunker lives:
        data/derived/chunk_snapshots/<game>/<chunker>/.

        Inputs: source_game, chunker. Output: Path. Side effects: none.
        Exceptions: none.

        Example:
            >>> ChunkSnapshot.default_directory(GameId.MTG, ChunkerKind.FIELD)
            PosixPath('data/derived/chunk_snapshots/mtg/field')
        """
        return SNAPSHOT_ROOT / "chunk_snapshots" / source_game.value / chunker.value

    @classmethod
    def open(
        cls, directory: Path, card_snapshot: CardSnapshot, chunker: Chunker
    ) -> "ChunkSnapshot":
        """Memory-map the three files and check them against card_snapshot
        and chunker.

        Inputs:
            directory: the snapshot's directory (default_directory's).
            card_snapshot: the game's open card snapshot (already checked
                against the live binder).
            chunker: the chunker the snapshot must have been built with.
        Output: ChunkSnapshot.
        Side effects: maps the files; builds the text lists.
        Exceptions: StaleSnapshotError (naming the build command) if a file
            is missing, a stamp is unreadable, any file's stamp is not the
            expected one (format version, card snapshot stamp, chunker
            kind and version), a file's columns are not its schema's,
            card_chunks.arrow's rows are not the card snapshot's, or an id
            points outside its table.

        Example:
            >>> chunks = ChunkSnapshot.open(
            ...     ChunkSnapshot.default_directory(GameId.MTG, ChunkerKind.FIELD),
            ...     card_snapshot, chunker_of(ChunkerKind.FIELD))
        """
        # Map the three files
        chunks = open_snapshot_table(directory / CHUNKS_FILE_NAME)
        keys = open_snapshot_table(directory / KEYS_FILE_NAME)
        card_chunks = open_snapshot_table(directory / CARD_CHUNKS_FILE_NAME)

        # Validate: every file was built from this card snapshot and
        # chunker, with the columns its schema names
        expected = chunk_stamp_for(card_snapshot, chunker)
        for table, schema in (
            (chunks, CHUNKS_SCHEMA),
            (keys, KEYS_SCHEMA),
            (card_chunks, CARD_CHUNKS_SCHEMA),
        ):
            _require_stamp(table, expected)
            _require_schema(table, schema)

        # Read the columns as views (texts as lists, once)
        chunk_texts, chunk_key_ids = _chunk_columns_of(chunks)
        child_offsets, child_ids = _list_arrays_of(chunks, CHILD_IDS_COLUMN)
        key_texts, masked_chunk_ids = _key_columns_of(keys)
        card_offsets, card_chunk_ids = _list_arrays_of(card_chunks, CHUNK_IDS_COLUMN)
        card_root_ids = _contiguous_array(card_chunks, ROOT_CHUNK_ID_COLUMN).to_numpy(
            zero_copy_only=True
        )

        result = cls(
            card_snapshot=card_snapshot,
            stamp=expected,
            chunk_texts=chunk_texts,
            chunk_key_ids=chunk_key_ids,
            key_texts=key_texts,
            masked_chunk_ids=masked_chunk_ids,
            card_offsets=card_offsets,
            card_chunk_ids=card_chunk_ids,
            card_root_ids=card_root_ids,
            child_offsets=child_offsets,
            child_ids=child_ids,
            tables=(chunks, keys, card_chunks),
        )

        # Validate: one row per card, every id inside its table
        _require_consistent_ids(result, card_snapshot.card_count)
        return result


def chunk_stamp_for(
    card_snapshot: CardSnapshot, chunker: Chunker
) -> ChunkSnapshotStamp:
    """The stamp a current chunk snapshot of card_snapshot under chunker
    carries: the one definition, used by the builder to write it and by
    open() to check it.

    Inputs: card_snapshot, chunker. Output: ChunkSnapshotStamp (format
        version CHUNK_SNAPSHOT_FORMAT_VERSION).
    Side effects: none. Exceptions: none.

    Example:
        >>> chunk_stamp_for(card_snapshot, chunker_of(ChunkerKind.FIELD)).chunker
        <ChunkerKind.FIELD: 'field'>
    """
    return ChunkSnapshotStamp(
        card_snapshot=card_snapshot.stamp,
        chunker=chunker.kind,
        chunker_version=chunker.version,
        format_version=CHUNK_SNAPSHOT_FORMAT_VERSION,
    )


def _require_stamp(table: pa.Table, expected: ChunkSnapshotStamp) -> None:
    """Raise unless table's stamp is expected, naming which part differs.

    Private helper - single consumer is ChunkSnapshot.open.
    Inputs: table (one of the three files), expected.
    Output: none. Side effects: none.
    Exceptions: StaleSnapshotError naming the build command.
    """
    stamp = ChunkSnapshotStamp.from_schema_metadata(table.schema.metadata)
    if stamp == expected:
        return
    if stamp.format_version != expected.format_version:
        difference = (
            f"format {stamp.format_version} is not the current "
            f"{expected.format_version}"
        )
    elif (
        stamp.chunker != expected.chunker
        or stamp.chunker_version != expected.chunker_version
    ):
        difference = (
            f"it was built by chunker {stamp.chunker.value} v{stamp.chunker_version}, "
            f"not {expected.chunker.value} v{expected.chunker_version}"
        )
    else:
        difference = "it was built from another card snapshot"
    raise StaleSnapshotError(
        f"chunk snapshot is stale: {difference}; rebuild with {BUILD_COMMAND}"
    )


def _require_schema(table: pa.Table, schema: pa.Schema) -> None:
    """Raise unless table's columns (names and types, in order) are
    schema's.

    Private helper - single consumer is ChunkSnapshot.open.
    Inputs: table (one of the three files), schema (its columns.py schema).
    Output: none. Side effects: none.
    Exceptions: StaleSnapshotError naming the build command.
    """
    if not table.schema.remove_metadata().equals(schema):
        raise StaleSnapshotError(
            f"chunk snapshot columns are {table.schema.names}, want "
            f"{schema.names} of types {schema.types}; rebuild with {BUILD_COMMAND}"
        )


def _chunk_columns_of(table: pa.Table) -> tuple[list[str], np.ndarray]:
    """chunks.arrow's (texts, key ids view).

    Private helper - single consumer is ChunkSnapshot.open.
    Inputs: table. Output: (list[str], int32 array).
    Side effects: none.
    Exceptions: StaleSnapshotError if a column has more than one Arrow
        chunk.
    """
    texts = table.column(CHUNK_TEXT_COLUMN).to_pylist()
    key_ids = _contiguous_array(table, CHUNK_KEY_ID_COLUMN).to_numpy(
        zero_copy_only=True
    )
    return texts, key_ids


def _key_columns_of(table: pa.Table) -> tuple[list[str], np.ndarray]:
    """keys.arrow's (key texts, masked chunk ids view).

    Private helper - single consumer is ChunkSnapshot.open.
    Inputs: table. Output: (list[str], int32 array).
    Side effects: none.
    Exceptions: StaleSnapshotError if a column has more than one Arrow
        chunk.
    """
    keys = table.column(KEY_TEXT_COLUMN).to_pylist()
    masked_chunk_ids = _contiguous_array(table, MASKED_CHUNK_ID_COLUMN).to_numpy(
        zero_copy_only=True
    )
    return keys, masked_chunk_ids


def _list_arrays_of(table: pa.Table, column_name: str) -> tuple[np.ndarray, np.ndarray]:
    """A list<int32> column (card_chunks.arrow's chunk_ids, chunks.arrow's
    child_ids) as (offsets, values) zero-copy views (written as one
    unsliced batch, so the offsets index the values directly).

    Private helper - single consumer is ChunkSnapshot.open.
    Inputs: table, column_name. Output: (int32 offsets, int32 ids).
    Side effects: none.
    Exceptions: StaleSnapshotError if the column has more than one Arrow
        chunk.
    """
    ids = _contiguous_array(table, column_name)
    offsets = ids.offsets.to_numpy(zero_copy_only=True)
    values = ids.values.to_numpy(zero_copy_only=True)
    return offsets, values


def _contiguous_array(table: pa.Table, column_name: str) -> pa.Array:
    """table's column as one contiguous Arrow array: its only Arrow chunk
    (a file is written as one unsliced batch, so its buffers are the
    file's own and views of them are zero-copy and read-only).

    Private helper - shared by the column readers above.
    Inputs: table, column_name. Output: pa.Array.
    Side effects: none.
    Exceptions: StaleSnapshotError if the column has more than one Arrow
        chunk.
    """
    column = table.column(column_name)
    if column.num_chunks != 1:
        raise StaleSnapshotError(
            f"chunk snapshot column {column_name} has {column.num_chunks} Arrow "
            f"record batches, not 1; rebuild with {BUILD_COMMAND}"
        )
    return column.chunk(0)


def _require_consistent_ids(snapshot: ChunkSnapshot, card_count: int) -> None:
    """Raise unless snapshot has one card row per card snapshot row and
    every id lies inside its table (one vectorized pass per array).

    Private helper - single consumer is ChunkSnapshot.open.
    Inputs: snapshot (just read), card_count (the card snapshot's rows).
    Output: none. Side effects: none.
    Exceptions: StaleSnapshotError naming the build command.
    """
    problems: list[str] = []
    if snapshot.card_count != card_count:
        problems.append(
            f"it has {snapshot.card_count} card rows, the card snapshot {card_count}"
        )
    # Every id inside its table (NO_LOCAL_KEY_ID allowed for a chunk's key)
    if not _all_within(
        snapshot.chunk_key_ids, NO_LOCAL_KEY_ID, len(snapshot.key_texts)
    ):
        problems.append("a chunk's key id is outside keys.arrow")
    if not _all_within(snapshot.masked_chunk_ids, 0, snapshot.chunk_count):
        problems.append("a masked chunk id is outside chunks.arrow")
    if not _all_within(snapshot.card_chunk_ids, 0, snapshot.chunk_count):
        problems.append("a card's chunk id is outside chunks.arrow")
    if not _all_within(snapshot.card_root_ids, NO_ROOT_CHUNK_ID, snapshot.chunk_count):
        problems.append("a card's root id is outside chunks.arrow")
    if not _all_within(snapshot.child_ids, 0, snapshot.chunk_count):
        problems.append("a chunk's child id is outside chunks.arrow")
    if problems:
        raise StaleSnapshotError(
            f"chunk snapshot is inconsistent ({'; '.join(problems)}); rebuild "
            f"with {BUILD_COMMAND}"
        )


def _all_within(ids: np.ndarray, low: int, high: int) -> bool:
    """Whether every id is in [low, high) (true for no ids).

    Private helper - single consumer is _require_consistent_ids.
    Inputs: ids (int array), low, high. Output: bool.
    Side effects: none. Exceptions: none.
    """
    return len(ids) == 0 or (int(ids.min()) >= low and int(ids.max()) < high)
