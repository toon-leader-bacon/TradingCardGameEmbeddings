"""Compiling a game's binder and card snapshot into its chunk snapshot
under one chunker: build_chunk_snapshot writes chunks.arrow, keys.arrow
and card_chunks.arrow (see chunk_snapshot.py), each stamped, replacing
any files already there.

Ids are assigned in first-seen order over the card snapshot's rows, then
each key's masked chunk, so a rebuild from the same inputs writes the
same files.
"""

from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import numpy as np
import pyarrow as pa

from src.data_refinement.card_binder.card_lookup import CardLookup
from src.data_refinement.card_chunking.chunkers import CardChunk, Chunker
from src.data_refinement.snapshots.arrow_files import write_table_atomically
from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.chunk_snapshot import (
    CARD_CHUNKS_FILE_NAME,
    CHUNKS_FILE_NAME,
    KEYS_FILE_NAME,
    chunk_stamp_for,
)
from src.data_refinement.snapshots.columns import (
    CARD_CHUNKS_SCHEMA,
    CHUNK_IDS_COLUMN,
    CHUNK_KEY_ID_COLUMN,
    CHUNK_TEXT_COLUMN,
    CHUNKS_SCHEMA,
    KEY_TEXT_COLUMN,
    KEYS_SCHEMA,
    MASKED_CHUNK_ID_COLUMN,
    NO_LOCAL_KEY_ID,
)
from src.data_refinement.snapshots.stamps import (
    BUILD_COMMAND,
    ChunkSnapshotStamp,
    StaleSnapshotError,
)
from src.schema.card import GenericCard

# The list column's int32 offsets cap a game's total card chunk entries
_MAX_CARD_CHUNK_ENTRIES = int(np.iinfo(np.int32).max)


@dataclass
class _ChunkCollector:
    """Private builder state - single consumer is build_chunk_snapshot.
    The game's distinct chunk texts and keys, each given the next id the
    first time it is seen.

    chunk_texts / chunk_key_ids: chunk id -> text / local key id.
    key_texts: local key id -> key. masked_chunk_ids: local key id -> its
    masked chunk's id (filled by add_masked_chunks).
    """

    chunk_texts: list[str] = field(init=False, default_factory=list)
    chunk_key_ids: list[int] = field(init=False, default_factory=list)
    key_texts: list[str] = field(init=False, default_factory=list)
    masked_chunk_ids: list[int] = field(init=False, default_factory=list)
    _chunk_id_of_text: dict[str, int] = field(init=False, default_factory=dict)
    _key_id_of_key: dict[str, int] = field(init=False, default_factory=dict)
    # Set by add_masked_chunks; no card may be added after it
    _finished: bool = field(init=False, default=False)

    def add_card(self, chunks: tuple[CardChunk, ...]) -> list[int]:
        """Record one card's chunks; return their ids, in order.

        Inputs: chunks (one card's, from its chunker).
        Output: list[int] chunk ids.
        Side effects: appends unseen texts and keys.
        Exceptions: ValueError if a text was seen before under another key,
            or add_masked_chunks was already called.
        """
        if self._finished:
            raise ValueError("add_card after add_masked_chunks")
        return [self._chunk_id(chunk.text, self._key_id(chunk.key)) for chunk in chunks]

    def add_masked_chunks(self, chunker: Chunker) -> None:
        """Give every key seen its masked chunk (chunker.masked_chunk_of),
        filling masked_chunk_ids. Call once, after every card.

        Inputs: chunker. Output: none.
        Side effects: appends unseen masked texts; fills masked_chunk_ids.
        Exceptions: ValueError if called twice.
        """
        if self._finished:
            raise ValueError("add_masked_chunks was already called")
        self._finished = True
        # Iterate over a copy: a masked chunk's key is always already known
        for key_id, key in enumerate(list(self.key_texts)):
            masked = chunker.masked_chunk_of(key)
            self.masked_chunk_ids.append(self._chunk_id(masked.text, key_id))

    def _key_id(self, key: str | None) -> int:
        """key's local id, giving an unseen key the next one;
        NO_LOCAL_KEY_ID for None.

        Inputs: key. Output: int.
        Side effects: may append to key_texts. Exceptions: none.
        """
        if key is None:
            return NO_LOCAL_KEY_ID
        key_id = self._key_id_of_key.get(key)
        if key_id is None:
            key_id = len(self.key_texts)
            self._key_id_of_key[key] = key_id
            self.key_texts.append(key)
        return key_id

    def _chunk_id(self, text: str, key_id: int) -> int:
        """text's chunk id, giving an unseen text the next one.

        Inputs: text, key_id (its key's local id).
        Output: int.
        Side effects: may append to chunk_texts and chunk_key_ids.
        Exceptions: ValueError if text was seen under another key.
        """
        chunk_id = self._chunk_id_of_text.get(text)
        if chunk_id is None:
            chunk_id = len(self.chunk_texts)
            self._chunk_id_of_text[text] = chunk_id
            self.chunk_texts.append(text)
            self.chunk_key_ids.append(key_id)
        elif self.chunk_key_ids[chunk_id] != key_id:
            raise ValueError(f"chunk text {text[:60]!r} appears under two keys")
        return chunk_id


def build_chunk_snapshot(
    card_lookup: CardLookup,
    card_snapshot: CardSnapshot,
    chunker: Chunker,
    directory: Path,
) -> ChunkSnapshotStamp:
    """Write directory's three chunk snapshot files for card_snapshot's
    game under chunker, stamped; return the stamp.

    Every card snapshot row gets its chunks in row order; the Unknown
    sentinel's row has none.

    Inputs:
        card_lookup: the binder holding the game (the one card_snapshot
            was checked against).
        card_snapshot: the game's open card snapshot (fixes the rows).
        chunker: how each card is split.
        directory: where the files go (created if missing).
    Output: ChunkSnapshotStamp written into all three files.
    Side effects: writes chunks.arrow, keys.arrow and card_chunks.arrow
        atomically, one after another (replacing them).
    Exceptions: StaleSnapshotError if card_lookup's version of the game is
        not the one card_snapshot was built from (its texts would be
        stamped as current); ValueError if a non-sentinel row's card is
        missing from card_lookup, chunker gives one text under two keys,
        or the game's chunk entries overflow the int32 list offsets;
        TypeError for a non-JSON-serializable raw_content; OSError on a
        write failure.

    Example:
        >>> stamp = build_chunk_snapshot(
        ...     binder, card_snapshot, chunker_of(ChunkerKind.FIELD),
        ...     ChunkSnapshot.default_directory(GameId.MTG, ChunkerKind.FIELD))
    """
    # Validate: the lookup is the binder version the card snapshot was built from
    _require_lookup_matches(card_lookup, card_snapshot)

    result = chunk_stamp_for(card_snapshot, chunker)
    collector = _ChunkCollector()
    card_chunk_ids: list[list[int]] = []

    # Chunk every card, in card snapshot row order; the sentinel has none
    for row, card_uuid in enumerate(card_snapshot.card_uuids):
        if row == card_snapshot.unknown_index:
            card_chunk_ids.append([])
            continue
        card = _card_of_row(card_lookup, row, card_uuid)
        card_chunk_ids.append(collector.add_card(chunker.chunks_of(card)))

    # One masked chunk per key, after every real chunk
    collector.add_masked_chunks(chunker)

    # Write the three files, each stamped
    schema_metadata = result.to_schema_metadata()
    write_table_atomically(
        _chunks_table(collector, schema_metadata), directory / CHUNKS_FILE_NAME
    )
    write_table_atomically(
        _keys_table(collector, schema_metadata), directory / KEYS_FILE_NAME
    )
    write_table_atomically(
        _card_chunks_table(card_chunk_ids, schema_metadata),
        directory / CARD_CHUNKS_FILE_NAME,
    )
    return result


def _require_lookup_matches(
    card_lookup: CardLookup, card_snapshot: CardSnapshot
) -> None:
    """Raise unless card_lookup holds the binder version card_snapshot was
    built from.

    Private helper - single consumer is build_chunk_snapshot.
    Inputs: card_lookup, card_snapshot. Output: none. Side effects: none.
    Exceptions: StaleSnapshotError naming the build command.
    """
    game = card_snapshot.source_game
    lookup_version = card_lookup.version_for(game)
    if lookup_version != card_snapshot.stamp.card_binder_version:
        raise StaleSnapshotError(
            f"{game.value} card snapshot was built from binder version "
            f"{card_snapshot.stamp.card_binder_version[:12]}..., the lookup holds "
            f"{lookup_version[:12]}...; rebuild with {BUILD_COMMAND}"
        )


def _card_of_row(card_lookup: CardLookup, row: int, card_uuid: UUID) -> GenericCard:
    """The card at a non-sentinel card snapshot row.

    Private helper - single consumer is build_chunk_snapshot.
    Inputs: card_lookup, row (for the message), card_uuid (the row's).
    Output: GenericCard.
    Side effects: none.
    Exceptions: ValueError naming the row and uuid if the lookup lacks it.
    """
    card = card_lookup.get_by_uuid(card_uuid)
    if card is None:
        raise ValueError(
            f"card snapshot row {row} is card {card_uuid}, which the card lookup lacks"
        )
    return card


def _chunks_table(
    collector: _ChunkCollector, schema_metadata: dict[bytes, bytes]
) -> pa.Table:
    """chunks.arrow's table (text, key_id), stamped.

    Private helper - single consumer is build_chunk_snapshot.
    Inputs: collector, schema_metadata. Output: pa.Table.
    Side effects: none. Exceptions: none.
    """
    schema = CHUNKS_SCHEMA.with_metadata(schema_metadata)
    return pa.table(
        {
            CHUNK_TEXT_COLUMN: collector.chunk_texts,
            CHUNK_KEY_ID_COLUMN: collector.chunk_key_ids,
        },
        schema=schema,
    )


def _keys_table(
    collector: _ChunkCollector, schema_metadata: dict[bytes, bytes]
) -> pa.Table:
    """keys.arrow's table (key, masked_chunk_id), stamped.

    Private helper - single consumer is build_chunk_snapshot.
    Inputs: collector, schema_metadata. Output: pa.Table.
    Side effects: none. Exceptions: none.
    """
    schema = KEYS_SCHEMA.with_metadata(schema_metadata)
    return pa.table(
        {
            KEY_TEXT_COLUMN: collector.key_texts,
            MASKED_CHUNK_ID_COLUMN: collector.masked_chunk_ids,
        },
        schema=schema,
    )


def _card_chunks_table(
    card_chunk_ids: list[list[int]], schema_metadata: dict[bytes, bytes]
) -> pa.Table:
    """card_chunks.arrow's table (chunk_ids list<int32>), stamped.

    Private helper - single consumer is build_chunk_snapshot.
    Inputs: card_chunk_ids (one list per card row), schema_metadata.
    Output: pa.Table. Side effects: none.
    Exceptions: ValueError if the entries overflow the int32 offsets
        (_MAX_CARD_CHUNK_ENTRIES).
    """
    entries = sum(len(ids) for ids in card_chunk_ids)
    if entries > _MAX_CARD_CHUNK_ENTRIES:
        raise ValueError(
            f"{entries} card chunk entries overflow the int32 list offsets "
            f"({_MAX_CARD_CHUNK_ENTRIES}); widen {CHUNK_IDS_COLUMN} to large_list"
        )
    schema = CARD_CHUNKS_SCHEMA.with_metadata(schema_metadata)
    return pa.table({CHUNK_IDS_COLUMN: card_chunk_ids}, schema=schema)
