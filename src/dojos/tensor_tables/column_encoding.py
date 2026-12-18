"""Input column encoders (Strategy): Arrow columns -> host arrays, the
parse boundary. One encoder per InputEncoder variant (columns.py), chosen
by input_encoding_of; card uuids become card rows through the run's
CardRowIndex, deck uuids deck ids through the deck source's DeckTable.

Uuid columns may be 16-byte binary or the uuid's string form; a null or
malformed uuid is an unknown card (UNKNOWN_ROW).
"""

from typing import NamedTuple, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from src.data_refinement.snapshots.columns import UUID_WIDTH
from src.dojos.tensor_tables.card_row_index import CardRowIndex
from src.dojos.tensor_tables.columns import (
    CardColumn,
    CardListColumn,
    DeckColumn,
    InputColumn,
)
from src.dojos.tensor_tables.deck_table import DeckTable
from src.dojos.tensor_tables.input_tables import (
    CardInputTable,
    CardListInputTable,
    DeckInputTable,
    InputTable,
    offsets_of,
)
from src.schema.game_id import GameId


class EncodingContext(NamedTuple):
    """What encoding one game's rows needs.

    game: the rows' game. card_rows: the run's index.
    deck_table: the game's deck table of the metric's box, or None when
        the declaration has no deck input.
    """

    game: GameId
    card_rows: CardRowIndex
    deck_table: DeckTable | None


class InputEncoding(Protocol):
    """Strategy: one input's column(s) -> its host form."""

    def encoded(self, batch: pa.RecordBatch, context: EncodingContext) -> InputTable:
        """batch's rows as this input's host form, one example per row.

        Inputs: batch (one game's rows), context.
        Output: InputTable (the variant of this encoder).
        Side effects: none. Exceptions: ValueError for a column of a type
            the encoder cannot read.

        Example:
            >>> CardEncoding(CardColumn("nocab_uuid")).encoded(batch, context).card_rows
            array([812,  -1], dtype=int32)
        """
        ...


class CardEncoding:
    """Satisfies InputEncoding for a CardColumn."""

    def __init__(self, column: CardColumn) -> None:
        """Inputs: column. Output: none. Side effects: none.
        Exceptions: none."""
        self._column = column

    def encoded(
        self, batch: pa.RecordBatch, context: EncodingContext
    ) -> CardInputTable:
        """See InputEncoding.

        Example:
            >>> encoding.encoded(batch, context).card_rows.dtype
            dtype('int32')
        """
        uuid_bytes = uuid_bytes_of(batch.column(self._column.column))
        return CardInputTable(context.card_rows.rows_of(context.game, uuid_bytes))


class CardListEncoding:
    """Satisfies InputEncoding for a CardListColumn."""

    def __init__(self, column: CardListColumn) -> None:
        """Inputs: column. Output: none. Side effects: none.
        Exceptions: none."""
        self._column = column

    def encoded(
        self, batch: pa.RecordBatch, context: EncodingContext
    ) -> CardListInputTable:
        """See InputEncoding: a null list is empty; copies, when declared,
        must parallel the uuids.

        Example:
            >>> encoding.encoded(batch, context).offsets
            array([0, 3, 5])
        """
        return card_lists_of(
            batch, self._column.column, self._column.copies_column, context
        )


class DeckEncoding:
    """Satisfies InputEncoding for a DeckColumn."""

    def __init__(
        self,
        column: DeckColumn,
        excluded: CardColumn | None,
    ) -> None:
        """Inputs: column; excluded (the CardColumn of the input named by
            column.excluding, or None).
        Output: none. Side effects: none. Exceptions: none."""
        self._column = column
        self._excluded = excluded

    def encoded(
        self, batch: pa.RecordBatch, context: EncodingContext
    ) -> DeckInputTable:
        """See InputEncoding: deck uuids -> deck ids (-1 for a deck the
        snapshot lacks); the excluded card's row; the always-included
        cards' lists.

        Exceptions: ValueError if the context has no deck table.

        Example:
            >>> encoding.encoded(batch, context).deck_ids
            array([1022,   -1])
        """
        if context.deck_table is None:
            raise ValueError(f"deck column {self._column.column!r} needs a deck table")
        uuid_bytes = uuid_bytes_of(batch.column(self._column.column))
        deck_ids = context.deck_table.ids_of(uuid_bytes)

        # The card left out, and the cards added, per deck
        excluded = None
        if self._excluded is not None:
            excluded = CardEncoding(self._excluded).encoded(batch, context).card_rows
        extra = None
        if self._column.always_included is not None:
            extra = card_lists_of(batch, self._column.always_included, None, context)
        return DeckInputTable(deck_ids, excluded, extra)


def input_encoding_of(
    column: InputColumn, inputs: tuple[InputColumn, ...]
) -> InputEncoding:
    """column's encoder (the one place the encoder variant is matched).

    Inputs: column; inputs (the declaration's, for DeckColumn.excluding).
    Output: InputEncoding. Side effects: none. Exceptions: none (the
        declaration checked its references).

    Example:
        >>> input_encoding_of(InputColumn("card", CardColumn("nocab_uuid"), DropExample()), ())
    """
    encoder = column.encoder
    match encoder:
        case CardColumn():
            return CardEncoding(encoder)
        case CardListColumn():
            return CardListEncoding(encoder)
        case DeckColumn():
            excluded = _excluded_column(encoder, inputs)
            return DeckEncoding(encoder, excluded)


def card_lists_of(
    batch: pa.RecordBatch,
    column: str,
    copies_column: str | None,
    context: EncodingContext,
) -> CardListInputTable:
    """A list-of-uuids column (and optional parallel counts) as CSR card
    rows.

    Inputs: batch, column, copies_column, context.
    Output: CardListInputTable. Side effects: none.
    Exceptions: ValueError for a copies list whose lengths differ from
        the uuid lists'.

    Example:
        >>> card_lists_of(batch, "pack", None, context).rows
        array([12, 40, -1], dtype=int32)
    """
    offsets, values = list_parts_of(batch.column(column))
    rows = context.card_rows.rows_of(context.game, uuid_bytes_of(values))

    # Copies parallel the uuids, list for list
    copies = None
    if copies_column is not None:
        copy_offsets, copy_values = list_parts_of(batch.column(copies_column))
        if not np.array_equal(copy_offsets, offsets):
            raise ValueError(f"{copies_column!r} does not parallel {column!r}")
        copies = float_values_of(copy_values).astype(np.float32)
    return CardListInputTable(rows, offsets, copies)


def uuid_bytes_of(array: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """A uuid column as uint8 [n, 16]: fixed or variable binary taken as
    bytes, strings parsed as hex (hyphens ignored); a null or malformed
    value becomes 16 zero bytes (no card's uuid, so an unknown card).

    Inputs: array. Output: uint8 [n, 16]. Side effects: none.
    Exceptions: ValueError for another column type.

    Example:
        >>> uuid_bytes_of(pa.array(["00000000-0000-0000-0000-000000000001"]))[0, -1]
        1
    """
    array = _one_chunk(array)
    kind = array.type
    if pa.types.is_fixed_size_binary(kind) and kind.byte_width == UUID_WIDTH:
        return _fixed_uuid_bytes(array)
    if pa.types.is_binary(kind) or pa.types.is_large_binary(kind):
        return _variable_uuid_bytes(array)
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return _text_uuid_bytes(array)
    raise ValueError(f"a uuid column must be 16-byte binary or a string, not {kind}")


def list_parts_of(array: pa.Array | pa.ChunkedArray) -> tuple[np.ndarray, pa.Array]:
    """A list column's offsets (int64 [n + 1], from 0; a null list empty)
    and its flattened values.

    Inputs: array (list or large list). Output: (offsets, values).
    Side effects: none. Exceptions: ValueError for a non-list column.

    Example:
        >>> list_parts_of(pa.array([[1, 2], None, [3]]))[0]
        array([0, 2, 2, 3])
    """
    array = _one_chunk(array)
    if not (pa.types.is_list(array.type) or pa.types.is_large_list(array.type)):
        raise ValueError(f"expected a list column, not {array.type}")
    raw = np.asarray(array.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
    raw_lengths = np.diff(raw)

    # A null list is empty, though its slot may still hold values
    nulls = np.asarray(array.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    values = array.values.slice(int(raw[0]), int(raw[-1] - raw[0]))
    if nulls.any():
        values = values.filter(pa.array(np.repeat(~nulls, raw_lengths)))
    return offsets_of(np.where(nulls, 0, raw_lengths)), values


def float_values_of(array: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """A numeric column as float64, NaN for null.

    Inputs: array. Output: float64 [n]. Side effects: none.
    Exceptions: ValueError for a non-numeric column.

    Example:
        >>> float_values_of(pa.array([1, None]))
        array([ 1., nan])
    """
    array = _one_chunk(array)
    if not (
        pa.types.is_integer(array.type)
        or pa.types.is_floating(array.type)
        or pa.types.is_boolean(array.type)
    ):
        raise ValueError(f"expected a numeric column, not {array.type}")
    floats = pc.cast(array, pa.float64())
    return np.asarray(floats.to_numpy(zero_copy_only=False), dtype=np.float64)


def _excluded_column(
    encoder: DeckColumn, inputs: tuple[InputColumn, ...]
) -> CardColumn | None:
    """The CardColumn of the input encoder.excluding names, or None.

    Private helper - single caller is input_encoding_of.
    Inputs: encoder, inputs. Output: CardColumn or None.
    Side effects: none. Exceptions: none.
    """
    for column in inputs:
        if column.name == encoder.excluding and isinstance(column.encoder, CardColumn):
            return column.encoder
    return None


def string_values_of(array: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """A column's values as strings (object [n]), None for null.

    Inputs: array (any scalar type castable to string).
    Output: object ndarray. Side effects: none.
    Exceptions: ValueError for a type that cannot be cast to string.

    Example:
        >>> string_values_of(pa.array([3, None]))
        array(['3', None], dtype=object)
    """
    try:
        text = pc.cast(_one_chunk(array), pa.string())
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as error:
        raise ValueError(f"cannot read {array.type} as text: {error}") from error
    return np.asarray(text.to_numpy(zero_copy_only=False), dtype=object)


def _one_chunk(array: pa.Array | pa.ChunkedArray) -> pa.Array:
    """array as one contiguous Array.

    Private helper - callers are this module's readers.
    Inputs: array. Output: pa.Array. Side effects: may copy chunks.
    Exceptions: none.
    """
    if isinstance(array, pa.ChunkedArray):
        return array.combine_chunks()
    return array


def _fixed_uuid_bytes(array: pa.Array) -> np.ndarray:
    """A fixed_size_binary(16) column's bytes; nulls zero.

    Private helper - single caller is uuid_bytes_of.
    Inputs: array. Output: uint8 [n, 16]. Side effects: none.
    Exceptions: none.
    """
    count = len(array)
    result = np.zeros((count, UUID_WIDTH), dtype=np.uint8)
    data = array.buffers()[1]
    if data is None or count == 0:
        return result
    start = array.offset * UUID_WIDTH
    values = np.frombuffer(data, dtype=np.uint8)[start : start + count * UUID_WIDTH]
    valid = ~np.asarray(array.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    result[valid] = values.reshape(count, UUID_WIDTH)[valid]
    return result


def _variable_uuid_bytes(array: pa.Array) -> np.ndarray:
    """A binary column's 16-byte values; any other length or null zero.

    Private helper - single caller is uuid_bytes_of.
    Inputs: array. Output: uint8 [n, 16]. Side effects: none.
    Exceptions: none.
    """
    result = np.zeros((len(array), UUID_WIDTH), dtype=np.uint8)
    lengths = pc.fill_null(pc.binary_length(array), 0).to_numpy(zero_copy_only=False)
    good = np.flatnonzero(lengths == UUID_WIDTH)
    if len(good):
        values = array.take(pa.array(good)).to_numpy(zero_copy_only=False)
        joined = np.frombuffer(b"".join(values), dtype=np.uint8)
        result[good] = joined.reshape(len(good), UUID_WIDTH)
    return result


def _text_uuid_bytes(array: pa.Array) -> np.ndarray:
    """A string column of uuids (hex, hyphens ignored) as bytes; a null or
    malformed value zero.

    Private helper - single caller is uuid_bytes_of.
    Inputs: array. Output: uint8 [n, 16]. Side effects: none.
    Exceptions: none.
    """
    count = len(array)
    result = np.zeros((count, UUID_WIDTH), dtype=np.uint8)
    text = pc.fill_null(pc.replace_substring(array, "-", ""), "")
    lengths = pc.utf8_length(text).to_numpy(zero_copy_only=False)

    # Each hex digit's value by lookup; 255 marks a non-hex character
    digits = np.asarray(text.to_numpy(zero_copy_only=False), dtype=f"S{2 * UUID_WIDTH}")
    nibbles = _HEX_VALUES[digits.view(np.uint8).reshape(count, 2 * UUID_WIDTH)]
    good = (lengths == 2 * UUID_WIDTH) & (nibbles != _NOT_HEX).all(axis=1)
    packed = (nibbles[:, 0::2] << 4) | nibbles[:, 1::2]
    result[good] = packed[good]
    return result


def _hex_values() -> np.ndarray:
    """Each byte's hex digit value, _NOT_HEX for a non-digit.

    Private helper - single caller is the _HEX_VALUES constant.
    Inputs: none. Output: uint8 [256]. Side effects: none.
    Exceptions: none.
    """
    result = np.full(256, _NOT_HEX, dtype=np.uint8)
    for value, digit in enumerate(b"0123456789abcdef"):
        result[digit] = value
    for value, digit in enumerate(b"ABCDEF"):
        result[digit] = 10 + value
    return result


_NOT_HEX = 255
_HEX_VALUES = _hex_values()
