"""A metric example's inputs as card lists, on the host: what a step's
candidate rows are built from.

Every input kind becomes one card list per example: a card is a list of
one, a card list is itself, and a deck is its entries on the split under
its input's policy (Placeholder: every entry, those past the split's
visible prefix replaced by the game's Unknown row; DropCard and
DropExample: the visible prefix), without its excluded card, with its
copy counts unless the deck column is distinct, followed by its
always-included cards. Only the examples a peek takes are expanded;
row_bounds sizes every example of a split without expanding decks.
"""

from typing import Mapping, NamedTuple

import numpy as np

from src.dojos.tensor_tables.columns import DeckColumn, InputColumn, Placeholder
from src.dojos.tensor_tables.deck_table import DeckTable
from src.dojos.tensor_tables.input_tables import (
    CardInputTable,
    CardListInputTable,
    DeckInputTable,
    InputTable,
    offsets_of,
)
from src.schema.splits import Split


class GameView(NamedTuple):
    """One game's view on one split, for expanding its inputs.

    split: the examples' split (a deck's visible prefix is this split's).
    unknown_row: the game's Unknown sentinel row (Placeholder's card).
    deck_tables: per deck input name, the game's deck table it reads.
    """

    split: Split
    unknown_row: int
    deck_tables: Mapping[str, DeckTable]


def row_bounds(column: InputColumn, table: InputTable, view: GameView) -> np.ndarray:
    """An upper bound on each example's rows from this input: exact but
    for a deck's excluded card (counted as if present), so a peek sized
    by bounds never holds more rows than it allows.

    Inputs: column (the input's declaration), table (its examples), view.
    Output: int64 [examples]. Side effects: none.
    Exceptions: KeyError for a deck input without its table in view.

    Example:
        >>> row_bounds(card_column, CardInputTable(rows), view)
        array([1, 1, 1])
    """
    match table:
        case CardInputTable():
            return np.ones(table.count, dtype=np.int64)
        case CardListInputTable():
            return table.lengths().astype(np.int64)
        case DeckInputTable():
            return _deck_row_bounds(column, table, view)


def card_lists(
    column: InputColumn, table: InputTable, view: GameView
) -> CardListInputTable:
    """This input of every example in table as one card list each (the
    module docstring's expansion).

    Inputs: column, table (usually a peek's few examples), view.
    Output: CardListInputTable of table.count lists; copies float32 per
        entry, or None when every entry counts once.
    Side effects: none. Exceptions: KeyError for a deck input without
        its table in view.

    Example:
        >>> card_lists(deck_column, decks, view).lengths()
        array([60, 59])
    """
    match table:
        case CardInputTable():
            offsets = np.arange(table.count + 1, dtype=np.int64)
            return CardListInputTable(table.card_rows, offsets, None)
        case CardListInputTable():
            return table
        case DeckInputTable():
            return _deck_lists(column, table, view)


def joined_lists(parts: list[CardListInputTable]) -> CardListInputTable:
    """Per example, the entries of every part in order (parts of equal
    counts): example e's list is parts[0]'s list e, then parts[1]'s, ...

    Inputs: parts (non-empty, equal counts).
    Output: CardListInputTable; copies None only when every part's is.
    Side effects: none. Exceptions: ValueError for no parts or unequal
        counts.

    Example:
        >>> joined_lists([one_each, two_each]).lengths()
        array([3, 3])
    """
    if not parts or any(part.count != parts[0].count for part in parts):
        raise ValueError("joined lists need at least one part, all of one count")
    count, width = parts[0].count, len(parts)

    # Copies on every part when any part has them (1 where absent)
    if any(part.copies is not None for part in parts):
        parts = [with_copies(part) for part in parts]

    # Every part's lists, interleaved by example, then merged per example
    stacked = CardListInputTable.concatenated(parts)
    interleaved = stacked.gathered(
        np.arange(width * count).reshape(width, count).T.ravel()
    )
    lengths = interleaved.lengths().reshape(count, width).sum(axis=1)
    return CardListInputTable(
        interleaved.card_rows, offsets_of(lengths), interleaved.copies
    )


def _deck_row_bounds(
    column: InputColumn, decks: DeckInputTable, view: GameView
) -> np.ndarray:
    """Each deck example's rows: its policy's length on the split plus its
    always-included cards.

    Private helper - single caller is row_bounds.
    Inputs: column, decks, view. Output: int64 [examples].
    Side effects: none. Exceptions: KeyError.
    """
    table = view.deck_tables[column.name]
    ids = decks.deck_ids.astype(np.int64)
    if _shows_every_entry(column):
        lengths = np.diff(table.host_offsets)[ids]
    else:
        lengths = table.host_visible_counts[view.split][ids].astype(np.int64)
    if decks.extra is not None:
        lengths = lengths + decks.extra.lengths()
    return lengths.astype(np.int64)


def _deck_lists(
    column: InputColumn, decks: DeckInputTable, view: GameView
) -> CardListInputTable:
    """The deck examples' lists (the module docstring's expansion).

    Private helper - single caller is card_lists.
    Inputs: column, decks, view. Output: CardListInputTable.
    Side effects: none. Exceptions: KeyError.
    """
    table = view.deck_tables[column.name]
    ids = decks.deck_ids.astype(np.int64)
    starts = table.host_offsets[ids]
    visible = table.host_visible_counts[view.split][ids].astype(np.int64)
    every = _shows_every_entry(column)
    lengths = table.host_offsets[ids + 1] - starts if every else visible

    # Each example's entries; hidden ones the Unknown row (Placeholder)
    positions = _span_positions(starts, lengths)
    owners = np.repeat(np.arange(len(ids), dtype=np.int64), lengths)
    rows = table.host_card_rows[positions].astype(np.int32)
    if every:
        hidden = positions - starts[owners] >= visible[owners]
        rows = np.where(hidden, view.unknown_row, rows).astype(np.int32)
    copies = None
    if not _deck_encoder(column).distinct:
        copies = table.host_copies[positions].astype(np.float32)

    # Without the excluded card, then the always-included cards
    keep = np.ones(len(rows), dtype=bool)
    if decks.excluded_rows is not None:
        keep = rows != decks.excluded_rows[owners]
    kept_lengths = np.bincount(owners[keep], minlength=len(ids))
    result = CardListInputTable(
        rows[keep], offsets_of(kept_lengths), None if copies is None else copies[keep]
    )
    if decks.extra is None:
        return result
    return joined_lists([result, decks.extra])


def _shows_every_entry(column: InputColumn) -> bool:
    """Whether a deck input keeps its hidden entries (as Unknown rows):
    Placeholder does; DropCard and DropExample keep the visible prefix.

    Private helper - callers are the deck helpers.
    Inputs: column. Output: bool. Side effects: none. Exceptions: none.
    """
    return isinstance(column.policy, Placeholder)


def _deck_encoder(column: InputColumn) -> DeckColumn:
    """column's DeckColumn encoder.

    Private helper - callers are the deck helpers.
    Inputs: column. Output: DeckColumn. Side effects: none.
    Exceptions: none (the declaration matched the table to the encoder).
    """
    assert isinstance(column.encoder, DeckColumn)
    return column.encoder


def _span_positions(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Every position of the spans [start, start + length), in order.

    Private helper - single caller is _deck_lists.
    Inputs: starts, lengths (int64 [n]). Output: int64 [sum(lengths)].
    Side effects: none. Exceptions: none.
    """
    offsets = offsets_of(lengths)
    return np.repeat(starts - offsets[:-1], lengths) + np.arange(
        offsets[-1], dtype=np.int64
    )


def with_copies(lists: CardListInputTable) -> CardListInputTable:
    """lists with copies (1 for every entry when it has none).

    Inputs: lists. Output: CardListInputTable. Side effects: none.
    Exceptions: none.

    Example:
        >>> with_copies(lists).copies
        array([1., 1., 1.], dtype=float32)
    """
    if lists.copies is not None:
        return lists
    ones = np.ones(len(lists.card_rows), dtype=np.float32)
    return CardListInputTable(lists.card_rows, lists.offsets, ones)
