"""Input tables: one metric input's examples, in host (numpy) arrays.

One family serves the whole pipeline: the column encoders produce them,
the usability checks filter them, the split tables store them, and a
dojo copies them to the device. Each variant gathers, concatenates and
(de)serializes itself; INPUT_TABLE_KINDS maps a stored kind back to its
class.
"""

from dataclasses import dataclass
from typing import ClassVar, Mapping, Self

import numpy as np


@dataclass(frozen=True, eq=False)
class CardInputTable:
    """One card per example: card_rows int32 [examples] (UNKNOWN_ROW for
    an unknown card before the policy; the Unknown sentinel's row where a
    Placeholder stands in after it)."""

    card_rows: np.ndarray

    KIND: ClassVar[str] = "card"

    @property
    def count(self) -> int:
        """Examples. Inputs: none. Output: int. Side effects: none.
        Exceptions: none.

        Example:
            >>> CardInputTable(np.array([3, 4], dtype=np.int32)).count
            2
        """
        return len(self.card_rows)

    def gathered(self, ids: np.ndarray) -> "CardInputTable":
        """The examples ids (any order, repeats allowed).

        Inputs: ids (int64 [k]). Output: CardInputTable of k examples.
        Side effects: none. Exceptions: IndexError for an id out of range.

        Example:
            >>> CardInputTable(np.array([5, 7])).gathered(np.array([1, 1])).card_rows
            array([7, 7])
        """
        return CardInputTable(self.card_rows[ids])

    @classmethod
    def concatenated(cls, parts: list[Self]) -> Self:
        """parts' examples in order.

        Inputs: parts (non-empty). Output: CardInputTable.
        Side effects: none. Exceptions: ValueError for no parts.

        Example:
            >>> CardInputTable.concatenated([table, table]).count == 2 * table.count
            True
        """
        _require_parts(parts)
        return cls(np.concatenate([part.card_rows for part in parts]))

    def arrays(self) -> dict[str, np.ndarray]:
        """Its arrays by field name (for saving).

        Inputs: none. Output: dict. Side effects: none. Exceptions: none.

        Example:
            >>> sorted(table.arrays())
            ['card_rows']
        """
        return {"card_rows": self.card_rows}

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> Self:
        """The table arrays() gave.

        Inputs: arrays. Output: CardInputTable. Side effects: none.
        Exceptions: KeyError for a missing array.

        Example:
            >>> CardInputTable.from_arrays(table.arrays()).count == table.count
            True
        """
        return cls(arrays["card_rows"])


@dataclass(frozen=True, eq=False)
class CardListInputTable:
    """A list of cards per example, as CSR: card_rows int32 [entries],
    offsets int64 [examples + 1] from 0, copies float32 [entries] or
    None without a copies column."""

    card_rows: np.ndarray
    offsets: np.ndarray
    copies: np.ndarray | None

    KIND: ClassVar[str] = "card_list"

    @property
    def count(self) -> int:
        """Examples. Inputs: none. Output: int. Side effects: none.
        Exceptions: none.

        Example:
            >>> lists.count
            2
        """
        return len(self.offsets) - 1

    def lengths(self) -> np.ndarray:
        """Each list's length. Inputs: none. Output: int64 [examples].
        Side effects: none. Exceptions: none.

        Example:
            >>> lists.lengths()
            array([3, 0])
        """
        return np.diff(self.offsets)

    def list_of_entries(self) -> np.ndarray:
        """Each entry's list (example) index.

        Inputs: none. Output: int64 [entries]. Side effects: none.
        Exceptions: none.

        Example:
            >>> CardListInputTable(rows, np.array([0, 2, 3]), None).list_of_entries()
            array([0, 0, 1])
        """
        return entries_of_lists(self.offsets)

    def gathered(self, ids: np.ndarray) -> "CardListInputTable":
        """The lists of examples ids (any order, repeats allowed),
        re-packed: each list's entries contiguous, in ids order.

        Inputs: ids (int64 [k]). Output: CardListInputTable of k lists.
        Side effects: none. Exceptions: IndexError for an id out of range.

        Example:
            >>> lists.gathered(np.array([0])).offsets
            array([0, 3])
        """
        ids = np.asarray(ids, dtype=np.int64)
        starts = self.offsets[ids]
        lengths = self.offsets[ids + 1] - starts
        offsets = offsets_of(lengths)
        positions = np.repeat(starts - offsets[:-1], lengths) + np.arange(
            offsets[-1], dtype=np.int64
        )
        copies = None if self.copies is None else self.copies[positions]
        return CardListInputTable(self.card_rows[positions], offsets, copies)

    def kept(self, keep_entries: np.ndarray) -> "CardListInputTable":
        """Only the entries keep_entries marks; each list keeps its place
        (possibly empty).

        Inputs: keep_entries (bool [entries]).
        Output: CardListInputTable, same count. Side effects: none.
        Exceptions: none.

        Example:
            >>> lists.kept(np.array([True, False, True])).offsets
            array([0, 2, 2])
        """
        kept_per_list = np.bincount(
            self.list_of_entries()[keep_entries], minlength=self.count
        )
        copies = None if self.copies is None else self.copies[keep_entries]
        return CardListInputTable(
            self.card_rows[keep_entries], offsets_of(kept_per_list), copies
        )

    def with_rows(self, card_rows: np.ndarray) -> "CardListInputTable":
        """The same lists over other card rows (one per entry).

        Inputs: card_rows (int32 [entries]). Output: CardListInputTable.
        Side effects: none. Exceptions: none.

        Example:
            >>> lists.with_rows(placeheld).offsets is lists.offsets
            True
        """
        return CardListInputTable(card_rows, self.offsets, self.copies)

    @classmethod
    def concatenated(cls, parts: list[Self]) -> Self:
        """parts' lists in order, offsets shifted.

        Inputs: parts (non-empty; copies on all or none).
        Output: CardListInputTable. Side effects: none.
        Exceptions: ValueError for no parts.

        Example:
            >>> CardListInputTable.concatenated([lists, lists]).count
            4
        """
        _require_parts(parts)
        lengths = np.concatenate([part.lengths() for part in parts])
        return cls(
            np.concatenate([part.card_rows for part in parts]),
            offsets_of(lengths),
            _concatenated_or_none([part.copies for part in parts]),
        )

    def arrays(self) -> dict[str, np.ndarray]:
        """Its arrays by field name (copies only when present).

        Inputs: none. Output: dict. Side effects: none. Exceptions: none.

        Example:
            >>> sorted(lists.arrays())
            ['card_rows', 'offsets']
        """
        result = {"card_rows": self.card_rows, "offsets": self.offsets}
        if self.copies is not None:
            result["copies"] = self.copies
        return result

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> Self:
        """The table arrays() gave.

        Inputs: arrays. Output: CardListInputTable. Side effects: none.
        Exceptions: KeyError for a missing array.

        Example:
            >>> CardListInputTable.from_arrays(lists.arrays()).count == lists.count
            True
        """
        return cls(arrays["card_rows"], arrays["offsets"], arrays.get("copies"))


@dataclass(frozen=True, eq=False)
class DeckInputTable:
    """A deck per example.

    deck_ids: int64 [examples], into the deck table of the example's game
        (SplitTables.deck_sources names it); -1 for a deck the snapshot
        lacks, before the usability checks drop it.
    excluded_rows: int32 [examples], the card left out of each deck
        (UNKNOWN_ROW for none), or None without DeckColumn.excluding.
    extra: the always-included cards, or None without them.
    """

    deck_ids: np.ndarray
    excluded_rows: np.ndarray | None
    extra: CardListInputTable | None

    KIND: ClassVar[str] = "deck"

    @property
    def count(self) -> int:
        """Examples. Inputs: none. Output: int. Side effects: none.
        Exceptions: none.

        Example:
            >>> decks.count
            2
        """
        return len(self.deck_ids)

    def gathered(self, ids: np.ndarray) -> "DeckInputTable":
        """The examples ids (any order, repeats allowed).

        Inputs: ids (int64 [k]). Output: DeckInputTable of k examples.
        Side effects: none. Exceptions: IndexError for an id out of range.

        Example:
            >>> decks.gathered(np.array([1])).deck_ids
            array([-1])
        """
        return DeckInputTable(
            self.deck_ids[ids],
            None if self.excluded_rows is None else self.excluded_rows[ids],
            None if self.extra is None else self.extra.gathered(ids),
        )

    def with_extra(self, extra: CardListInputTable | None) -> "DeckInputTable":
        """The same decks with other always-included cards.

        Inputs: extra. Output: DeckInputTable. Side effects: none.
        Exceptions: none.

        Example:
            >>> decks.with_extra(None).extra is None
            True
        """
        return DeckInputTable(self.deck_ids, self.excluded_rows, extra)

    @classmethod
    def concatenated(cls, parts: list[Self]) -> Self:
        """parts' decks in order.

        Inputs: parts (non-empty, the same optional fields).
        Output: DeckInputTable. Side effects: none.
        Exceptions: ValueError for no parts.

        Example:
            >>> DeckInputTable.concatenated([decks, decks]).count
            4
        """
        _require_parts(parts)
        extras = [part.extra for part in parts if part.extra is not None]
        return cls(
            np.concatenate([part.deck_ids for part in parts]),
            _concatenated_or_none([part.excluded_rows for part in parts]),
            CardListInputTable.concatenated(extras) if extras else None,
        )

    def arrays(self) -> dict[str, np.ndarray]:
        """Its arrays by field name; the extra lists' under "extra.".

        Inputs: none. Output: dict. Side effects: none. Exceptions: none.

        Example:
            >>> sorted(decks.arrays())
            ['deck_ids']
        """
        result = {"deck_ids": self.deck_ids}
        if self.excluded_rows is not None:
            result["excluded_rows"] = self.excluded_rows
        if self.extra is not None:
            for name, array in self.extra.arrays().items():
                result[f"extra.{name}"] = array
        return result

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> Self:
        """The table arrays() gave.

        Inputs: arrays. Output: DeckInputTable. Side effects: none.
        Exceptions: KeyError for a missing array.

        Example:
            >>> DeckInputTable.from_arrays(decks.arrays()).count == decks.count
            True
        """
        extra_arrays = {
            name.removeprefix("extra."): array
            for name, array in arrays.items()
            if name.startswith("extra.")
        }
        extra = CardListInputTable.from_arrays(extra_arrays) if extra_arrays else None
        return cls(arrays["deck_ids"], arrays.get("excluded_rows"), extra)


InputTable = CardInputTable | CardListInputTable | DeckInputTable

# Each variant by its stored KIND
INPUT_TABLE_KINDS: Mapping[str, type[InputTable]] = {
    kind.KIND: kind for kind in (CardInputTable, CardListInputTable, DeckInputTable)
}


@dataclass(frozen=True, eq=False)
class ExampleLabels:
    """Labels, one per example, typed by the declaration's LabelColumn.

    values: FloatLabel float32 [n]; ClassLabel / BucketedClassLabel int64
        [n] class indices; MultiHotLabel float32 [n, V] of 0 and 1;
        DistributionLabel float32 [n, V], rows summing to 1;
        MaskedVectorLabel float32 [n, size] (0 where unobserved);
        PickIndexLabel int64 [n], the option index (the option count for
        a skip).
    mask: MaskedVectorLabel's bool [n, size] observed buckets; else None.
    """

    values: np.ndarray
    mask: np.ndarray | None

    def gathered(self, ids: np.ndarray) -> "ExampleLabels":
        """The labels of examples ids.

        Inputs: ids (int64 [k]). Output: ExampleLabels. Side effects:
            none. Exceptions: IndexError for an id out of range.

        Example:
            >>> labels.gathered(np.array([0])).values.shape
            (1,)
        """
        return ExampleLabels(
            self.values[ids], None if self.mask is None else self.mask[ids]
        )

    @classmethod
    def concatenated(cls, parts: list[Self]) -> Self:
        """parts' labels in order.

        Inputs: parts (non-empty). Output: ExampleLabels.
        Side effects: none. Exceptions: ValueError for no parts.

        Example:
            >>> ExampleLabels.concatenated([labels, labels]).values.shape[0]
            4
        """
        _require_parts(parts)
        return cls(
            np.concatenate([part.values for part in parts]),
            _concatenated_or_none([part.mask for part in parts]),
        )


def entries_of_lists(offsets: np.ndarray) -> np.ndarray:
    """Each entry's list index, from CSR offsets.

    Inputs: offsets (integers [n + 1], from 0). Output: int64 [entries].
    Side effects: none. Exceptions: none.

    Example:
        >>> entries_of_lists(np.array([0, 2, 2, 3]))
        array([0, 0, 2])
    """
    return np.repeat(np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets))


def offsets_of(lengths: np.ndarray) -> np.ndarray:
    """CSR offsets of lists of lengths.

    Inputs: lengths (integers [n]). Output: int64 [n + 1], from 0.
    Side effects: none. Exceptions: none.

    Example:
        >>> offsets_of(np.array([2, 0, 1]))
        array([0, 2, 2, 3])
    """
    result = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=result[1:])
    return result


def concatenated_tables(parts: list[InputTable]) -> InputTable:
    """parts (one variant) concatenated by that variant.

    Inputs: parts (non-empty, all the first's variant).
    Output: InputTable. Side effects: none.
    Exceptions: ValueError for no parts; TypeError for mixed variants.

    Example:
        >>> concatenated_tables([table, table]).count == 2 * table.count
        True
    """
    _require_parts(parts)
    kind = type(parts[0])
    if any(type(part) is not kind for part in parts):
        raise TypeError("cannot concatenate input tables of different kinds")
    return kind.concatenated(parts)  # type: ignore[arg-type]


def _concatenated_or_none(arrays: list[np.ndarray | None]) -> np.ndarray | None:
    """The arrays concatenated, or None when the first is None.

    Private helper - callers are the variants' concatenated.
    Inputs: arrays (non-empty). Output: ndarray or None.
    Side effects: none. Exceptions: none.
    """
    if arrays[0] is None:
        return None
    return np.concatenate([array for array in arrays if array is not None])


def _require_parts(parts: list) -> None:  # type: ignore[type-arg]
    """Raise for an empty list.

    Private helper - callers are the concatenations.
    Inputs: parts. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    if not parts:
        raise ValueError("nothing to concatenate")
