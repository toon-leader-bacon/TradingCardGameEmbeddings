"""CsrIds: a ragged list of int32 id lists as one CSR pair (offsets,
ids), host only. The step planner's one ragged layout: each card's
chunk pointers, each chunk's children, each id's frontier.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True, eq=False)
class CsrIds:
    """Row r's ids are ids[offsets[r]:offsets[r + 1]].

    offsets: int64 [rows + 1], from 0, non-decreasing, ending at len(ids).
    ids: int32 [total].
    """

    offsets: np.ndarray
    ids: np.ndarray

    def __post_init__(self) -> None:
        """Refuse a malformed pair: dtypes, shape, offsets not from 0,
        decreasing, or not ending at len(ids).

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the problem.
        """
        offsets, ids = self.offsets, self.ids
        if offsets.dtype != np.int64 or offsets.ndim != 1 or len(offsets) < 1:
            raise ValueError(
                f"offsets are {offsets.dtype} {offsets.shape}, not int64 [rows + 1]"
            )
        if ids.dtype != np.int32 or ids.ndim != 1:
            raise ValueError(f"ids are {ids.dtype} {ids.shape}, not int32 [total]")
        if offsets[0] != 0 or offsets[-1] != len(ids) or (np.diff(offsets) < 0).any():
            raise ValueError(
                f"offsets must run from 0 up to {len(ids)} without decreasing"
            )

    @classmethod
    def of_lengths(cls, lengths: np.ndarray, ids: np.ndarray) -> "CsrIds":
        """The CsrIds whose row r holds lengths[r] consecutive ids.

        Inputs: lengths (int [rows], >= 0, summing to len(ids)), ids
            (int). Output: CsrIds.
        Side effects: none. Exceptions: ValueError as __post_init__.

        Example:
            >>> CsrIds.of_lengths(np.array([2, 0, 1]), np.array([4, 5, 6])).offsets
            array([0, 2, 2, 3])
        """
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        return cls(offsets, np.asarray(ids, dtype=np.int32))

    @property
    def row_count(self) -> int:
        """The number of rows. Inputs: none. Output: int. Side effects:
        none. Exceptions: none."""
        return len(self.offsets) - 1

    @cached_property
    def lengths(self) -> np.ndarray:
        """Each row's id count (computed once). Inputs: none. Output:
        int64 [rows]. Side effects: none. Exceptions: none."""
        return np.diff(self.offsets)

    def owners(self) -> np.ndarray:
        """Each id's row (vectorized).

        Inputs: none. Output: int64 [total]. Side effects: none.
        Exceptions: none.

        Example:
            >>> CsrIds.of_lengths(np.array([2, 0, 1]), np.arange(3)).owners()
            array([0, 0, 2])
        """
        return np.repeat(np.arange(self.row_count), self.lengths)

    def rows_of(self, rows: np.ndarray) -> "CsrIds":
        """The given rows, in that order (repeats allowed), as a new
        CsrIds (vectorized gather: no Python loop over rows).

        Inputs: rows (int [m], each in [0, row_count)).
        Output: CsrIds of m rows.
        Side effects: none. Exceptions: IndexError for a row out of range.

        Example:
            >>> csr.rows_of(np.array([2, 0])).ids
        """
        if len(rows) and (rows.min() < 0 or rows.max() >= self.row_count):
            raise IndexError(f"rows outside [0, {self.row_count})")
        lengths = self.lengths[rows]
        offsets = np.zeros(len(rows) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])

        # Output entry e of row i reads source entry offsets[rows[i]] + (e - start_i)
        shift = np.repeat(self.offsets[:-1][rows] - offsets[:-1], lengths)
        return CsrIds(offsets, self.ids[shift + np.arange(int(offsets[-1]))])

    def prefix(self, rows: int) -> "CsrIds":
        """The first rows rows (a view of these arrays: no copy).

        Inputs: rows (0 to row_count). Output: CsrIds.
        Side effects: none. Exceptions: ValueError outside that range.

        Example:
            >>> CsrIds.of_lengths(np.array([2, 0, 1]), np.arange(3)).prefix(1).ids
            array([0, 1])
        """
        if not 0 <= rows <= self.row_count:
            raise ValueError(f"a prefix of {rows} rows of {self.row_count}")
        return CsrIds(self.offsets[: rows + 1], self.ids[: int(self.offsets[rows])])

    def expanded(self, outer: "CsrIds") -> "CsrIds":
        """outer with each of its ids replaced by this CsrIds' row for that
        id, keeping outer's rows (vectorized: one gather).

        Inputs: outer (its ids rows of this CsrIds).
        Output: CsrIds of outer.row_count rows.
        Side effects: none. Exceptions: IndexError as rows_of.

        Example:
            >>> shapes.next_level.expanded(card_pointers)   # one level down
        """
        inner = self.rows_of(outer.ids)
        return CsrIds(inner.offsets[outer.offsets], inner.ids)

    @classmethod
    def empty(cls, rows: int) -> "CsrIds":
        """rows empty rows.

        Inputs: rows (>= 0). Output: CsrIds. Side effects: none.
        Exceptions: none.

        Example:
            >>> CsrIds.empty(3).lengths
            array([0, 0, 0])
        """
        return cls(np.zeros(rows + 1, dtype=np.int64), np.zeros(0, dtype=np.int32))

    def kept(self, mask: np.ndarray) -> "CsrIds":
        """The ids mask selects, each in its row and order (rows keep
        their places, some emptied).

        Inputs: mask (bool [total]). Output: CsrIds of the same rows.
        Side effects: none. Exceptions: ValueError for a mask of another
            length.

        Example:
            >>> csr.kept(csr.ids >= 0)
        """
        if mask.shape != self.ids.shape:
            raise ValueError(f"a mask of {mask.shape} for {len(self.ids)} ids")
        lengths = np.bincount(self.owners()[mask], minlength=self.row_count)
        return CsrIds.of_lengths(lengths, self.ids[mask])

    def joined(self, other: "CsrIds") -> "CsrIds":
        """Row by row, this row's ids then other's (vectorized).

        Inputs: other (the same row count). Output: CsrIds.
        Side effects: none. Exceptions: ValueError for another row count.

        Example:
            >>> cards.pointers.joined(decisions.added)
        """
        if other.row_count != self.row_count:
            raise ValueError(f"{other.row_count} rows joined to {self.row_count}")
        # Row r starts at both rows' starts summed: own ids, then other's
        offsets = self.offsets + other.offsets
        ids = np.empty(int(offsets[-1]), dtype=np.int32)
        ids[np.arange(len(self.ids)) + np.repeat(other.offsets[:-1], self.lengths)] = (
            self.ids
        )
        ids[np.arange(len(other.ids)) + np.repeat(self.offsets[1:], other.lengths)] = (
            other.ids
        )
        return CsrIds(offsets, ids)
