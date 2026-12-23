"""Tests for CsrIds."""

import numpy as np
import pytest

from src.utils.step_planning.csr_ids import CsrIds


def _csr() -> CsrIds:
    return CsrIds.of_lengths(np.array([2, 0, 3]), np.array([10, 11, 20, 21, 22]))


class TestCsrIds:
    def test_of_lengths(self) -> None:
        csr = _csr()

        assert csr.offsets.tolist() == [0, 2, 2, 5]
        assert csr.ids.dtype == np.int32
        assert csr.row_count == 3
        assert csr.lengths.tolist() == [2, 0, 3]
        assert csr.owners().tolist() == [0, 0, 2, 2, 2]

    def test_rows_of_gathers_rows_in_order_with_repeats(self) -> None:
        picked = _csr().rows_of(np.array([2, 1, 0, 2]))

        assert picked.lengths.tolist() == [3, 0, 2, 3]
        assert picked.ids.tolist() == [20, 21, 22, 10, 11, 20, 21, 22]

    @pytest.mark.parametrize(
        "rows, ids", [(0, []), (1, [10, 11]), (3, [10, 11, 20, 21, 22])]
    )
    def test_a_prefix_is_the_first_rows(self, rows: int, ids: list[int]) -> None:
        prefix = _csr().prefix(rows)

        assert prefix.row_count == rows
        assert prefix.ids.tolist() == ids

    def test_a_prefix_past_the_rows_is_refused(self) -> None:
        with pytest.raises(ValueError, match="prefix of 4 rows"):
            _csr().prefix(4)

    def test_rows_of_nothing(self) -> None:
        picked = _csr().rows_of(np.array([], dtype=np.int64))

        assert picked.row_count == 0
        assert len(picked.ids) == 0

    def test_expanded_replaces_each_id_by_its_row_keeping_outer_rows(self) -> None:
        inner = _csr()  # 0 -> [10, 11], 1 -> [], 2 -> [20, 21, 22]
        outer = CsrIds.of_lengths(np.array([2, 1, 0]), np.array([2, 1, 0]))

        result = inner.expanded(outer)

        assert result.lengths.tolist() == [3, 2, 0]
        assert result.ids.tolist() == [20, 21, 22, 10, 11]

    def test_a_row_out_of_range_is_refused(self) -> None:
        with pytest.raises(IndexError, match="rows outside"):
            _csr().rows_of(np.array([3]))

    @pytest.mark.parametrize(
        "offsets, ids",
        [
            (np.array([0, 2], dtype=np.int32), np.zeros(2, np.int32)),
            (np.array([0, 2], dtype=np.int64), np.zeros(2, np.int64)),
            (np.array([1, 2], dtype=np.int64), np.zeros(2, np.int32)),
            (np.array([0, 2, 1, 2], dtype=np.int64), np.zeros(2, np.int32)),
            (np.array([0, 3], dtype=np.int64), np.zeros(2, np.int32)),
        ],
    )
    def test_a_malformed_pair_is_refused(
        self, offsets: np.ndarray, ids: np.ndarray
    ) -> None:
        with pytest.raises(ValueError):
            CsrIds(offsets, ids)


class TestKeptJoinedEmpty:
    def test_kept_keeps_rows_in_place(self) -> None:
        csr = CsrIds.of_lengths(np.array([2, 1, 2]), np.array([1, -1, 2, -1, 3]))

        kept = csr.kept(csr.ids >= 0)

        assert kept.lengths.tolist() == [1, 1, 1]
        assert kept.ids.tolist() == [1, 2, 3]

    def test_joined_puts_each_rows_ids_after_its_own(self) -> None:
        left = CsrIds.of_lengths(np.array([1, 0, 2]), np.array([1, 2, 3]))
        right = CsrIds.of_lengths(np.array([1, 1, 0]), np.array([7, 8]))

        joined = left.joined(right)

        assert joined.lengths.tolist() == [2, 1, 2]
        assert joined.ids.tolist() == [1, 7, 8, 2, 3]

    def test_joined_refuses_other_row_counts(self) -> None:
        with pytest.raises(ValueError):
            CsrIds.empty(2).joined(CsrIds.empty(3))

    def test_empty(self) -> None:
        assert CsrIds.empty(3).lengths.tolist() == [0, 0, 0]
