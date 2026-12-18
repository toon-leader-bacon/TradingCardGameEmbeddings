"""Tests for longest_fitting_length: the longest length that fits, over
a monotone fit."""

import pytest

from src.training.resident.slice_lengths import longest_fitting_length


class TestLongestFittingLength:
    @pytest.mark.parametrize("limit", [1, 2, 37, 99, 100])
    def test_finds_the_longest_length_that_fits(self, limit: int) -> None:
        assert longest_fitting_length(1, 100, lambda n: n <= limit) == limit

    def test_none_when_the_lowest_does_not_fit(self) -> None:
        assert longest_fitting_length(5, 100, lambda n: n <= 4) is None

    def test_the_whole_range_is_tried_first(self) -> None:
        tried: list[int] = []

        def fits(length: int) -> bool:
            tried.append(length)
            return True

        assert longest_fitting_length(1, 100, fits) == 100
        assert tried == [100]

    def test_a_single_length(self) -> None:
        assert longest_fitting_length(3, 3, lambda n: True) == 3

    @pytest.mark.parametrize("lowest, longest", [(0, 5), (6, 5)])
    def test_a_bad_range_is_refused(self, lowest: int, longest: int) -> None:
        with pytest.raises(ValueError, match="lowest <= longest"):
            longest_fitting_length(lowest, longest, lambda n: True)
