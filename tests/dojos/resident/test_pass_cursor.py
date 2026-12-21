"""Tests for the shared pass cursor (pass_cursor.py) over a fake part of
example ids: peeks across blocks and passes, the short last block,
pruning and redraws, rewinds, the zero-length slice of an ended or
empty pass, and the refused plans."""

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pytest

from src.dojos.resident.pass_cursor import PassCursor, PassPlan, place_generator
from src.utils.step_planning.example_cursors import CursorState

LENGTH, SIZE = 7, 3


@dataclass(frozen=True)
class _Part:
    """A PassPart of ids: pass * 100 + position in the pass."""

    ids: np.ndarray

    @property
    def example_count(self) -> int:
        return len(self.ids)

    def sliced(self, start: int, stop: int) -> "_Part":
        return _Part(self.ids[start:stop])


class _Blocks:
    """block_of over LENGTH ids a pass in blocks of SIZE, counting draws."""

    def __init__(self, length: int = LENGTH) -> None:
        self.length = length
        self.drawn: Counter[tuple[int, int, int]] = Counter()

    def __call__(self, window: int, pass_index: int, block_index: int) -> _Part:
        self.drawn[window, pass_index, block_index] += 1
        start = block_index * SIZE
        stop = min(start + SIZE, self.length)
        return _Part(pass_index * 100 + np.arange(start, stop))


def _cursor(
    blocks: _Blocks, *, ends: bool = False, window: int = 2
) -> PassCursor[_Part, list[int]]:
    plan = PassPlan(blocks.length, SIZE, blocks)
    return PassCursor(plan, window, _ids_of, ends=ends)


def _ids_of(parts: Sequence[_Part]) -> list[int]:
    assert parts, "a peek always has a part"
    return [int(i) for part in parts for i in part.ids]


class TestPeeks:
    def test_a_peek_spans_blocks_and_the_short_last_one(self) -> None:
        blocks = _Blocks()

        assert _cursor(blocks).peek(7) == [0, 1, 2, 3, 4, 5, 6]
        assert sorted(blocks.drawn) == [(2, 0, 0), (2, 0, 1), (2, 0, 2)]

    def test_an_endless_peek_crosses_into_the_next_pass(self) -> None:
        cursor = _cursor(_Blocks())
        cursor.peek(5)
        cursor.advance(5)

        assert cursor.peek(4) == [5, 6, 100, 101]

    def test_a_peek_moves_nothing(self) -> None:
        cursor = _cursor(_Blocks())
        cursor.peek(4)

        assert cursor.position() == CursorState(2, 0, 0)
        assert cursor.peek(2) == [0, 1]


class TestAdvance:
    def test_advance_drops_blocks_behind_the_position_only(self) -> None:
        blocks = _Blocks()
        cursor = _cursor(blocks)
        cursor.peek(7)

        cursor.advance(4)
        cursor.peek(3)
        cursor.rewind(CursorState(2, 0, 0))
        cursor.peek(1)

        # Block 0 (behind the position) was dropped and is drawn again
        assert blocks.drawn[2, 0, 0] == 2
        # Block 1 (ids 3-5) holds the position: kept, never redrawn
        assert blocks.drawn[2, 0, 1] == 1 and blocks.drawn[2, 0, 2] == 1

    def test_advance_past_a_pass_moves_to_the_next(self) -> None:
        cursor = _cursor(_Blocks())
        cursor.peek(9)
        cursor.advance(9)

        assert cursor.position() == CursorState(2, 1, 2)

    def test_advance_beyond_the_peek_is_refused(self) -> None:
        cursor = _cursor(_Blocks())
        cursor.peek(2)
        with pytest.raises(ValueError, match="3 examples used, 2 were peeked"):
            cursor.advance(3)

    def test_a_second_advance_needs_a_new_peek(self) -> None:
        cursor = _cursor(_Blocks())
        cursor.peek(2)
        cursor.advance(2)
        with pytest.raises(ValueError, match="0 were peeked"):
            cursor.advance(1)


class TestRewind:
    def test_a_rewind_into_a_dropped_block_redraws_it_alike(self) -> None:
        blocks = _Blocks()
        cursor = _cursor(blocks)
        saved = cursor.position()
        first = cursor.peek(5)
        cursor.advance(5)
        cursor.peek(5)
        cursor.advance(5)

        cursor.rewind(saved)

        assert cursor.peek(5) == first
        assert blocks.drawn[2, 0, 0] == 2

    def test_another_window_state_is_refused(self) -> None:
        cursor = _cursor(_Blocks())
        with pytest.raises(ValueError, match="window 2"):
            cursor.rewind(CursorState(3, 0, 0))


class TestEndingCursor:
    def test_an_ended_cursor_peeks_a_zero_length_slice(self) -> None:
        seen: list[Sequence[_Part]] = []

        def recorded(parts: Sequence[_Part]) -> int:
            seen.append(parts)
            return sum(part.example_count for part in parts)

        cursor = PassCursor(PassPlan(LENGTH, SIZE, _Blocks()), 2, recorded, ends=True)
        assert cursor.peek(10) == LENGTH
        cursor.advance(LENGTH)

        assert cursor.peek(4) == 0
        assert len(seen[-1]) == 1 and seen[-1][0].example_count == 0

    def test_an_empty_pass_peeks_a_zero_length_slice(self) -> None:
        cursor = _cursor(_Blocks(length=0), ends=True)

        assert cursor.peek(3) == []
        cursor.advance(0)
        assert cursor.position() == CursorState(2, 0, 0)

    def test_a_whole_plan_is_its_one_block(self) -> None:
        part = _Part(np.arange(4))
        cursor = PassCursor(PassPlan.whole(part), 0, _ids_of, ends=True)

        assert cursor.peek(10) == [0, 1, 2, 3]


class TestRefusals:
    def test_a_block_below_one_example_is_refused(self) -> None:
        with pytest.raises(ValueError, match=">= 1 example, got 0"):
            PassCursor(PassPlan(LENGTH, 0, _Blocks()), 0, _ids_of, ends=True)

    def test_an_endless_empty_pass_is_refused(self) -> None:
        with pytest.raises(ValueError, match="endless cursor"):
            _cursor(_Blocks(length=0))


def test_place_generators_differ_by_place_and_name() -> None:
    def draws(*args: object) -> list[int]:
        return place_generator(*args).integers(1 << 30, size=4).tolist()  # type: ignore[arg-type]

    assert draws(0, "a", 1, 2) == draws(0, "a", 1, 2)
    assert draws(0, "a", 1, 2) != draws(0, "a", 2, 1)
    assert draws(0, "a", 1, 2) != draws(0, "b", 1, 2)
