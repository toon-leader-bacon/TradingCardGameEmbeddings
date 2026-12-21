"""PassCursor: the example cursor of every planned dojo (the step
planner's ExampleCursor), walking passes of laid-out examples.

A pass is drawn in blocks of block_size examples (the last one shorter),
each block a pure function of its place (the cursor's window, the pass
index, the block index): a
TRAIN cursor keys a block's generator by (run seed, dojo, window, pass,
block) with place_generator, so a rewind followed by a peek gives the
same examples, and a block dropped from the cache is drawn again alike.
A metric pass is one block (a permutation needs the whole pass); a
contrastive TRAIN pass draws blocks as the peeks reach them, so no pass
is ever held whole.

The cursor knows nothing of a dojo's examples beyond an order type
(PassPart: its example count and slices); the drafter turns a peek's
slices into Candidates. A peek always hands the drafter at least one
part: an ended cursor's (or an empty pass's) is a zero-length slice of a
block, so a part always carries its layout's shape and an empty peek
needs no special case.
"""

import functools
import zlib
from dataclasses import dataclass
from typing import Callable, Generic, Protocol, Sequence, TypeVar

import numpy as np

from src.utils.step_planning.candidates import Candidates, DrawT
from src.utils.step_planning.example_cursors import CursorState


class PassPart(Protocol):
    """A run of laid-out examples a pass is made of."""

    @property
    def example_count(self) -> int:
        """Its examples. Inputs: none. Output: int >= 0.
        Side effects: none. Exceptions: none."""
        ...

    def sliced(self: "PartT", start: int, stop: int) -> "PartT":
        """Its examples [start, stop) (clipped to its count).
        Inputs: start, stop. Output: the same type. Side effects: none.
        Exceptions: none."""
        ...


PartT = TypeVar("PartT", bound=PassPart)


@dataclass(frozen=True)
class PassPlan(Generic[PartT]):
    """What a cursor walks.

    length: every pass's examples (>= 0). block_size: a block's examples
    (>= 1; the last block of a pass is shorter). block_of: (window, pass
    index, block index) -> that block, a pure function of its arguments
    (the cursor passes its own window; a pass of length 0 still has block
    0, empty).
    """

    length: int
    block_size: int
    block_of: Callable[[int, int, int], PartT]

    @classmethod
    def whole(cls, order: PartT) -> "PassPlan[PartT]":
        """One pass of one block, order itself (a scoring pass drawn when
        its cursor is built).

        Inputs: order. Output: PassPlan. Side effects: none.
        Exceptions: none.

        Example:
            >>> PassPlan.whole(order).length == order.example_count
            True
        """
        return cls(
            order.example_count,
            max(order.example_count, 1),
            functools.partial(_given, order),
        )


def place_generator(seed: int, name: str, *place: int) -> np.random.Generator:
    """The generator of one place of a dojo's draws: keyed by the run's
    seed, a stable key of the dojo's name (crc32) and the place.

    Inputs: seed (>= 0), name, place (non-negative ints: window, pass,
        block, ...). Output: np.random.Generator. Side effects: none.
    Exceptions: ValueError for a negative seed or place entry.

    Example:
        >>> place_generator(0, "decks.mtg", 3, 0, 1).integers(10)
        0
    """
    return np.random.default_rng((seed, zlib.crc32(name.encode()), *place))


class PassCursor(Generic[PartT, DrawT]):
    """Satisfies ExampleCursor[DrawT]: passes of a PassPlan, one window's."""

    def __init__(
        self,
        plan: PassPlan[PartT],
        window: int,
        candidates_of: Callable[[Sequence[PartT]], Candidates[DrawT]],
        *,
        ends: bool,
    ) -> None:
        """Inputs: plan, window (the run-wide window number, or
            SCORING_WINDOW), candidates_of (a peek's slices, in order ->
            its candidates), ends (True: one pass, then nothing; False:
            pass after pass), keyword-only.
        Output: none. Side effects: none.
        Exceptions: ValueError for a block size below 1, or an endless
            plan whose passes are empty.

        Example:
            >>> PassCursor(plan, 3, drafter.candidates_of, ends=False)
        """
        # Validate inputs
        if plan.block_size < 1:
            raise ValueError(f"a pass block holds >= 1 example, got {plan.block_size}")
        if not ends and plan.length < 1:
            raise ValueError("an endless cursor needs passes of >= 1 example")
        self._plan = plan
        self._window = window
        self._candidates_of = candidates_of
        self._ends = ends
        self._pass_index = 0
        self._position = 0
        self._peeked = 0
        self._cache: dict[tuple[int, int], PartT] = {}

    def peek(self, max_examples: int) -> Candidates[DrawT]:
        """See ExampleCursor: the next max_examples examples, crossing
        into later passes unless the cursor ends.

        Example:
            >>> cursor.peek(512).segments[0].example_count
            512
        """
        # Validate inputs
        if max_examples < 1:
            raise ValueError(f"a peek asks for >= 1 example, got {max_examples}")

        # Slices of the blocks from the position on, pass after pass
        parts = self._parts_from(max_examples)
        return self._candidates_of(parts)

    def advance(self, used: int) -> None:
        """See ExampleCursor: past used examples of the last peek, into
        later passes; blocks behind the position leave the cache, and the
        next advance needs a new peek.

        Example:
            >>> cursor.advance(fill.examples_kept)
        """
        if not 0 <= used <= self._peeked:
            raise ValueError(f"{used} examples used, {self._peeked} were peeked")
        self._position += used

        # Into the next pass for each whole pass passed (never past the end)
        while not self._ends and self._position >= self._plan.length:
            self._position -= self._plan.length
            self._pass_index += 1

        # Blocks behind the position are not needed again until a rewind
        here = (self._pass_index, self._position // self._plan.block_size)
        self._cache = {place: b for place, b in self._cache.items() if place >= here}
        self._peeked = 0

    def position(self) -> CursorState:
        """See ExampleCursor. Example: >>> saved = cursor.position()"""
        return CursorState(self._window, self._pass_index, self._position)

    def rewind(self, state: CursorState) -> None:
        """See ExampleCursor: refuses another window's state.

        Example:
            >>> cursor.rewind(saved)
        """
        if state.window != self._window:
            raise ValueError(f"{state} is not of this cursor's window {self._window}")
        self._pass_index = state.pass_index
        self._position = state.position
        self._peeked = 0

    def _parts_from(self, count: int) -> list[PartT]:
        """The next count examples (fewer at an ending cursor's end) as
        block slices, in order.

        Private helper - single consumer is peek. Inputs: count (>= 1).
        Output: list of at least one part (a zero-length slice once an
            ending cursor ended or its pass is empty).
        Side effects: caches the blocks read; records the peek's count.
        Exceptions: none.
        """
        result: list[PartT] = []
        length, size = self._plan.length, self._plan.block_size
        pass_index, position, remaining = self._pass_index, self._position, count

        # The rest of each block in turn, crossing passes unless it ends
        while remaining > 0 and position < length:
            block_index = position // size
            block = self._block(pass_index, block_index)
            start = position - block_index * size
            taken = min(remaining, block.example_count - start)
            if taken <= 0:
                break
            result.append(block.sliced(start, start + taken))
            remaining -= taken
            position += taken
            if position >= length and not self._ends:
                pass_index, position = pass_index + 1, 0

        # No example: a zero-length slice keeps the layout's shape
        if not result:
            block = self._block(pass_index, max(min(position, length - 1), 0) // size)
            end = block.example_count
            result.append(block.sliced(end, end))
        self._peeked = count - remaining
        return result

    def _block(self, pass_index: int, block_index: int) -> PartT:
        """A block, drawn once and cached.

        Private helper - single consumer is _parts_from (the cursor adds
        its window to the block's place).
        Inputs: pass_index, block_index. Output: PartT.
        Side effects: the cache. Exceptions: none.
        """
        place = (pass_index, block_index)
        result = self._cache.get(place)
        if result is None:
            result = self._plan.block_of(self._window, pass_index, block_index)
            self._cache[place] = result
        return result


def _given(order: PartT, window: int, pass_index: int, block_index: int) -> PartT:
    """PassPlan.whole's block: the order it was given.

    Private helper - single consumer is PassPlan.whole.
    Inputs: order, window, pass_index, block_index (unused).
    Output: order. Side effects: none. Exceptions: none.
    """
    return order
