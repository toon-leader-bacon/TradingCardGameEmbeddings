"""ExampleCursor: a dojo's examples in use order, pulled by the step
planner's caller in blocks (one peek per step), and FixedCardsCursor, the
cursor of round scoring and the final check (one game's cards in a fixed
order, each card its own example).

An example's content depends only on the cursor's seed and its place,
so a rewind followed by a peek gives the same examples. A cursor that
ends (a scoring pass, fixed cards) says so by peeking no examples.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.schema.game_id import GameId
from src.utils.step_planning.candidates import (
    CandidateSegment,
    Candidates,
    DrawT,
    ExampleBounds,
)


@dataclass(frozen=True)
class CursorState:
    """window: the window number whose examples the cursor walks.
    pass_index: the pass. position: the next unused example in it."""

    window: int
    pass_index: int
    position: int


class ExampleCursor(Protocol[DrawT]):
    """A dojo's examples in use order (passes over its resident examples;
    a scoring or fixed-card cursor ends after one pass)."""

    def peek(self, max_examples: int) -> Candidates[DrawT]:
        """The next max_examples examples without advancing.

        Inputs: max_examples (>= 1). Output: Candidates (fewer examples at
            an ending cursor's end, none once it ended).
        Side effects: none on the position; a cursor may record the
            peek's count (advance's bound) and cache what it drew.
        Exceptions: ValueError below 1.
        """
        ...

    def advance(self, used: int) -> None:
        """Move past the first used examples of the last peek.

        Inputs: used (0 to the last peek's count). Output: none.
        Side effects: the position. Exceptions: ValueError out of range.
        """
        ...

    def position(self) -> CursorState:
        """Where the cursor is. Inputs: none. Output: CursorState.
        Side effects: none. Exceptions: none."""
        ...

    def rewind(self, state: CursorState) -> None:
        """Go back to state.

        Inputs: state (one this cursor reported). Output: none.
        Side effects: the position.
        Exceptions: ValueError for another window's state.
        """
        ...


class FixedCardsCursor:
    """One game's cards in the given order (identity, no permutation),
    each card its own example and group, under one chain; ends after the
    last card. Bounds (1, None); window 0, pass 0. Its rows are real
    cards: none is absent.

    Example:
        >>> cursor = FixedCardsCursor(GameId.MTG, scored_rows, empty_chain)
        >>> candidates = cursor.peek(planner.examples_to_peek(1))
    """

    BOUNDS = ExampleBounds(1, None)

    def __init__(self, game: GameId, rows: np.ndarray, chain_index: int) -> None:
        """Inputs: game, rows (card snapshot rows, int [n]), chain_index.
        Output: none. Side effects: copies rows (read-only).
        Exceptions: none.
        """
        self._game = game
        self._rows = rows.astype(np.int64)
        self._rows.flags.writeable = False
        self._chain_index = chain_index
        self._position = 0

    def peek(self, max_examples: int) -> Candidates[None]:
        """The next max_examples cards (fewer at the end, none after it) as
        one singles segment.

        Inputs: max_examples (>= 1). Output: Candidates[None].
        Side effects: none. Exceptions: ValueError for max_examples < 1.

        Example:
            >>> cursor.peek(1024).example_count
        """
        if max_examples < 1:
            raise ValueError(f"a peek asks for >= 1 example, got {max_examples}")
        rows = self._rows[self._position : self._position + max_examples]
        segment = CandidateSegment.singles(
            self._game, rows, np.zeros(len(rows), dtype=bool), self._chain_index
        )
        return Candidates((segment,), self.BOUNDS, None)

    def advance(self, used: int) -> None:
        """Move past used cards.

        Inputs: used (0 to what remains). Output: none.
        Side effects: the position.
        Exceptions: ValueError for used out of range.

        Example:
            >>> cursor.advance(fill.examples_kept)
        """
        if not 0 <= used <= len(self._rows) - self._position:
            raise ValueError(
                f"{used} cards used, {len(self._rows) - self._position} left"
            )
        self._position += used

    def position(self) -> CursorState:
        """Inputs: none. Output: CursorState(0, 0, position).
        Side effects: none. Exceptions: none.

        Example:
            >>> saved = cursor.position()
        """
        return CursorState(0, 0, self._position)

    def rewind(self, state: CursorState) -> None:
        """Inputs: state (window 0, pass 0, a position within the cards).
        Output: none. Side effects: the position.
        Exceptions: ValueError for another window, pass or position.

        Example:
            >>> cursor.rewind(saved)
        """
        if (state.window, state.pass_index) != (0, 0) or not (
            0 <= state.position <= len(self._rows)
        ):
            raise ValueError(f"{state} is not a fixed-card cursor's state")
        self._position = state.position
