"""HostCardChunks: one segment's cards' current chunk ids, host only, in
run-wide ids. What the step planner lays out and every stage-1 and
stage-2 host form reads and returns (mods never mutate it).
"""

from dataclasses import dataclass

import numpy as np

from src.schema.game_id import GameId
from src.utils.step_planning.csr_ids import CsrIds


@dataclass(frozen=True, eq=False)
class HostCardChunks:
    """game: the segment's game. pointers: one row per card, run-wide ids.
    absent: bool [cards], cards with no pointers (Unknown, padding)."""

    game: GameId
    pointers: CsrIds
    absent: np.ndarray

    def __post_init__(self) -> None:
        """Refuse absent not one bool per card, or an absent card with
        pointers.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the problem.
        """
        if self.absent.dtype != np.bool_ or self.absent.shape != (
            self.pointers.row_count,
        ):
            raise ValueError(
                f"absent is {self.absent.dtype} {self.absent.shape} "
                f"for {self.pointers.row_count} cards"
            )
        if (self.pointers.lengths[self.absent] > 0).any():
            raise ValueError(f"an absent {self.game.value} card has pointers")

    @property
    def card_count(self) -> int:
        """Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return self.pointers.row_count

    def with_added(self, added: CsrIds) -> "HostCardChunks":
        """These cards with each card's added ids after its own (a new
        value).

        Inputs: added (one row per card). Output: HostCardChunks.
        Side effects: none. Exceptions: ValueError for another row count,
            or ids added to an absent card.

        Example:
            >>> cards.with_added(decisions.added)
        """
        return HostCardChunks(self.game, self.pointers.joined(added), self.absent)
