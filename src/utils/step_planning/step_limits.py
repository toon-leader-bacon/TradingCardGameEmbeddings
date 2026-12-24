"""StepLimits: the fixed limits of one planned step (plans/archive/packed_slots.md,
"Part 3: the budget").

P_max, the chunk slots every card of a step shares, is the batch-size
knob: a narrow card leaves its slots to a wide one, and there is no
per-card width limit. B_max, the card rows, is a capacity sized for the
card-side cost (head passes, loss rows, the context stage's [B, B]
attention); under NoContext it can be set high so P_max binds first.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class StepLimits:
    """max_cards: B_max, card rows per step. max_slots: P_max, chunk
    slots per step."""

    max_cards: int
    max_slots: int

    def __post_init__(self) -> None:
        """Refuse limits below 1.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the limits.

        Example:
            >>> StepLimits(1024, 16384).max_slots
            16384
        """
        if min(self.max_cards, self.max_slots) < 1:
            raise ValueError(f"step limits are at least 1, got {self}")
