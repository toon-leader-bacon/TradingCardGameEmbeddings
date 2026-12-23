"""StepLimits: the fixed limits of one planned step.

The GPU sees packed [P_max] slot buffers (StepBuffers), but until the
slot budget (packed_slots.md, build step 2) a card is still capped at
W_max and P_max must be B_max x W_max ("padded" limits: room for every
card at full width); the budget makes P_max bind and drops W_max.
"""

from dataclasses import dataclass

from src.utils.step_planning.forest_shapes import ForestShapes


@dataclass(frozen=True)
class StepLimits:
    """max_cards: B_max, card rows per step. max_width: W_max, slots per
    card. max_slots: P_max, slots per step (B_max x W_max here)."""

    max_cards: int
    max_width: int
    max_slots: int

    def __post_init__(self) -> None:
        """Refuse limits below 1, or P_max other than B_max x W_max.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the problem.
        """
        if min(self.max_cards, self.max_width, self.max_slots) < 1:
            raise ValueError(f"step limits are at least 1, got {self}")
        if self.max_slots != self.max_cards * self.max_width:
            raise ValueError(
                f"the padded layout needs P_max = B_max x W_max "
                f"({self.max_cards} x {self.max_width}), got {self.max_slots}"
            )

    @classmethod
    def padded(cls, max_cards: int, max_width: int) -> "StepLimits":
        """The padded layout's limits: P_max = B_max x W_max.

        Inputs: max_cards, max_width. Output: StepLimits.
        Side effects: none. Exceptions: ValueError as __post_init__.

        Example:
            >>> StepLimits.padded(1024, 32).max_slots
            32768
        """
        return cls(max_cards, max_width, max_cards * max_width)

    @classmethod
    def of_shapes(
        cls, max_cards: int, shapes: ForestShapes, extra_slots: int
    ) -> "StepLimits":
        """The padded limits of a run over shapes: W_max is the widest
        card at any of the run's base depths (shapes.card_pointers) plus
        extra_slots. Under the padded layout one deep dojo widens W_max
        for every step; packed_slots.md removes W_max.

        Inputs: max_cards (B_max, the run's step budget), shapes (at the
            run's base depths; forest_shapes_of always holds at least one),
            extra_slots (>= 0, run.extra_slots).
        Output: StepLimits. Side effects: none.
        Exceptions: ValueError for extra_slots < 0, or as __post_init__.

        Example:
            >>> StepLimits.of_shapes(1024, shapes, 4).max_width
            15
        """
        if extra_slots < 0:
            raise ValueError(f"extra_slots must be >= 0, got {extra_slots}")
        widest = max(shapes.widest_card(depth) for depth in shapes.card_pointers)
        return cls.padded(max_cards, widest + extra_slots)

    def examples_to_peek(self, min_rows_per_example: int) -> int:
        """How many examples a step peeks: B_max // min_rows_per_example,
        at least 1 (the row cut drops what does not fit).

        Inputs: min_rows_per_example (a drafter's, >= 1). Output: int.
        Side effects: none. Exceptions: ValueError below 1.

        Example:
            >>> StepLimits.padded(1024, 32).examples_to_peek(40)
            25
        """
        if min_rows_per_example < 1:
            raise ValueError(f"an example holds >= 1 row, got {min_rows_per_example}")
        return max(1, self.max_cards // min_rows_per_example)
