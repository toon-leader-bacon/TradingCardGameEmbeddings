"""StepLimits: the fixed limits of one planned step.

Under the padded layout (this version) the GPU sees [B_max, W_max]
buffers, so P_max must be B_max x W_max; packed_slots.md makes it bind.
"""

from dataclasses import dataclass

from src.utils.chunk_inputs.chunk_tables import ChunkTables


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
    def of_tables(
        cls, max_cards: int, tables: ChunkTables, extra_slots: int
    ) -> "StepLimits":
        """The padded limits of a run over tables: W_max is the widest
        base card of any game (C_max) plus extra_slots.

        Inputs: max_cards (B_max, the run's step budget), tables (X),
            extra_slots (>= 0, run.extra_slots).
        Output: StepLimits. Side effects: none.
        Exceptions: ValueError for extra_slots < 0, or as __post_init__.

        Example:
            >>> StepLimits.of_tables(1024, tables, 4).max_width
            15
        """
        if extra_slots < 0:
            raise ValueError(f"extra_slots must be >= 0, got {extra_slots}")
        widest = max(
            (int(chunks.card_chunks.shape[1]) for chunks in tables.games.values()),
            default=0,
        )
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
