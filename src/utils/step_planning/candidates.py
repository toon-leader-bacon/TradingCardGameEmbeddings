"""ExampleBounds, CandidateSegment and Candidates: a dojo's candidate
examples for one step, host only, as the step planner prices and cuts
them.

Examples are the unit of the cut: example i owns rows[o[i]:o[i + 1]] in
every segment (possibly none), and the kept cards are a prefix of each
segment. Groups are consecutive cards and never span two examples.
"""

from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

from src.schema.game_id import GameId

DrawT = TypeVar("DrawT")


@dataclass(frozen=True)
class ExampleBounds:
    """A drafter's examples per step. min_examples: >= 1 (held when the
    peek returned that many). max_examples: None (as many as fit) or >=
    min_examples."""

    min_examples: int
    max_examples: int | None

    def __post_init__(self) -> None:
        """Refuse min_examples < 1 or max_examples < min_examples.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the problem.
        """
        if self.min_examples < 1:
            raise ValueError(f"a step holds >= 1 example, got {self.min_examples}")
        if self.max_examples is not None and self.max_examples < self.min_examples:
            raise ValueError(
                f"max_examples {self.max_examples} is below min_examples "
                f"{self.min_examples}"
            )


@dataclass(frozen=True, eq=False)
class CandidateSegment:
    """One game's candidate cards under one chain, example-major.

    game: the cards' game. rows: int64 [n], card snapshot rows.
    absent: bool [n], Unknown or padding cards (no pointers, weight 0).
    example_offsets: int64 [m + 1]; example i is rows[o[i]:o[i + 1]].
    group_sizes: int64 [g], consecutive groups summing to n.
    copies: float32 [n], each >= 1, or None (all 1).
    chain_index: the segment's entry in the run's chain table.
    """

    game: GameId
    rows: np.ndarray
    absent: np.ndarray
    example_offsets: np.ndarray
    group_sizes: np.ndarray
    copies: np.ndarray | None
    chain_index: int

    def __post_init__(self) -> None:
        """Refuse a segment that disagrees: dtypes, lengths, example
        offsets not from 0 to n non-decreasing, groups not summing to n
        or spanning two examples, copies below 1.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming every disagreement.
        """
        n = len(self.rows)
        offsets, groups = self.example_offsets, self.group_sizes
        problems: list[str] = []
        if self.rows.dtype != np.int64 or self.rows.ndim != 1:
            problems.append(f"rows are {self.rows.dtype} {self.rows.shape}")
        if self.absent.dtype != np.bool_ or self.absent.shape != (n,):
            problems.append(f"absent is {self.absent.dtype} {self.absent.shape}")
        if (
            offsets.dtype != np.int64
            or len(offsets) < 1
            or offsets[0] != 0
            or offsets[-1] != n
            or (np.diff(offsets) < 0).any()
        ):
            problems.append(f"example offsets do not run from 0 to {n}")
        if groups.dtype != np.int64 or (groups < 1).any() or groups.sum() != n:
            problems.append(f"group sizes do not cover the {n} cards")
        elif not np.isin(offsets, np.concatenate([[0], np.cumsum(groups)])).all():
            problems.append("a group spans two examples")
        if self.copies is not None and (
            self.copies.dtype != np.float32
            or self.copies.shape != (n,)
            or (self.copies < 1).any()
        ):
            problems.append("copies are not one float32 >= 1 per card")
        if problems:
            raise ValueError(
                f"a {self.game.value} candidate segment disagrees: {'; '.join(problems)}"
            )

    @property
    def example_count(self) -> int:
        """m. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return len(self.example_offsets) - 1

    @classmethod
    def singles(
        cls, game: GameId, rows: np.ndarray, absent: np.ndarray, chain_index: int
    ) -> "CandidateSegment":
        """Each card its own example and its own group, one copy each.

        Inputs: game, rows (int [n]), absent (bool [n]), chain_index.
        Output: CandidateSegment. Side effects: none.
        Exceptions: ValueError as __post_init__.

        Example:
            >>> CandidateSegment.singles(GameId.MTG, rows, rows == unknown, 0)
        """
        return cls(
            game=game,
            rows=rows.astype(np.int64),
            absent=absent.astype(bool),
            example_offsets=np.arange(len(rows) + 1, dtype=np.int64),
            group_sizes=np.ones(len(rows), dtype=np.int64),
            copies=None,
            chain_index=chain_index,
        )

    def prefix(self, examples: int) -> "CandidateSegment":
        """The segment's first examples examples: their cards, groups and
        copies (groups never span examples, so whole groups are kept).

        Inputs: examples (0 to m). Output: CandidateSegment.
        Side effects: none. Exceptions: ValueError past m.

        Example:
            >>> kept = segment.prefix(fill.examples_kept)
        """
        if not 0 <= examples <= self.example_count:
            raise ValueError(f"{examples} examples of {self.example_count}")
        cards = int(self.example_offsets[examples])
        group_count = int(
            np.searchsorted(np.cumsum(self.group_sizes), cards, side="right")
        )
        return CandidateSegment(
            game=self.game,
            rows=self.rows[:cards],
            absent=self.absent[:cards],
            example_offsets=self.example_offsets[: examples + 1],
            group_sizes=self.group_sizes[:group_count],
            copies=None if self.copies is None else self.copies[:cards],
            chain_index=self.chain_index,
        )


@dataclass(frozen=True, eq=False)
class Candidates(Generic[DrawT]):
    """A dojo's candidate examples for one step.

    segments: at least one, every one of the same example count.
    bounds: the drafter's ExampleBounds.
    draw: the drafter's own record of what it drew (opaque here).
    """

    segments: tuple[CandidateSegment, ...]
    bounds: ExampleBounds
    draw: DrawT

    def __post_init__(self) -> None:
        """Refuse no segments, or segments of different example counts.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the counts.
        """
        counts = sorted({segment.example_count for segment in self.segments})
        if len(counts) != 1:
            raise ValueError(f"the candidate segments hold {counts} examples")

    @property
    def example_count(self) -> int:
        """m, every segment's. Inputs: none. Output: int. Side effects:
        none. Exceptions: none."""
        return self.segments[0].example_count

    def cards_per_example(self) -> np.ndarray:
        """Each example's card count, summed over the segments.

        Inputs: none. Output: int64 [m]. Side effects: none.
        Exceptions: none.

        Example:
            >>> np.cumsum(candidates.cards_per_example())   # cards per prefix
        """
        return np.sum([np.diff(s.example_offsets) for s in self.segments], axis=0)
