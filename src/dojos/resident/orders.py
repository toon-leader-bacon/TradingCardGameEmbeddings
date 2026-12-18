"""What a resident dojo hands the trainer each step: an order of card
rows, mods and groupings, plus the dojo's own task data; and what the
dojo hands back for its slice of the embeddings (DojoLoss).

Sizes in an order are host decisions (a CPU generator, host arrays);
only which rows fill the positions may be drawn on the device. An order
fills exactly the budget it was asked for: unused positions hold absent
cards (absent_segment). A group never spans two segments.
"""

from dataclasses import dataclass
from typing import Generic, NamedTuple, TypeVar

import numpy as np
import torch

from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_inputs.card_assembler import ChunkMod
from src.utils.chunk_inputs.game_chunks import GameChunks

# A dojo's own per-order task data (CardOrder.task)
TaskT = TypeVar("TaskT")


@dataclass(frozen=True)
class Singletons:
    """Grouping: every row of the segment is a group of its own."""


@dataclass(frozen=True)
class Groups:
    """Grouping: consecutive runs of rows, sizes[i] rows in the i-th
    group, in row order (host ints, each >= 1; their sum is the
    segment's row count, checked by CardSegment)."""

    sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if a size is < 1."""
        small = [size for size in self.sizes if size < 1]
        if small:
            raise ValueError(f"every group needs at least one row, got sizes {small}")


CardGrouping = Singletons | Groups


@dataclass(frozen=True, eq=False)
class CardSegment:
    """One game's card rows under one mod chain and one grouping.

    game: whose card snapshot rows.
    rows: int64 [n] (values are the dojo's invariant: not range-checked,
        as that would read the device).
    chain: applied in order by CardAssembler.assemble; () for the
        canonical cards and for absent rows.
    grouping: Singletons, or Groups whose sizes sum to n.
    copies: float32 [n] (each >= 1, unchecked) on rows' device, or None
        for all 1.
    """

    game: GameId
    rows: torch.Tensor
    chain: tuple[ChunkMod, ...]
    grouping: CardGrouping
    copies: torch.Tensor | None = None

    def __post_init__(self) -> None:
        """Refuse parts that disagree, from metadata only: rows not int64
        1-D, Groups sizes not summing to n, copies not float32 [n] on
        rows' device.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming every disagreement.
        """
        rows, copies = self.rows, self.copies
        problems: list[str] = []
        if rows.dtype != torch.int64 or rows.dim() != 1:
            problems.append(f"rows are {rows.dtype} {tuple(rows.shape)}")
        count = int(rows.shape[0]) if rows.dim() == 1 else -1
        if isinstance(self.grouping, Groups) and sum(self.grouping.sizes) != count:
            problems.append(f"group sizes sum to {sum(self.grouping.sizes)}")
        if copies is not None and (
            copies.dtype != torch.float32
            or tuple(copies.shape) != (count,)
            or copies.device != rows.device
        ):
            problems.append(
                f"copies are {copies.dtype} {tuple(copies.shape)} on {copies.device}"
            )
        if problems:
            raise ValueError(
                f"a {self.game.value} segment needs int64 rows [n], groups summing "
                f"to n and float32 copies [n] beside the rows: {'; '.join(problems)}"
            )

    @property
    def size(self) -> int:
        """n, the segment's rows. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return int(self.rows.shape[0])


@dataclass(frozen=True, eq=False)
class CardOrder(Generic[TaskT]):
    """One dojo's request for one step (or one scoring batch).

    segments: in batch order, at least one; their rows fill the order's
        budget exactly.
    examples: how many real examples the order carries (host int >= 0),
        for example-weighted scoring means.
    task: the dojo's own per-step data (device tensors), opaque to the
        trainer; the dojo's loss reads it.
    """

    segments: tuple[CardSegment, ...]
    examples: int
    task: TaskT

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if there is no segment or examples < 0."""
        if not self.segments:
            raise ValueError("an order needs at least one segment")
        if self.examples < 0:
            raise ValueError(f"examples must be >= 0, got {self.examples}")

    @property
    def size(self) -> int:
        """The host sum of the segments' sizes. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return sum(segment.size for segment in self.segments)


class StepDraws(NamedTuple):
    """A step's randomness. host: sizes and structure; device: which rows
    fill the positions and the mods' draws (the trainer passes the same
    generator to the order composer)."""

    host: np.random.Generator
    device: torch.Generator


class ChainPair(NamedTuple):
    """A dojo's mods. task: part of the task, on every split.
    augmentation: the config's chunk_mods chain, on TRAIN only."""

    task: tuple[ChunkMod, ...]
    augmentation: tuple[ChunkMod, ...]

    def for_split(self, split: Split) -> tuple[ChunkMod, ...]:
        """The chain a split's target cards run: task, then augmentation
        on TRAIN; task alone otherwise.

        Inputs: split. Output: tuple of ChunkMod. Side effects: none.
        Exceptions: none.

        Example:
            >>> ChainPair((mask,), (dropout,)).for_split(Split.TRAIN)
            (mask, dropout)
        """
        if split is Split.TRAIN:
            return self.task + self.augmentation
        return self.task


class DojoLoss(NamedTuple):
    """value: scalar on the device, differentiable. baseline: scalar on
    the device, detached, >= 0 (an input-ignoring predictor's loss on the
    same examples; 0 when the order has nothing to compare, and the
    trainer floors it)."""

    value: torch.Tensor
    baseline: torch.Tensor


def absent_segment(chunks: GameChunks, count: int) -> CardSegment:
    """count absent cards of chunks' game: its Unknown sentinel row,
    chain (), each its own group. What fills an order's unused positions.

    Inputs: chunks (the game's X, for its unknown_row and device), count
        (>= 0).
    Output: CardSegment of count rows.
    Side effects: allocates rows on chunks' device.
    Exceptions: ValueError if count < 0.

    Example:
        >>> absent_segment(tables.chunks_of(GameId.MTG), 3).size
        3
    """
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    rows = torch.full(
        (count,), chunks.unknown_row, dtype=torch.int64, device=chunks.device
    )
    return CardSegment(chunks.game, rows, (), Singletons())


def padded_segments(
    chunks: GameChunks, segment: CardSegment, budget: int
) -> tuple[CardSegment, ...]:
    """segment, then absent rows of chunks' game up to budget: what a
    one-segment order fills its budget with.

    Inputs: chunks, segment (its size <= budget), budget.
    Output: tuple of one or two CardSegment.
    Side effects: allocates the padding on chunks' device.
    Exceptions: ValueError if segment exceeds budget.

    Example:
        >>> [s.size for s in padded_segments(chunks, segment_of_6, 8)]
        [6, 2]
    """
    return filled_segments(chunks, (segment,), budget)


def filled_segments(
    chunks: GameChunks, segments: tuple[CardSegment, ...], budget: int
) -> tuple[CardSegment, ...]:
    """segments, then absent rows of chunks' game up to budget: what an
    order of several segments fills its budget with.

    Inputs: chunks, segments (their sizes sum to <= budget), budget.
    Output: tuple of CardSegment (segments, plus one padding segment
        when they fall short; one segment of absent rows for none).
    Side effects: allocates the padding on chunks' device.
    Exceptions: ValueError if the segments exceed budget.

    Example:
        >>> [s.size for s in filled_segments(chunks, (of_3, of_2), 8)]
        [3, 2, 3]
    """
    used = sum(segment.size for segment in segments)
    padding = budget - used
    if padding < 0:
        raise ValueError(f"segments of {used} rows exceed the budget {budget}")
    if not padding:
        return segments
    return segments + (absent_segment(chunks, padding),)
