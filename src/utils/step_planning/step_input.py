"""StepInput: one step's whole input to the step program, at fixed shape
(plans/archive/step_program.md, "Contract manifest"): the batch (what gets
embedded: decks and singles of cards, their slots, their bin positions)
and the lessons (what gets graded, one block per grader class), plus
the step's learning rates.

BatchArrays mirrors StepBuffers field for field (with the step
program's names: card_rows, deck_ids) until the feeder moves to
StepInput and StepBuffers is retired (build step 4).

Every array is allocated once at its maximum, from a StepShape, so a
captured graph reads the same addresses every step. The planner writes a
pinned host StepInput through StepBuilder (the only writer); the feeder
copies it into one of two device StepInputs (copy_to).

Lesson blocks are keyed by grader name (the readout or objective class's
name, e.g. "RegressionReadout"), not by the class itself:
src/dojos/resident imports this package, so this package cannot import
the classes back.
"""

from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Iterator, Mapping, NewType

import numpy as np
import torch

from src.utils.step_planning.slot_layout import SlotLayout
from src.utils.step_planning.step_limits import StepLimits

# Card positions in one attention bin: decks are packed whole into bins
BIN_WIDTH = 256

# A grader class's name, the key of its lesson budget and block (a type of
# its own, so a dojo name is never passed for one)
GraderName = NewType("GraderName", str)

EMPTY_UNIT_READ = -2
"""A lesson's read of a unit without cards (an empty deck): the grader
reads its learned placeholder there. -1 is an unused read."""


@dataclass(frozen=True)
class LessonBudget:
    """One grader class's lesson room in a step.

    count: lessons a step holds (N, >= 0).
    reads: indices each lesson reads (R, >= 1): a card index, or a deck
        read (StepShape.deck_read of the deck's index).
    answer_shape: one lesson's answer shape (() for a scalar).
    answer_dtype: the answers' dtype.
    scoped: whether the class's lessons carry a comparison scope id
        (contrastive classes).

    Example:
        >>> LessonBudget(512, 1, (), torch.float32, scoped=False)
    """

    count: int
    reads: int
    answer_shape: tuple[int, ...]
    answer_dtype: torch.dtype
    scoped: bool

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for count < 0, reads < 1 or an answer
            dimension below 1."""
        if self.count < 0 or self.reads < 1 or any(d < 1 for d in self.answer_shape):
            raise ValueError(
                f"a lesson budget needs count >= 0, reads >= 1 and answer "
                f"dimensions >= 1, got {self.count}, {self.reads}, {self.answer_shape}"
            )


@dataclass(frozen=True)
class LessonQuota:
    """A member's share of a lesson block shared by several members (a
    merged head bank's block, `step: pad_head_banks`): at most count of
    the block's lessons a step come from the member.

    block: the shared block's grader name. count: the member's lessons a
        step (>= 0).

    Example:
        >>> LessonQuota(GraderName("ClassReadout[pad 17]"), 64)
    """

    block: GraderName
    count: int

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for count < 0."""
        if self.count < 0:
            raise ValueError(f"a lesson quota is >= 0, got {self.count}")


@dataclass(frozen=True)
class StepShape:
    """Every maximum a step's arrays are allocated at, fixed for the run
    (a change means a new capture).

    max_slots: P. max_cards: C. max_decks: K, decks and singles alike
        (K = C never refuses an add).
    bins: attention bins of BIN_WIDTH positions (bins x BIN_WIDTH >= C;
        deck_bins.bins_for_cards(C) never refuses an add).
    max_segments: S, (game, chain) runs of cards.
    vector_mods: V, the run's vector mod table entries.
    lessons: each grader class's budget, by grader name (read-only: the
        constructor wraps it).
    quotas: members' shares of shared blocks, by member name (a merged
        bank's member head shape; read-only). A block's quotas add up to
        at most its count; a member without a quota is capped by its
        block alone (the scoring shape holds none).

    Example:
        >>> shape = StepShape(24576, 1024, 1024, 8, 4, 1, {})
        >>> shape.limits
        StepLimits(max_cards=1024, max_slots=24576)
    """

    max_slots: int
    max_cards: int
    max_decks: int
    bins: int
    max_segments: int
    vector_mods: int
    lessons: Mapping[GraderName, LessonBudget]
    quotas: Mapping[GraderName, LessonQuota] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: wraps lessons and
            quotas read-only.
        Exceptions: ValueError for a maximum below 1 (vector_mods below
            0), bins too few for max_cards, a quota of a block the shape
            lacks, or a block's quotas past its count."""
        sizes = (
            self.max_slots,
            self.max_cards,
            self.max_decks,
            self.bins,
            self.max_segments,
        )
        if min(sizes) < 1 or self.vector_mods < 0:
            raise ValueError(f"step maxima are at least 1 (vector_mods 0), got {self}")
        if self.bins * BIN_WIDTH < self.max_cards:
            raise ValueError(
                f"{self.bins} bins of {BIN_WIDTH} cannot place {self.max_cards} cards"
            )
        object.__setattr__(self, "lessons", MappingProxyType(dict(self.lessons)))
        _require_quotas_fit(self.quotas, self.lessons)
        object.__setattr__(self, "quotas", MappingProxyType(dict(self.quotas)))

    @property
    def limits(self) -> StepLimits:
        """The planner's limits: StepLimits(max_cards, max_slots).
        Inputs: none. Output: StepLimits. Side effects: none.
        Exceptions: none."""
        return StepLimits(self.max_cards, self.max_slots)

    def deck_reads(self, decks: np.ndarray) -> np.ndarray:
        """deck_read of each of decks (int [n]), int64 [n]. Inputs: decks.
        Output: np.ndarray. Side effects: none. Exceptions: none.

        Example:
            >>> shape.deck_reads(np.array([0, 2]))
            array([1024, 1026])
        """
        return self.deck_read(0) + np.asarray(
            decks, dtype=np.int64
        )  # one formula: deck_read

    def deck_read(self, deck: int) -> int:
        """The read index of deck: max_cards + deck (card reads are card
        indices, below max_cards).

        Inputs: deck (a deck index in [0, max_decks)). Output: int.
        Side effects: none. Exceptions: none (unchecked).

        Example:
            >>> shape.deck_read(3)
            1027
        """
        return self.max_cards + deck


def _require_quotas_fit(
    quotas: Mapping[GraderName, LessonQuota],
    lessons: Mapping[GraderName, LessonBudget],
) -> None:
    """Refuse a quota of a block lessons lacks, or a block whose quotas
    add up past its count.

    Private helper - single consumer is StepShape.__post_init__.
    Inputs: quotas, lessons. Output: none. Side effects: none.
    Exceptions: ValueError naming the quota or block.
    """
    totals: dict[GraderName, int] = {}
    for member, quota in quotas.items():
        if quota.block not in lessons:
            raise ValueError(f"quota {member!r} names no lesson block {quota.block!r}")
        totals[quota.block] = totals.get(quota.block, 0) + quota.count
    for block, total in totals.items():
        if total > lessons[block].count:
            raise ValueError(
                f"block {block!r}: quotas of {total} lessons, "
                f"the block holds {lessons[block].count}"
            )


@dataclass(frozen=True, eq=False)
class BatchArrays:
    """The batch part of a step: per slot, per card, per deck, per
    segment. Card order is deck-major (a deck's cards are consecutive),
    and padding cards follow the real ones.

    chunk_ids: int32 [P], run-wide chunk ids, the pad id where empty.
    weights: float32 [P], 0 where empty.
    vector_selections: bool [V, P], each vector mod entry's slots.
    card_offsets: int32 [C + 1], card i's slots.
    card_rows: int64 [C], card snapshot rows, -1 padding.
    card_ids: int64 [C], run-wide card indices (snapshot row plus the
        game's start: the same-card test across games), -1 for absent
        cards (Unknown, drafter padding, padding), which are no one card.
    copies: float32 [C], 1 on padding.
    deck_ids: int32 [C], each card's deck in [0, K) (K = max_decks,
        fixed); padding card i (counted from the first) is deck K + i, a
        deck of its own, so no attention row is empty. A per-deck device
        array indexed by deck_ids is therefore [K + C].
    bin_positions: int32 [C], each card's place in the [bins x BIN_WIDTH]
        attention layout (every card has a distinct one).
    absent: bool [C], Unknown, drafter padding and padding cards.
    deck_games: int16 [K + C], each deck's game (game_index_of) by deck
        id, -1 for unused and padding decks (so deck_games[deck_ids] is in
        range for every card).
    segment_bounds: int64 [S + 1]. segment_games: int16 [S].
    segment_chains: int32 [S]. segment_count: int32 [1].
    """

    chunk_ids: torch.Tensor
    weights: torch.Tensor
    vector_selections: torch.Tensor
    card_offsets: torch.Tensor
    card_rows: torch.Tensor
    card_ids: torch.Tensor
    copies: torch.Tensor
    deck_ids: torch.Tensor
    bin_positions: torch.Tensor
    absent: torch.Tensor
    deck_games: torch.Tensor
    segment_bounds: torch.Tensor
    segment_games: torch.Tensor
    segment_chains: torch.Tensor
    segment_count: torch.Tensor

    @classmethod
    def allocate(
        cls, shape: StepShape, device: torch.device, pinned: bool
    ) -> "BatchArrays":
        """Every array at shape's maximum, uninitialized.

        Inputs: shape, device, pinned (page-locked; host only).
        Output: BatchArrays. Side effects: allocates memory.
        Exceptions: ValueError for pinned on a non-CPU device.

        Example:
            >>> batch = BatchArrays.allocate(shape, torch.device("cpu"), pinned=False)
        """
        slots, cards, decks = shape.max_slots, shape.max_cards, shape.max_decks
        segments = shape.max_segments

        def empty(size: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return _empty(size, dtype, device, pinned)

        return cls(
            chunk_ids=empty((slots,), torch.int32),
            weights=empty((slots,), torch.float32),
            vector_selections=empty((shape.vector_mods, slots), torch.bool),
            card_offsets=empty((cards + 1,), torch.int32),
            card_rows=empty((cards,), torch.int64),
            card_ids=empty((cards,), torch.int64),
            copies=empty((cards,), torch.float32),
            deck_ids=empty((cards,), torch.int32),
            bin_positions=empty((cards,), torch.int32),
            absent=empty((cards,), torch.bool),
            deck_games=empty((decks + cards,), torch.int16),
            segment_bounds=empty((segments + 1,), torch.int64),
            segment_games=empty((segments,), torch.int16),
            segment_chains=empty((segments,), torch.int32),
            segment_count=empty((1,), torch.int32),
        )

    def slot_layout(self, shape: StepShape) -> SlotLayout:
        """Writable numpy views of the arrays the shared layout writes
        (card_rows as its rows, deck_ids as its group ids). Host only.

        Inputs: shape (these arrays'). Output: SlotLayout.
        Side effects: none. Exceptions: none.

        Example:
            >>> lay_out(batch.slot_layout(shape), segments, planned, pad_id)
        """
        return SlotLayout(
            limits=shape.limits,
            max_segments=shape.max_segments,
            vector_mods=shape.vector_mods,
            chunk_ids=self.chunk_ids.numpy(),
            weights=self.weights.numpy(),
            card_offsets=self.card_offsets.numpy(),
            vector_selections=self.vector_selections.numpy(),
            rows=self.card_rows.numpy(),
            copies=self.copies.numpy(),
            group_ids=self.deck_ids.numpy(),
            absent=self.absent.numpy(),
            segment_bounds=self.segment_bounds.numpy(),
            segment_games=self.segment_games.numpy(),
            segment_chains=self.segment_chains.numpy(),
            segment_count=self.segment_count.numpy(),
        )

    def tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Every array with its field name, in field order (what copy_to
        walks). Inputs: none. Output: iterator. Side effects: none.
        Exceptions: none.

        Example:
            >>> dict(batch.tensors())["deck_ids"].dtype
            torch.int32
        """
        for each in fields(self):
            yield each.name, getattr(self, each.name)


@dataclass(frozen=True, eq=False)
class LessonBlock:
    """One grader class's lessons, padded to its budget.

    head_indices: int32 [N], the lesson's dojo's head in the class's bank,
        -1 padding.
    reads: int32 [N, R], what each lesson reads (card indices, or
        StepShape.deck_read of a deck), -1 unused.
    weights: float32 [N], 0 padding.
    answers: [N, *answer_shape] in the budget's dtype, 0 padding.
    scope_ids: int32 [N] for a scoped class (-1 padding), else None.
    """

    head_indices: torch.Tensor
    reads: torch.Tensor
    weights: torch.Tensor
    answers: torch.Tensor
    scope_ids: torch.Tensor | None

    @classmethod
    def allocate(
        cls, budget: LessonBudget, device: torch.device, pinned: bool
    ) -> "LessonBlock":
        """Every array at budget's count. Inputs: budget, device, pinned.
        Output: LessonBlock. Side effects: allocates memory.
        Exceptions: ValueError for pinned on a non-CPU device.

        Example:
            >>> block = LessonBlock.allocate(shape.lessons[name], torch.device("cpu"), False)
        """
        count = budget.count
        scope_ids = (
            _empty((count,), torch.int32, device, pinned) if budget.scoped else None
        )
        return cls(
            head_indices=_empty((count,), torch.int32, device, pinned),
            reads=_empty((count, budget.reads), torch.int32, device, pinned),
            weights=_empty((count,), torch.float32, device, pinned),
            answers=_empty(
                (count, *budget.answer_shape), budget.answer_dtype, device, pinned
            ),
            scope_ids=scope_ids,
        )

    def tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Every array with its field name (scope_ids only when scoped).
        Inputs: none. Output: iterator. Side effects: none.
        Exceptions: none.

        Example:
            >>> [name for name, _ in block.tensors()]
            ['head_indices', 'reads', 'weights', 'answers']
        """
        for each in fields(self):
            tensor = getattr(self, each.name)
            if tensor is not None:
                yield each.name, tensor


@dataclass(frozen=True, eq=False)
class StepInput:
    """One step's input: shape, batch, lessons (by grader name, every
    budget of shape's) and learning_rates (float32 [2]: encoder, heads)."""

    shape: StepShape
    batch: BatchArrays
    lessons: Mapping[GraderName, LessonBlock]
    learning_rates: torch.Tensor

    @classmethod
    def allocate(
        cls, shape: StepShape, device: torch.device, pinned: bool
    ) -> "StepInput":
        """A StepInput at shape's maximum: the planner's (pinned host) or a
        device set.

        Inputs: shape, device, pinned (host only).
        Output: StepInput. Side effects: allocates memory.
        Exceptions: ValueError for pinned on a non-CPU device.

        Example:
            >>> slot = StepInput.allocate(shape, torch.device("cpu"), pinned=True)
            >>> device_set = StepInput.allocate(shape, torch.device("cuda"), pinned=False)
        """
        result = cls(
            shape=shape,
            batch=BatchArrays.allocate(shape, device, pinned),
            lessons=MappingProxyType(
                {
                    name: LessonBlock.allocate(budget, device, pinned)
                    for name, budget in shape.lessons.items()
                }
            ),
            learning_rates=_empty((2,), torch.float32, device, pinned),
        )
        return result

    def copy_to(
        self, device_set: "StepInput", stream: torch.cuda.Stream
    ) -> torch.cuda.Event:
        """Copy every array into device_set's on stream (non-blocking: this
        StepInput is pinned), then record an event on stream.

        Inputs: device_set (a StepInput of the same shape, on the GPU),
            stream.
        Output: torch.cuda.Event, recorded after the last copy (the slot
            may be written again once it completes).
        Side effects: queues copies on stream.
        Exceptions: ValueError for a device_set of another shape.

        Example:
            >>> copied = slot.copy_to(device_sets[step % 2], copy_stream)
        """
        # Validate: the same shape, so every array pairs up
        if device_set.shape != self.shape:
            raise ValueError("a StepInput copies only into one of its own shape")

        # Every array, pair by pair, on the copy stream
        with torch.cuda.stream(stream):
            for source, target in zip(
                self._tensors(), device_set._tensors(), strict=True
            ):
                target.copy_(source, non_blocking=True)
            result = torch.cuda.Event()
            result.record(stream)
        return result

    def _tensors(self) -> Iterator[torch.Tensor]:
        """Every array: the batch's, each lesson block's in shape's order,
        the learning rates.

        Private helper - single consumer is copy_to.
        Inputs: none. Output: iterator. Side effects: none.
        Exceptions: none.
        """
        for _, tensor in self.batch.tensors():
            yield tensor
        for name in self.shape.lessons:
            for _, tensor in self.lessons[name].tensors():
                yield tensor
        yield self.learning_rates


def _empty(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, pinned: bool
) -> torch.Tensor:
    """An uninitialized tensor, page-locked when pinned.

    Private helper - consumers are the allocate methods.
    Inputs: shape, dtype, device, pinned. Output: Tensor.
    Side effects: allocates memory.
    Exceptions: ValueError for pinned on a non-CPU device.
    """
    if pinned and device.type != "cpu":
        raise ValueError(f"only host memory is pinned, not {device}")
    return torch.empty(shape, dtype=dtype, device=device, pin_memory=pinned)
