"""StepBuilder: the only writer of a StepInput (plans/archive/step_program.md,
component 3). Composers and feeds add examples (whole peeks, through
today's StepPlanner) and lessons; finish lays the step out into the
pinned StepInput and returns its StepManifest.

Adds are vectorized: a batch of examples (a cursor's peek, as
Candidates) or a block of lessons per call, never one card per call, so
planning stays numpy work per segment (the planner's stages and its
slot-budget admission run unchanged, against the room left). Nothing is
written to the StepInput before finish: an add that does not fit raises
BudgetFull and leaves the step as it was.

The step holds one split's examples. Every lesson's reads pass that
split's VisibleCards (HoldoutRefused otherwise): a card read directly,
and every card of a deck read. cards() is the step's cards so far, in
insertion order (what serve_from_step reads); add_served_lessons adds
lessons for examples served from those cards, which the manifest
records apart from the draws (they move no cursor).
"""

from dataclasses import dataclass, field, replace
from typing import Mapping

import logging

import numpy as np
import torch

from src.schema.game_id import game_index_of
from src.schema.splits import Split
from src.utils.step_planning.candidates import Candidates, DrawT
from src.utils.step_planning.card_codes import ABSENT_CODE, card_codes
from src.utils.step_planning.deck_bins import DeckBins
from src.utils.step_planning.slot_budget import ExamplesDoNotFit
from src.utils.step_planning.slot_layout import lay_out
from src.utils.step_planning.step_input import (
    GraderName,
    LessonBlock,
    LessonBudget,
    EMPTY_UNIT_READ,
    StepInput,
    StepShape,
)
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import PlannedExamples, StepFill, StepPlanner
from src.utils.step_planning.visible_cards import HoldoutRefused, VisibleCards

# A card id that is no card (Unknown rows, padding), as batch.card_ids holds it
ABSENT_CARD = -1

_LOGGER = logging.getLogger(__name__)


class BudgetFull(Exception):
    """An add that would pass one of the step's budgets (cards, slots,
    decks, segments, bins or a class's lessons); the step is unchanged."""


@dataclass(frozen=True)
class AddedExamples:
    """One add_examples call's result.

    dojo: whose examples. fill: the planner's StepFill for them
        (examples_kept is what the cursor moves by; slots_left is against
        the room the add was given).
    cards: their card indices in the step. decks: their deck indices.
    """

    dojo: str
    fill: StepFill
    cards: range
    decks: range


@dataclass(frozen=True, eq=False)
class LessonRows:
    """A block of lessons for one grader class, host side.

    head_indices: int32 [n]. reads: int32 [n, R] (card indices, or
        StepShape.deck_read of a deck; -1 unused). weights: float32 [n].
    answers: [n, *answer_shape] in the class's answer dtype.
    scope_ids: int32 [n] for a scoped class, else None.

    Example:
        >>> rows = LessonRows(heads, reads, weights, answers, None)
    """

    head_indices: np.ndarray
    reads: np.ndarray
    weights: np.ndarray
    answers: np.ndarray
    scope_ids: np.ndarray | None

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if the arrays' lengths or dtypes disagree."""
        n = len(self.head_indices)
        problems: list[str] = []
        if self.head_indices.dtype != np.int32 or self.head_indices.ndim != 1:
            problems.append(
                f"head_indices are {self.head_indices.dtype} {self.head_indices.shape}"
            )
        if self.reads.dtype != np.int32 or self.reads.ndim != 2 or len(self.reads) != n:
            problems.append(f"reads are {self.reads.dtype} {self.reads.shape}")
        if self.weights.dtype != np.float32 or self.weights.shape != (n,):
            problems.append(f"weights are {self.weights.dtype} {self.weights.shape}")
        if self.answers.ndim < 1 or len(self.answers) != n:
            problems.append(f"answers are {self.answers.shape}")
        scopes = self.scope_ids
        if scopes is not None and (scopes.dtype != np.int32 or scopes.shape != (n,)):
            problems.append(f"scope_ids are {scopes.dtype} {scopes.shape}")
        if problems:
            raise ValueError(f"{n} lessons disagree: {'; '.join(problems)}")

    @property
    def count(self) -> int:
        """n. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return len(self.head_indices)


@dataclass(frozen=True)
class StepRoom:
    """What is left of every budget: cards, slots, decks, segments,
    lessons per grader name, and lessons per quota (the shape's quotas,
    by member name). Bins have no single number left (a deck fits or not
    by its size), so they are checked at each add instead."""

    cards: int
    slots: int
    decks: int
    segments: int
    lessons: Mapping[GraderName, int]
    quotas: Mapping[GraderName, int] = field(default_factory=dict)

    def lessons_for(self, grader: GraderName, quota: GraderName | None) -> int:
        """Lessons one more add may hold: grader's block's left, and
        quota's left when the shape holds that quota.

        Inputs: grader (a block name of lessons), quota (a member name,
            or None). Output: int.
        Side effects: none. Exceptions: KeyError for a grader without a
            block.

        Example:
            >>> builder.room().lessons_for(block, GraderName("ClassReadout[3]"))
            40
        """
        left = self.lessons[grader]
        if quota is None or quota not in self.quotas:
            return left
        return min(left, self.quotas[quota])


@dataclass(frozen=True)
class StepFillCounts:
    """What a finished step used: slots (laid out), cards, decks, bins
    holding any card, lessons per grader name."""

    slots: int
    cards: int
    decks: int
    bins: int
    lessons: Mapping[GraderName, int]


@dataclass(frozen=True, eq=False)
class StepCards:
    """The step's cards so far, in insertion order (card index i is row i).

    card_ids: int64 [n], run-wide card indices, -1 absent (Unknown rows,
        padding cards). codes: int64 [n], (game index << 32) | snapshot
        row, -1 absent (a feed's card -> examples index is keyed by them,
        never by run-wide ids). decks: int32 [n], each card's deck.
        hidden: bool [n], present and hidden from the step's split (no
        lesson may read it).

    Example:
        >>> builder.cards().codes[:2]
        array([4294967301, -1])
    """

    card_ids: np.ndarray
    codes: np.ndarray
    decks: np.ndarray
    hidden: np.ndarray

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError when the arrays' lengths or dtypes disagree."""
        n = len(self.card_ids)
        expected = (
            (self.card_ids, np.int64),
            (self.codes, np.int64),
            (self.decks, np.int32),
            (self.hidden, np.bool_),
        )
        if any(a.shape != (n,) or a.dtype != dtype for a, dtype in expected):
            raise ValueError(f"step cards disagree on {n} cards")

    @property
    def count(self) -> int:
        """n. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return len(self.card_ids)


@dataclass(frozen=True)
class StepManifest:
    """A finished step's host bookkeeping, never copied to the device.

    split: the step's. adds: every add_examples result, in order.
    fill: what the step used. served: per dojo, the example ids served
    from the step's cards (add_served_lessons, in order; they move no
    cursor and count toward no exhaustion).
    """

    split: Split
    adds: tuple[AddedExamples, ...]
    fill: StepFillCounts
    served: Mapping[str, np.ndarray]

    def drawn(self) -> dict[str, int]:
        """Examples kept per dojo (what each cursor moves by), summed over
        the dojo's adds.

        Inputs: none. Output: dojo name -> examples. Side effects: none.
        Exceptions: none.

        Example:
            >>> manifest.drawn()
            {'rarity.mtg': 64}
        """
        result: dict[str, int] = {}
        for added in self.adds:
            result[added.dojo] = result.get(added.dojo, 0) + added.fill.examples_kept
        return result

    def lesson_dojos(self) -> frozenset[str]:
        """The dojos whose lessons the step holds: every add's and every
        served dojo's (StepProgram grades only their banks).

        Inputs: none. Output: frozenset of dojo names. Side effects: none.
        Exceptions: none.

        Example:
            >>> manifest.lesson_dojos()
            frozenset({'rarity.mtg'})
        """
        return frozenset(added.dojo for added in self.adds) | frozenset(self.served)


@dataclass
class _Pending:
    """The step's adds so far, written only at finish.

    Private helper type - single consumer is StepBuilder.
    """

    plans: list[PlannedExamples] = field(default_factory=list)
    adds: list[AddedExamples] = field(default_factory=list)
    lessons: dict[GraderName, list[LessonRows]] = field(default_factory=dict)
    quota_lessons: dict[GraderName, int] = field(default_factory=dict)
    served: dict[str, list[np.ndarray]] = field(default_factory=dict)

    @property
    def cards(self) -> int:
        """Cards added. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return sum(plan.fill.cards for plan in self.plans)

    @property
    def slots(self) -> int:
        """Slots laid out. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return sum(
            len(p.cards.pointers.ids) for plan in self.plans for p in plan.planned
        )

    @property
    def segments(self) -> int:
        """Segments added. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return sum(len(plan.segments) for plan in self.plans)

    def lesson_count(self, grader: GraderName) -> int:
        """Lessons added for grader. Inputs: grader. Output: int.
        Side effects: none. Exceptions: none."""
        return sum(rows.count for rows in self.lessons.get(grader, []))


class StepBuilder:
    """Builds one step into target: add_examples and add_lessons any
    number of times, then finish once."""

    def __init__(
        self, planner: StepPlanner, target: StepInput, visible: VisibleCards
    ) -> None:
        """Inputs: planner (the run's: its limits are target's shape's, and
            its forest gives the pad id and run-wide card indices), target
            (a host StepInput: the pinned slot this step fills), visible
            (the step's split's cards, over the planner's forest).
        Output: none. Side effects: none (target is written at finish).
        Exceptions: ValueError if planner's limits are not target's
            shape's, its chains name more vector mod entries than the shape
            holds, target is not on the host, or visible's mask is not one
            per run card.

        Example:
            >>> builder = StepBuilder(planner, slot, visible_train)
        """
        shape = target.shape
        if planner.limits != shape.limits:
            raise ValueError(
                f"the planner is for {planner.limits}, the step {shape.limits}"
            )
        if planner.vector_entries > shape.vector_mods:
            raise ValueError(
                f"the chains use {planner.vector_entries} vector mod entries, the "
                f"step holds {shape.vector_mods}"
            )
        if target.batch.chunk_ids.device.type != "cpu":
            raise ValueError("a step is built on the host")
        if len(visible.mask) != planner.shapes.card_total:
            raise ValueError(
                f"visibility over {len(visible.mask)} cards, the run has "
                f"{planner.shapes.card_total}"
            )
        self._planner = planner
        self._target = target
        self._visible = visible
        self._everything_visible = bool(visible.mask.all())
        self._bins = DeckBins(shape.bins)
        self._pending = _Pending()
        self._finished = False

    def add_examples(
        self,
        dojo: str,
        candidates: Candidates[DrawT],
        seeds: np.random.SeedSequence,
        ceiling: StepLimits | None = None,
    ) -> AddedExamples:
        """Plan a prefix of candidates' examples into what is left of the
        step: the planner prices and admits them against the room (its
        slot-budget policy, unchanged), runs the host stages, and the
        kept groups become decks placed into bins.

        Inputs: dojo (whose examples), candidates (a peek), seeds (this
            add's own: two adds into one step need different seeds, or the
            second repeats the first's mod draws), ceiling (the most cards
            and slots this add may take, below the room's; None: the room).
            A ceiling never refuses the add's first example: when nothing
            fits under it, the add is planned again within the first
            example's cards and the room's slots (that one example at
            most), logged as a warning.
        Output: AddedExamples (fill.examples_kept may be below the peek's).
        Side effects: the pending step (nothing is written to target).
        Exceptions: BudgetFull if no example fits the room, the segments
            or decks would pass their maxima, or the decks do not fit the
            bins; ExamplesDoNotFit when min_examples pass a fresh step's
            whole limits (an assembly error, as under plan); ValueError for
            a kept deck of more than BIN_WIDTH cards, or as
            StepPlanner.planned_examples.

        Example:
            >>> added = builder.add_examples("rarity.mtg", cursor.peek(n), seeds)
        """
        self._require_open()
        room = _capped(self.room(), ceiling)

        # Validate: room for the segments, then plan against the room
        if len(candidates.segments) > room.segments:
            raise BudgetFull(
                f"{len(candidates.segments)} segments, {room.segments} left"
            )
        try:
            planned = self._planned_within(dojo, candidates, seeds, room)
        except BudgetFull:
            if ceiling is None:
                raise
            # The ceiling never refuses the first example: that one, past it
            room = self._room_for_first(candidates)
            planned = self._planned_within(dojo, candidates, seeds, room)
            _LOGGER.warning(
                "%s: its first example (%d cards) passed this add's share "
                "(%d cards, %d slots); admitted past it",
                dojo,
                int(candidates.cards_per_example()[0]),
                ceiling.max_cards,
                ceiling.max_slots,
            )

        # The kept groups are decks: they must fit the deck budget and bins
        deck_sizes = np.concatenate([s.group_sizes for s in planned.segments])
        if len(deck_sizes) > room.decks:
            raise BudgetFull(f"{len(deck_sizes)} decks of {dojo!r}, {room.decks} left")
        placement = self._bins.placement_of(deck_sizes)
        if placement is None:
            raise BudgetFull(f"{len(deck_sizes)} decks of {dojo!r} do not fit the bins")

        # Record the add: cards and decks numbered after the earlier adds
        result = AddedExamples(
            dojo=dojo,
            fill=planned.fill,
            cards=range(self._pending.cards, self._pending.cards + planned.fill.cards),
            decks=range(
                len(self._bins.deck_sizes), len(self._bins.deck_sizes) + len(deck_sizes)
            ),
        )
        self._bins.record(placement)
        self._pending.plans.append(planned)
        self._pending.adds.append(result)
        return result

    def add_lessons(
        self,
        grader: GraderName,
        lessons: LessonRows,
        quota: GraderName | None = None,
    ) -> None:
        """Add a block of lessons for one grader class, counted against
        quota too when grader's block holds quotas (then quota must be one
        of them; a block without quotas ignores it: the scoring shape
        holds none).

        Inputs: grader (a class with a budget in the shape), lessons (its
            answer shape and dtype, scope ids exactly when scoped; reads
            within the step's cards and decks so far, or -1), quota (the
            adding member's name in a shared block, or None).
        Output: none. Side effects: the pending step (keeps a copy of
            lessons' arrays; counts them against quota).
        Exceptions: BudgetFull past the class's lesson budget or the
            quota's; KeyError for a class with no budget; HoldoutRefused
            for a read card (or a card of a read deck) hidden from the
            step's split; ValueError for lessons of another layout, reads
            outside the step, a quota of another block, or no quota of a
            block holding quotas.

        Example:
            >>> builder.add_lessons(GraderName("RegressionReadout"), rows)
        """
        self._require_open()
        budget = self._target.shape.lessons[grader]

        # Validate: the class's layout, reads within the step and visible,
        # the budget and the quota
        _require_lesson_layout(budget, lessons)
        self._require_reads(lessons.reads)
        self._require_visible(grader, lessons.reads)
        counted = self._counted_quota(grader, quota)
        left = self.room().lessons_for(grader, counted)
        if lessons.count > left:
            raise BudgetFull(f"{lessons.count} {grader} lessons, {left} left")
        kept = LessonRows(
            lessons.head_indices.copy(),
            lessons.reads.copy(),
            lessons.weights.copy(),
            lessons.answers.copy(),
            None if lessons.scope_ids is None else lessons.scope_ids.copy(),
        )
        self._pending.lessons.setdefault(grader, []).append(kept)
        if counted is not None:
            quotas = self._pending.quota_lessons
            quotas[counted] = quotas.get(counted, 0) + lessons.count

    def add_served_lessons(
        self,
        dojo: str,
        grader: GraderName,
        lessons: LessonRows,
        example_ids: np.ndarray,
        quota: GraderName | None = None,
    ) -> None:
        """add_lessons for examples served from the step's cards, then
        record their ids as dojo's served (the manifest's served).

        Inputs: dojo, grader, lessons (one per served example),
            example_ids (int64 [lessons.count], the served examples),
            quota (as add_lessons).
        Output: none. Side effects: the pending step.
        Exceptions: as add_lessons (nothing recorded then); ValueError
            when example_ids are not one per lesson.

        Example:
            >>> builder.add_served_lessons("cost.mtg", name, rows, ids)
        """
        if example_ids.shape != (lessons.count,):
            raise ValueError(
                f"{len(example_ids)} served ids for {lessons.count} lessons"
            )
        self.add_lessons(grader, lessons, quota)
        self._pending.served.setdefault(dojo, []).append(example_ids.astype(np.int64))

    def cards(self) -> StepCards:
        """The step's cards so far, in insertion order.

        Inputs: none. Output: StepCards (n = the cards added).
        Side effects: none. Exceptions: none.

        Example:
            >>> builder.cards().card_ids.shape
            (960,)
        """
        card_ids, codes, decks = self._pending_cards()
        result = StepCards(card_ids, codes, decks, self._visible.hidden(card_ids))
        return result

    @property
    def adds(self) -> tuple[AddedExamples, ...]:
        """The add_examples results so far, in order. Inputs: none.
        Output: tuple. Side effects: none. Exceptions: none."""
        return tuple(self._pending.adds)

    @property
    def split(self) -> Split:
        """The step's split (its VisibleCards'). Inputs: none. Output:
        Split. Side effects: none. Exceptions: none."""
        return self._visible.split

    @property
    def shape(self) -> StepShape:
        """The target's StepShape. Inputs: none. Output: StepShape. Side
        effects: none. Exceptions: none."""
        return self._target.shape

    @property
    def finished(self) -> bool:
        """Whether finish ran. Inputs: none. Output: bool. Side effects:
        none. Exceptions: none."""
        return self._finished

    @property
    def limits(self) -> StepLimits:
        """The planner's (and the step's) limits. Inputs: none. Output:
        StepLimits. Side effects: none. Exceptions: none."""
        return self._planner.limits

    def _planned_within(
        self,
        dojo: str,
        candidates: Candidates[DrawT],
        seeds: np.random.SeedSequence,
        room: StepRoom,
    ) -> PlannedExamples:
        """The planner's plan of candidates within room.

        Private helper - single consumer is add_examples.
        Inputs: dojo, candidates, seeds, room. Output: PlannedExamples
            (at least one example kept).
        Side effects: none (the planner's host stages run).
        Exceptions: BudgetFull when no example fits; ExamplesDoNotFit on a
            fresh step planned in its whole room (the step itself is too
            small: an assembly error); the planner's others.
        """
        try:
            planned = self._planner.planned_examples(
                candidates, seeds, _room_limits(room)
            )
        except ExamplesDoNotFit as refusal:
            if not self._pending.plans and room == self.room():
                raise  # nothing added yet, no ceiling: the step itself is too small
            raise BudgetFull(str(refusal)) from refusal
        if planned.fill.examples_kept == 0:
            raise BudgetFull(f"no example of {dojo!r} fits the room left")
        return planned

    def _room_for_first(self, candidates: Candidates[DrawT]) -> StepRoom:
        """The room an add whose first example passes ceiling plans in:
        the first example's cards (at least 1; never past the room's) and
        the room's slots, so that example at most is kept (with any
        card-less examples beside it), whether the ceiling's cards or its
        slots refused it.

        Private helper - single consumer is add_examples.
        Inputs: candidates (non-empty). Output: StepRoom.
        Side effects: none. Exceptions: none.
        """
        room = self.room()
        first = int(candidates.cards_per_example()[0])
        return replace(room, cards=min(room.cards, max(1, first)))

    def examples_to_peek(
        self, min_rows_per_example: int, ceiling: StepLimits | None = None
    ) -> int:
        """How many examples a feed peeks for the room left:
        StepPlanner.examples_to_peek within the room's cards and slots
        (capped by ceiling, as add_examples'; at least one example when
        the uncapped room peeks any, as a ceiling never refuses the first),
        0 when the room's cards or slots are spent.

        Inputs: min_rows_per_example (>= 1), ceiling (None: the room).
        Output: int (>= 0).
        Side effects: none. Exceptions: ValueError below 1.

        Example:
            >>> builder.examples_to_peek(drafter.min_rows_per_example)
            1024
        """
        room = self.room()
        if room.cards == 0 or room.slots == 0:
            return 0
        capped = _capped(room, ceiling)
        limits = _room_limits(capped)
        return max(1, self._planner.examples_to_peek(min_rows_per_example, limits))

    def room(self) -> StepRoom:
        """What is left of every budget. Inputs: none. Output: StepRoom.
        Side effects: none. Exceptions: none.

        Example:
            >>> builder.room().cards
            960
        """
        shape, pending = self._target.shape, self._pending
        return StepRoom(
            cards=shape.max_cards - pending.cards,
            slots=shape.max_slots - pending.slots,
            decks=shape.max_decks - len(self._bins.deck_sizes),
            segments=shape.max_segments - pending.segments,
            lessons={
                name: budget.count - pending.lesson_count(name)
                for name, budget in shape.lessons.items()
            },
            quotas={
                name: quota.count - pending.quota_lessons.get(name, 0)
                for name, quota in shape.quotas.items()
            },
        )

    def _counted_quota(
        self, grader: GraderName, quota: GraderName | None
    ) -> GraderName | None:
        """quota, for grader's block when the shape holds quotas in it (its
        members must name theirs); None for a block without quotas (the
        scoring shape's): nothing to count.

        Private helper - single consumer is add_lessons.
        Inputs: grader, quota. Output: GraderName or None.
        Side effects: none. Exceptions: ValueError for a quota of another
            block, or an add into a block with quotas naming none of them
            (a member must never fill its partners' room).
        """
        quotas = self._target.shape.quotas
        held = None if quota is None else quotas.get(quota)
        if held is not None and held.block != grader:
            raise ValueError(
                f"quota {quota!r} is block {held.block!r}'s, not {grader!r}"
            )
        shared = any(each.block == grader for each in quotas.values())
        if shared and held is None:
            raise ValueError(
                f"block {grader!r} holds quotas; an add into it names one, not {quota!r}"
            )
        return quota if shared else None

    def finish(self, learning_rates: tuple[float, float]) -> StepManifest:
        """Lay the step out into target: the batch (the shared slot layout,
        then card ids, padding decks, deck games and bin positions), every
        lesson block padded to its budget, and the learning rates.

        Inputs: learning_rates (encoder, heads: this step's scheduled).
        Output: StepManifest. Side effects: overwrites every array of
            target; closes the builder (a later add or finish raises).
        Exceptions: ValueError for a builder already finished.

        Example:
            >>> manifest = builder.finish((3e-4, 3e-3))
        """
        self._require_open()
        result = StepManifest(
            self._visible.split,
            tuple(self._pending.adds),
            self._fill_counts(),
            {dojo: np.concatenate(ids) for dojo, ids in self._pending.served.items()},
        )

        # The batch: shared layout first, then the step program's arrays
        self._write_batch()

        # Every class's lessons, padded to its budget
        for grader, block in self._target.lessons.items():
            _write_lessons(block, self._pending.lessons.get(grader, []))

        # This step's learning rates; then close
        self._target.learning_rates.numpy()[:] = learning_rates
        self._finished = True
        return result

    def _write_batch(self) -> None:
        """Write target's batch: lay_out over every pending segment (the
        layout StepBuffers writes), then card_ids (run-wide card indices,
        -1 absent), deck_ids with a deck of its own per padding card,
        deck_games and bin_positions.

        Private helper - single consumer is finish.
        Inputs: none. Output: none. Side effects: overwrites target.batch.
        Exceptions: ValueError as lay_out.
        """
        shape, batch = self._target.shape, self._target.batch
        segments = tuple(s for plan in self._pending.plans for s in plan.segments)
        planned = [p for plan in self._pending.plans for p in plan.planned]
        lay_out(
            batch.slot_layout(shape), segments, planned, self._planner.shapes.pad_id
        )

        # Card ids: each segment's present cards' run-wide indices
        pending_ids, _, _ = self._pending_cards()
        start = len(pending_ids)
        card_ids = batch.card_ids.numpy()
        card_ids.fill(-1)
        card_ids[:start] = pending_ids

        # Padding cards: a deck each, numbered from max_decks
        deck_ids = batch.deck_ids.numpy()
        deck_ids[start:] = shape.max_decks + np.arange(shape.max_cards - start)

        # Each real deck's game, then every card's bin position
        deck_games = batch.deck_games.numpy()
        deck_games.fill(-1)
        games = [np.full(len(s.group_sizes), game_index_of(s.game)) for s in segments]
        if games:
            joined = np.concatenate(games)
            deck_games[: len(joined)] = joined
        batch.bin_positions.numpy()[:] = self._bins.positions(shape.max_cards)

    def _fill_counts(self) -> StepFillCounts:
        """What the pending step uses.

        Private helper - single consumer is finish.
        Inputs: none. Output: StepFillCounts. Side effects: none.
        Exceptions: none.
        """
        pending = self._pending
        return StepFillCounts(
            slots=pending.slots,
            cards=pending.cards,
            decks=len(self._bins.deck_sizes),
            bins=self._bins.bins_used,
            lessons={
                name: pending.lesson_count(name) for name in self._target.shape.lessons
            },
        )

    def _require_reads(self, reads: np.ndarray) -> None:
        """Refuse a read that is neither -1, EMPTY_UNIT_READ, a card of the
        step so far, nor a deck read of a deck so far.

        Private helper - single consumer is add_lessons.
        Inputs: reads (int32 [n, R]). Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        shape = self._target.shape
        cards, decks = self._pending.cards, len(self._bins.deck_sizes)
        card_read = (reads >= 0) & (reads < cards)
        deck_read = (reads >= shape.deck_read(0)) & (reads < shape.deck_read(decks))
        if not (
            card_read | deck_read | (reads == -1) | (reads == EMPTY_UNIT_READ)
        ).all():
            raise ValueError(
                f"a lesson reads outside the step's {cards} cards and {decks} decks"
            )

    def _pending_cards(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The pending cards' run-wide ids, codes and decks, segment by
        segment (the order lay_out writes them in; every kept segment's
        groups are its decks, numbered across the adds).

        Private helper - consumers are cards, _require_visible and
        _write_batch.
        Inputs: none. Output: (card_ids int64, codes int64, decks int32),
            each [cards so far]. Side effects: none. Exceptions: none.
        """
        shapes = self._planner.shapes
        card_ids, codes, decks = [], [], []
        deck_start = 0
        for plan in self._pending.plans:
            for segment, planned in zip(plan.segments, plan.planned):
                present = ~planned.cards.absent
                ids = np.full(len(segment.rows), ABSENT_CARD, dtype=np.int64)
                ids[present] = shapes.cards_of(segment.game, segment.rows[present])
                code = np.full(len(segment.rows), ABSENT_CODE, dtype=np.int64)
                code[present] = card_codes(segment.game, segment.rows[present])
                groups = len(segment.group_sizes)
                deck = np.repeat(
                    np.arange(deck_start, deck_start + groups), segment.group_sizes
                )
                card_ids.append(ids)
                codes.append(code)
                decks.append(deck.astype(np.int32))
                deck_start += groups
        if not card_ids:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty.copy(), np.empty(0, dtype=np.int32)
        return np.concatenate(card_ids), np.concatenate(codes), np.concatenate(decks)

    def _require_visible(self, grader: GraderName, reads: np.ndarray) -> None:
        """Refuse reads holding a card, or a deck with a card, hidden from
        the step's split.

        Private helper - single consumer is add_lessons.
        Inputs: grader (for the message), reads (int32 [n, R], within the
            step). Output: none. Side effects: none.
        Exceptions: HoldoutRefused naming the grader, the split and a
            hidden card id.
        """
        if self._everything_visible:
            return
        card_ids, _, decks = self._pending_cards()
        hidden_cards = self._visible.hidden(card_ids)
        if not hidden_cards.any():
            return
        shape = self._target.shape
        card_reads = reads[(reads >= 0) & (reads < shape.deck_read(0))]
        deck_reads = reads[reads >= shape.deck_read(0)]
        hidden_decks = np.unique(decks[hidden_cards])
        read_decks = shape.deck_reads(hidden_decks)
        refused = np.concatenate(
            [
                card_reads[hidden_cards[card_reads]],
                deck_reads[np.isin(deck_reads, read_decks)],
            ]
        )
        if len(refused):
            raise HoldoutRefused(
                f"{grader} lessons read cards hidden from {self._visible.split.value}: "
                f"{len(refused)} reads, the first of card ids "
                f"{card_ids[hidden_cards][:3].tolist()}"
            )

    def _require_open(self) -> None:
        """Refuse a builder already finished.

        Private helper - consumers add_examples, add_lessons, finish.
        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        if self._finished:
            raise ValueError(
                "the step is finished: build the next one with a new builder"
            )


def _capped(room: StepRoom, ceiling: StepLimits | None) -> StepRoom:
    """room with its cards and slots at most ceiling's (room itself for
    None).

    Private helper - consumers are StepBuilder.add_examples and examples_to_peek.
    Inputs: room, ceiling. Output: StepRoom. Side effects: none.
    Exceptions: none.
    """
    if ceiling is None:
        return room
    return replace(
        room,
        cards=min(room.cards, ceiling.max_cards),
        slots=min(room.slots, ceiling.max_slots),
    )


def _room_limits(room: StepRoom) -> StepLimits:
    """room's cards and slots as the planner's limits.

    Private helper - consumers are StepBuilder.add_examples and examples_to_peek.
    Inputs: room. Output: StepLimits. Side effects: none.
    Exceptions: BudgetFull when no card or slot is left.
    """
    if room.cards < 1 or room.slots < 1:
        raise BudgetFull(f"{room.cards} cards and {room.slots} slots left")
    return StepLimits(room.cards, room.slots)


def _require_lesson_layout(budget: LessonBudget, lessons: LessonRows) -> None:
    """Refuse lessons not of budget's layout: reads per lesson, answer
    shape and dtype, scope ids exactly when scoped.

    Private helper - single consumer is StepBuilder.add_lessons.
    Inputs: budget, lessons. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    answer_dtype = torch.empty(0, dtype=budget.answer_dtype).numpy().dtype
    problems: list[str] = []
    if lessons.reads.shape[1] != budget.reads:
        problems.append(
            f"{lessons.reads.shape[1]} reads, the class reads {budget.reads}"
        )
    if (
        lessons.answers.shape[1:] != budget.answer_shape
        or lessons.answers.dtype != answer_dtype
    ):
        problems.append(
            f"answers {lessons.answers.dtype} {lessons.answers.shape[1:]}, the class's "
            f"{answer_dtype} {budget.answer_shape}"
        )
    if (lessons.scope_ids is not None) != budget.scoped:
        problems.append("scope ids are given exactly for a scoped class")
    if problems:
        raise ValueError(f"lessons of another layout: {'; '.join(problems)}")


def _write_lessons(block: LessonBlock, rows: list[LessonRows]) -> None:
    """Write rows into block one after another, then padding (head -1,
    reads -1, weight 0, answers 0, scope -1).

    Private helper - single consumer is StepBuilder.finish.
    Inputs: block (a host LessonBlock), rows. Output: none.
    Side effects: overwrites block. Exceptions: none (add_lessons checked).
    """
    heads, reads = block.head_indices.numpy(), block.reads.numpy()
    weights, answers = block.weights.numpy(), block.answers.numpy()
    scopes = None if block.scope_ids is None else block.scope_ids.numpy()
    heads.fill(-1)
    reads.fill(-1)
    weights.fill(0.0)
    answers.fill(0)
    if scopes is not None:
        scopes.fill(-1)
    start = 0
    for each in rows:
        stop = start + each.count
        heads[start:stop] = each.head_indices
        reads[start:stop] = each.reads
        weights[start:stop] = each.weights
        answers[start:stop] = each.answers
        if scopes is not None and each.scope_ids is not None:
            scopes[start:stop] = each.scope_ids
        start = stop
