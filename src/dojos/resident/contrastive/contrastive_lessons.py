"""Contrastive lessons: a contrastive dojo's kept examples as lesson rows
of its head shape (plans/archive/step_program.md, build step 2; S1: answers
travel with the step as values written on the host).

One lesson per example. Its reads are the example's units, in its lesson
plan's order (LessonPlan, the style's lesson half): a card read is the
card's index in the step, a deck read StepShape.deck_read of one of the
example's groups. The add places example g's R card rows at
added.cards.start + g R onwards and its G groups as decks
added.decks.start + g G onwards, so each unit is a fixed place inside
its example (UnitRead).

Each plan (style): its reads; its answer; its weight.
- SingleCardLessons (single card, InfoNCE): its k cards; each read's
  positive weight, float32 [k]; 1.
- TeacherKlLessons (single card, teacher-KL): its k cards; each read's
  teacher vector, float32 [k, D_t]; 1.
- PooledLessons (missing card, cross slice, card in contexts): the
  layout's units (missing card: the slice's deck, then the missing card;
  cross slice: its k cards; card in contexts: the anchor in each
  context); each read's positive weight (1), float32 [units]; 1.
- SliceMatchLessons (slice match): the two slices' decks; each slice's
  multiset key, int64 [2]; 1.
- OddOneOutLessons (odd one out): its k + 1 cards, in group order; the
  intruder's place, int64; 1 for a clean intruder, else 0.

What a grader derives from the step instead of an answer: which pairs
of one lesson are positive (from its head shape: the reduction and its
settings), a card read's identity (the batch's card_ids: the same card
in another lesson is ignored; -1 is no one card), a missing card's key
(its card read's card id), and a pair's weight (the product of its two
reads' weights). Temperature is per dojo, a bank buffer, not part of
the shape. A writer's scope id is one per dojo, numbered at assembly
from the dojo's ScopeKey (`../lesson_scopes.py`; STEP_SCOPE: compared
with every lesson of the step).

A multiset key is a wrapping sum of mixed card codes (game_index_of,
the batch's deck_games numbering, and the snapshot row; order-free,
copies counted), so two slices of the same cards share a key; two
different slices collide with probability about 2^-64.
"""

from dataclasses import dataclass

import numpy as np
import torch

from src.dojos.resident.contrastive.contrastive_style import (
    ContrastiveDraft,
    HostLayout,
    HostTargets,
    LessonAnswers,
    LessonPlan,
    UnitRead,
)
from src.dojos.resident.contrastive.positive_source import PositiveLayout
from src.dojos.resident.head_shapes import HeadShape
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.step_planning.card_codes import card_codes
from src.utils.step_planning.step_builder import AddedExamples, LessonRows
from src.utils.step_planning.step_input import StepShape

# The grader of the pooled styles (InfoNceObjective's class name: this
# module cannot import pair_objectives, which imports it)
INFO_NCE_GRADER = "InfoNceObjective"

# The single card plans' reduction (SingleCardStyle's class name)
SINGLE_CARD_REDUCTION = "SingleCardStyle"

# splitmix64's constants: the increment and the finaliser's multipliers
_MIX_INCREMENT = np.uint64(0x9E3779B97F4A7C15)
_MIX_FIRST = np.uint64(0xBF58476D1CE4E5B9)
_MIX_SECOND = np.uint64(0x94D049BB133111EB)


class ContrastiveLessonWriter:
    """Satisfies LessonWriter[ContrastiveDraft]: one contrastive dojo's
    lessons."""

    def __init__(self, plan: LessonPlan, layout: HostLayout, scope_id: int) -> None:
        """Inputs: plan (the style's lesson half), layout (its host half:
            R and the group sizes the units index), scope_id (>= 0;
            STEP_SCOPE compares across the whole step; unread for an
            unscoped head shape, whose lessons carry no scope).
        Output: none. Side effects: none.
        Exceptions: ValueError for no unit, a unit outside the layout's
            rows or groups, or a negative scope_id.

        Example:
            >>> writer = dojo.lesson_writer(scopes)
        """
        _require_units_fit(plan.unit_reads, layout)
        if scope_id < 0:
            raise ValueError(f"a scope id is >= 0, got {scope_id}")
        self._plan = plan
        self._layout = layout
        self._scope_id = scope_id
        self._head_shape = plan.head_shape()

    @property
    def head_shape(self) -> HeadShape:
        """See LessonWriter. Inputs: none. Output: HeadShape. Side effects:
        none. Exceptions: none."""
        return self._head_shape

    @property
    def reads(self) -> int:
        """See LessonWriter: the plan's units. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return len(self._plan.unit_reads)

    def lessons_of(
        self,
        draft: ContrastiveDraft,
        added: AddedExamples,
        step: StepShape,
        head_index: int,
    ) -> LessonRows:
        """See LessonWriter: each example's units as step reads, -1 past
        them up to the block's R; the plan's answers and weights; the
        writer's scope id when the head shape is scoped.

        Inputs: draft (write_task's, for added's kept examples), added,
            step, head_index.
        Output: LessonRows, one per kept example, in draft order.
        Side effects: none.
        Exceptions: KeyError when step has no block for the head shape;
            ValueError for a draft of another add, more units than the
            block's R, or as the plan's answers_of.

        Example:
            >>> rows = writer.lessons_of(draft, added, builder.shape, 0)
            >>> rows.reads.shape
            (512, 2)
        """
        # Validate the draft against the add; the block's width
        _require_draft_matches(draft, added, self._layout)
        width = step.lessons[self._head_shape.name].reads

        # Reads: each unit at its place in its example
        reads = _example_reads(self._plan.unit_reads, self._layout, added, step, width)

        # Answers and weights from the plan; one scope for the dojo
        answers = self._plan.answers_of(draft)
        count = draft.order.example_count
        scopes = None
        if self._head_shape.scoped:
            scopes = np.full(count, self._scope_id, dtype=np.int32)
        result = LessonRows(
            head_indices=np.full(count, head_index, dtype=np.int32),
            reads=reads,
            weights=answers.weights,
            answers=answers.answers,
            scope_ids=scopes,
        )
        return result


@dataclass(frozen=True)
class SingleCardLessons:
    """Satisfies LessonPlan: every card a unit under the source's layout
    (clique or star), graded by InfoNCE; answers are the reads' positive
    weights. grader: the objective's class name; per_group: k;
    positives: the source's layout."""

    grader: str
    per_group: int
    positives: PositiveLayout

    def head_shape(self) -> HeadShape:
        """See LessonPlan: the grader over SingleCardStyle, the positives
        layout a setting, float32 [k] answers.

        Example:
            >>> SingleCardLessons("InfoNceObjective", 2, PositiveLayout.STAR).head_shape().settings
            (('positives', 'star'),)
        """
        return _headless_shape(
            self.grader,
            SINGLE_CARD_REDUCTION,
            {"positives": self.positives.value},
            (self.per_group,),
            torch.float32,
            scoped=True,
        )

    @property
    def unit_reads(self) -> tuple[UnitRead, ...]:
        """See LessonPlan: the k cards."""
        return card_units(self.per_group)

    def answers_of(self, draft: ContrastiveDraft) -> LessonAnswers:
        """See LessonPlan: the order's weights (1 without them), weight 1.

        Example:
            >>> plan.answers_of(draft).answers.dtype
            dtype('float32')
        """
        order = draft.order
        answers = (
            np.ones(order.rows.shape, dtype=np.float32)
            if order.weights is None
            else order.weights.astype(np.float32)
        )
        return LessonAnswers(answers, _ones(order.example_count))


@dataclass(frozen=True)
class TeacherKlLessons:
    """Satisfies LessonPlan: every card a unit, graded by teacher-KL (its
    comparison set is every other card in scope, whatever the source's
    layout); answers are the reads' teacher vectors. grader: the
    objective's class name; per_group: k; targets: the source's host
    half (refused without vectors)."""

    grader: str
    per_group: int
    targets: HostTargets

    def __post_init__(self) -> None:
        """Refuse a source without teacher vectors. Inputs: none. Output:
        none. Side effects: none. Exceptions: ValueError."""
        _require_targets(self.targets, Split.TRAIN)

    def head_shape(self) -> HeadShape:
        """See LessonPlan: the grader over SingleCardStyle, float32 [k,
        D_t] answers (D_t from TRAIN's vectors).

        Example:
            >>> plan.head_shape().answer_shape
            (2, 4)
        """
        width = int(_require_targets(self.targets, Split.TRAIN).shape[1])
        return _headless_shape(
            self.grader,
            SINGLE_CARD_REDUCTION,
            {},
            (self.per_group, width),
            torch.float32,
            scoped=True,
        )

    @property
    def unit_reads(self) -> tuple[UnitRead, ...]:
        """See LessonPlan: the k cards."""
        return card_units(self.per_group)

    def answers_of(self, draft: ContrastiveDraft) -> LessonAnswers:
        """See LessonPlan: each row's teacher vector on draft's split,
        weight 1.

        Example:
            >>> plan.answers_of(draft).answers.shape
            (512, 2, 4)
        """
        table = _require_targets(self.targets, draft.split)
        answers = table[draft.order.rows].astype(np.float32)
        return LessonAnswers(answers, _ones(draft.order.example_count))


@dataclass(frozen=True)
class PooledLessons:
    """Satisfies LessonPlan: a pooled group style's units, graded by
    InfoNCE; answers are the reads' positive weights, 1 (the pooled
    styles ignore draw weights today; ones keep the per-read weight
    path single card has). layout: the UnitLayout's class name (the
    reduction); units: its units."""

    layout: str
    units: tuple[UnitRead, ...]

    def head_shape(self) -> HeadShape:
        """See LessonPlan: INFO_NCE_GRADER over the layout, float32
        [units] answers.

        Example:
            >>> MissingCardLayout().lesson_plan(3, GameId.MTG).head_shape().reduction
            'MissingCardLayout'
        """
        return _headless_shape(
            INFO_NCE_GRADER,
            self.layout,
            {},
            (len(self.units),),
            torch.float32,
            scoped=True,
        )

    @property
    def unit_reads(self) -> tuple[UnitRead, ...]:
        """See LessonPlan: the layout's."""
        return self.units

    def answers_of(self, draft: ContrastiveDraft) -> LessonAnswers:
        """See LessonPlan: weights of 1, weight 1.

        Example:
            >>> plan.answers_of(draft).answers.shape
            (512, 2)
        """
        count = draft.order.example_count
        answers = np.ones((count, len(self.units)), dtype=np.float32)
        return LessonAnswers(answers, _ones(count))


@dataclass(frozen=True)
class SliceMatchLessons:
    """Satisfies LessonPlan: slice match's two slices (decks), graded by
    InfoNCE; answers are the slices' multiset keys. layout: the
    UnitLayout's class name (the reduction); per_group: k (even);
    game: the style's (the keys' card codes)."""

    layout: str
    per_group: int
    game: GameId

    def head_shape(self) -> HeadShape:
        """See LessonPlan: INFO_NCE_GRADER over the layout, int64 [2]
        answers.

        Example:
            >>> SliceMatchLessons("SliceMatchLayout", 4, GameId.MTG).head_shape().answer_dtype
            torch.int64
        """
        return _headless_shape(
            INFO_NCE_GRADER, self.layout, {}, (2,), torch.int64, scoped=True
        )

    @property
    def unit_reads(self) -> tuple[UnitRead, ...]:
        """See LessonPlan: the two decks."""
        return (UnitRead(True, 0), UnitRead(True, 1))

    def answers_of(self, draft: ContrastiveDraft) -> LessonAnswers:
        """See LessonPlan: each slice's key (multiset_keys over its k / 2
        rows), weight 1.

        Example:
            >>> plan.answers_of(draft).answers.shape
            (512, 2)
        """
        rows = draft.order.rows
        count = len(rows)
        slices = rows.reshape(count * 2, self.per_group // 2)
        answers = multiset_keys(self.game, slices).reshape(count, 2)
        return LessonAnswers(answers, _ones(count))


@dataclass(frozen=True)
class OddOneOutLessons:
    """Satisfies LessonPlan: one group of k + 1 cards; the answer is the
    intruder's place, the weight 1 where the intruder is clean.
    style: OddOneOutStyle's class name (its own grading: grader and
    reduction); per_group: k."""

    style: str
    per_group: int

    def head_shape(self) -> HeadShape:
        """See LessonPlan: the style's own grading, int64 scalar answers,
        unscoped (a group is graded alone).

        Example:
            >>> OddOneOutLessons("OddOneOutStyle", 7).head_shape().scoped
            False
        """
        return _headless_shape(
            self.style, self.style, {}, (), torch.int64, scoped=False
        )

    @property
    def unit_reads(self) -> tuple[UnitRead, ...]:
        """See LessonPlan: the k + 1 cards in group order."""
        return card_units(self.per_group + 1)

    def answers_of(self, draft: ContrastiveDraft) -> LessonAnswers:
        """See LessonPlan: the intruders' places, weights their validity.
        Raises ValueError for an order without intruders.

        Example:
            >>> plan.answers_of(draft).weights.dtype
            dtype('float32')
        """
        intruders = draft.order.intruders
        if intruders is None:
            raise ValueError("odd one out needs an order with intruders")
        return LessonAnswers(
            intruders.places.astype(np.int64), intruders.valid.astype(np.float32)
        )


def card_units(count: int) -> tuple[UnitRead, ...]:
    """count card units, rows 0 .. count - 1 (the card plans' and the
    card layouts' units).

    Inputs: count (>= 0). Output: tuple. Side effects: none.
    Exceptions: none.

    Example:
        >>> card_units(2)
        (UnitRead(deck=False, place=0), UnitRead(deck=False, place=1))
    """
    return tuple(UnitRead(False, place) for place in range(count))


def multiset_keys(game: GameId, rows: np.ndarray) -> np.ndarray:
    """Each row of rows' multiset key: the wrapping sum of splitmix64 over
    each entry's card code (game_index_of(game) << 32 | row).

    Inputs: game, rows (int64 [m, s], rows >= 0). Output: int64 [m].
    Side effects: none. Exceptions: ValueError for a negative row (it
        would wrap into another card's code).

    Example:
        >>> keys = multiset_keys(GameId.MTG, np.array([[1, 2], [2, 1], [1, 3]]))
        >>> bool(keys[0] == keys[1]), bool(keys[0] == keys[2])
        (True, False)
    """
    if rows.size and int(rows.min()) < 0:
        raise ValueError(f"multiset keys need card rows >= 0, got {int(rows.min())}")
    codes = card_codes(game, rows.reshape(-1)).reshape(rows.shape).view(np.uint64)
    mixed = codes + _MIX_INCREMENT
    mixed = (mixed ^ (mixed >> np.uint64(30))) * _MIX_FIRST
    mixed = (mixed ^ (mixed >> np.uint64(27))) * _MIX_SECOND
    mixed = mixed ^ (mixed >> np.uint64(31))
    return mixed.sum(axis=1, dtype=np.uint64).view(np.int64)


def _headless_shape(
    grader: str,
    reduction: str,
    settings: dict[str, str],
    answer_shape: tuple[int, ...],
    answer_dtype: torch.dtype,
    *,
    scoped: bool,
) -> HeadShape:
    """A headless objective's HeadShape (no parameters).

    Private helper - consumers are the plans' head_shape.
    Inputs: as HeadShape.of_head without the head. Output: HeadShape.
    Side effects: none. Exceptions: ValueError as HeadShape.
    """
    return HeadShape.of_head(
        grader, reduction, None, settings, answer_shape, answer_dtype, scoped
    )


def _ones(count: int) -> np.ndarray:
    """float32 [count] ones: lesson weights. Private helper - consumers
    are the plans' answers_of. Inputs: count. Output: array. Side
    effects: none. Exceptions: none."""
    return np.ones(count, dtype=np.float32)


def _require_targets(targets: HostTargets, split: Split) -> np.ndarray:
    """split's host teacher vectors.

    Private helper - consumers are TeacherKlLessons' methods.
    Inputs: targets, split. Output: float32 [card rows, D_t].
    Side effects: none. Exceptions: ValueError without them.
    """
    result = targets.host_targets(split)
    if result is None:
        raise ValueError("teacher-KL needs a source with teacher vectors")
    return result


def _require_units_fit(units: tuple[UnitRead, ...], layout: HostLayout) -> None:
    """Refuse no unit, a card unit outside the layout's R rows or a deck
    unit outside its groups.

    Private helper - single consumer is ContrastiveLessonWriter.__init__.
    Inputs: units, layout. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    if not units:
        raise ValueError("a lesson plan reads no unit")
    for unit in units:
        bound = len(layout.group_sizes) if unit.deck else layout.rows_per_example
        if not 0 <= unit.place < bound:
            kind = "groups" if unit.deck else "rows"
            raise ValueError(f"unit {unit} is outside the layout's {bound} {kind}")


def _require_draft_matches(
    draft: ContrastiveDraft, added: AddedExamples, layout: HostLayout
) -> None:
    """Refuse a draft whose examples, cards (n R) or decks (n G) differ
    from added's.

    Private helper - single consumer is ContrastiveLessonWriter.lessons_of.
    Inputs: draft, added, layout. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    count = draft.order.example_count
    drafted = (
        count,
        count * layout.rows_per_example,
        count * len(layout.group_sizes),
    )
    placed = (added.fill.examples_kept, len(added.cards), len(added.decks))
    if drafted != placed:
        raise ValueError(
            f"the draft holds (examples, cards, decks) {drafted}, the add {placed}: "
            "a draft of another add"
        )


def _example_reads(
    units: tuple[UnitRead, ...],
    layout: HostLayout,
    added: AddedExamples,
    step: StepShape,
    width: int,
) -> np.ndarray:
    """Each example's reads: unit u of example g is card added.cards.start
    + g R + place, or the deck read of added.decks.start + g G + place;
    -1 past the units.

    Private helper - single consumer is ContrastiveLessonWriter.lessons_of.
    Inputs: units, layout, added (its examples: its fill's kept), step,
    width (the block's R). Output: int32 [n, width]. Side effects: none.
    Exceptions: ValueError when the units pass width.
    """
    if len(units) > width:
        raise ValueError(f"a lesson reads {len(units)} units, the block holds {width}")
    count = added.fill.examples_kept
    examples = np.arange(count, dtype=np.int64)
    result = np.full((count, width), -1, dtype=np.int32)

    # Each unit: its card, or its deck's read, in every example
    for column, unit in enumerate(units):
        if unit.deck:
            decks = added.decks.start + examples * len(layout.group_sizes) + unit.place
            result[:, column] = step.deck_reads(decks)
        else:
            cards = added.cards.start + examples * layout.rows_per_example + unit.place
            result[:, column] = cards
    return result
