"""Tests for contrastive lessons through DrafterFeed (plans/step_program.md,
build step 2): a draw's lessons hold today's task.

Equivalence, step by step against DojoStepPlanner under one seed: each
lesson's reads, decoded through the finished batch (a card read is its
card row; a deck read every card row whose deck id is that deck), equal
today's units in the lesson's read order (single card and odd one out:
the bay's rows; the pooled styles: each UnitTask unit's members); each
answer equals what today's task holds (read weights, teacher vectors,
the intruders' places and validity), and slice match's keys agree with
the slices today's masks ignore as the same cards.
"""

import dataclasses
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import torch

from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.lesson_scopes import STEP_SCOPE, ScopeNumbering
from src.dojos.resident.contrastive.contrastive_lessons import (
    INFO_NCE_GRADER,
    SINGLE_CARD_REDUCTION,
    ContrastiveLessonWriter,
    PooledLessons,
    multiset_keys,
)
from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    ContrastiveStyleKind,
    DeckPositivesSpec,
    NeighbourLoss,
    PositiveSourceSpec,
    SelfPairPositivesSpec,
    TeacherNeighbourPositivesSpec,
)
from src.dojos.resident.contrastive.contrastive_style import ContrastiveDraft, UnitRead
from src.dojos.resident.contrastive.odd_one_out_style import OddOneOutTask
from src.dojos.resident.contrastive.pair_objectives import (
    InfoNceObjective,
    KlTask,
    PairMasks,
)
from src.dojos.resident.contrastive.pooled_units_style import UnitTask
from src.dojos.resident.contrastive.single_card_style import (
    PlainHostLayout,
    SingleCardStyle,
)
from src.dojos.resident.example_feed import DrafterFeed, FeedWindow
from src.dojos.resident.head_reset_policy import NeverReset
from src.schema.game_id import GameId
from src.training.resident.dojo_planning import DojoStepPlanner, PlanningParts
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_input import StepInput, StepShape
from src.utils.task_staging import DirectTaskCopier
from tests.dojos.resident.contrastive.teacher_fakes import (
    FakeTeacherShelf,
    teacher_of,
    views_of,
)
from tests.dojos.resident.metric.metric_dojo_fakes import MetricFixture
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.resident_fakes import (
    one_dojo_parts,
    step_shape_of,
    train_builder,
)

BUDGET = 64
STEPS = 3
SEED = 0
HEAD_INDEX = 1
LEARNING_RATES = (0.0, 0.0)
COPIES = DirectTaskCopier(CPU)
TEACHER = TeacherNeighbourPositivesSpec("ppmi")

Style = ContrastiveStyleKind
KINDS: dict[str, tuple[Style, int, PositiveSourceSpec]] = {
    "single_card": (Style.SINGLE_CARD, 2, DeckPositivesSpec()),
    "single_card_k3": (Style.SINGLE_CARD, 3, DeckPositivesSpec()),
    "self_pairs": (Style.SINGLE_CARD, 2, SelfPairPositivesSpec("jitter")),
    "teacher_star": (Style.SINGLE_CARD, 3, TEACHER),
    "teacher_weighted": (
        Style.SINGLE_CARD,
        3,
        dataclasses.replace(TEACHER, weighted_positives=True),
    ),
    "teacher_kl": (
        Style.SINGLE_CARD,
        2,
        dataclasses.replace(TEACHER, loss=NeighbourLoss.KL),
    ),
    "missing_card": (Style.MISSING_CARD, 3, DeckPositivesSpec()),
    "missing_card_k2": (Style.MISSING_CARD, 2, DeckPositivesSpec()),
    "odd_one_out": (Style.ODD_ONE_OUT, 2, DeckPositivesSpec()),
    "cross_slice": (Style.CROSS_SLICE, 4, DeckPositivesSpec()),
    "slice_match": (Style.SLICE_MATCH, 4, DeckPositivesSpec()),
    "slice_match_k2": (Style.SLICE_MATCH, 2, DeckPositivesSpec()),
    "card_in_contexts": (Style.CARD_IN_CONTEXTS, 3, DeckPositivesSpec()),
}

# Lesson g's read i as today's unit (of G examples), for the pooled styles
UnitOf = Callable[[int, int, int, int], int]
POOLED_UNITS: dict[Style, UnitOf] = {
    Style.MISSING_CARD: lambda g, i, groups, k: g if i == 0 else groups + g,
    Style.CROSS_SLICE: lambda g, i, groups, k: g * k + i,
    Style.SLICE_MATCH: lambda g, i, groups, k: 2 * g + i,
    Style.CARD_IN_CONTEXTS: lambda g, i, groups, k: 2 * g + i,
}

Rows = list[int] | None  # a read's card rows, sorted; None for an unused read


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


def _dojo(fixture: MetricFixture, kind: str) -> ContrastiveDojo[Any]:
    style, k, positives = KINDS[kind]
    context = fixture.context
    if isinstance(positives, TeacherNeighbourPositivesSpec):
        teacher = teacher_of(context.card_snapshots[GameId.MTG])
        shelf = FakeTeacherShelf({"ppmi": views_of(teacher)})
        context = dataclasses.replace(context, teachers=shelf)
    spec = ContrastiveDojoSpec(
        name=f"{kind}.mtg",
        game=GameId.MTG,
        augmentation=None,
        head_reset=NeverReset(),
        positives=positives,
        per_group=k,
        style=style,
    )
    dojo = spec.built(context)
    assert isinstance(dojo, ContrastiveDojo)
    return dojo


def _feed_shape(parts: PlanningParts, dojo: ContrastiveDojo[Any]) -> StepShape:
    writer = dojo.lesson_writer(ScopeNumbering())
    head = writer.head_shape
    return step_shape_of(
        parts, {head.name: head.budget(parts.limits.max_cards, writer.reads)}
    )


def _feed(
    parts: PlanningParts, dojo: ContrastiveDojo[Any]
) -> DrafterFeed[Any, ContrastiveDraft]:
    (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
    feed: DrafterFeed[Any, ContrastiveDraft] = DrafterFeed(
        dojo.name, drafter, dojo.lesson_writer(ScopeNumbering()), HEAD_INDEX
    )
    feed.on_window(FeedWindow(1, {dojo.name: dojo.drafter_view()}))
    return feed


def _lesson_rows(step: StepInput, reads: np.ndarray) -> list[list[Rows]]:
    """Each lesson's reads decoded through the finished batch."""
    cards = step.shape.max_cards
    card_rows = step.batch.card_rows.numpy()
    deck_ids = step.batch.deck_ids.numpy()
    result: list[list[Rows]] = []
    for lesson in reads.tolist():
        decoded: list[Rows] = []
        for read in lesson:
            if read == -1:
                decoded.append(None)
            elif read < cards:
                decoded.append([int(card_rows[read])])
            else:
                decoded.append(sorted(card_rows[deck_ids == read - cards].tolist()))
        result.append(decoded)
    return result


def _today_rows(
    kind: str, draft: ContrastiveDraft, task: Any, bay: StepBuffers
) -> list[list[Rows]]:
    """Each example's units as today's task builds them, in read order."""
    style, k, _ = KINDS[kind]
    rows = bay.rows.numpy()
    groups, width = draft.order.rows.shape
    if style not in POOLED_UNITS:
        return [
            [[int(rows[g * width + j])] for j in range(width)] for g in range(groups)
        ]
    assert isinstance(task, UnitTask)
    members, weights = task.members.numpy(), task.weights.numpy()
    reads = 2 if style is not Style.CROSS_SLICE else k
    result: list[list[Rows]] = []
    for g in range(groups):
        example: list[Rows] = []
        for i in range(reads):
            unit = POOLED_UNITS[style](g, i, groups, k)
            example.append(sorted(rows[members[unit][weights[unit] > 0]].tolist()))
        result.append(example)
    return result


def _check_answers(
    kind: str,
    draft: ContrastiveDraft,
    task: Any,
    answers: np.ndarray,
    weights: np.ndarray,
) -> None:
    """answers and weights against today's task."""
    style, k, _ = KINDS[kind]
    groups = draft.order.example_count
    if isinstance(task, KlTask):
        expected = task.targets.numpy()[: groups * k].reshape(groups, k, -1)
        np.testing.assert_array_equal(answers, expected)
    elif isinstance(task, OddOneOutTask):
        np.testing.assert_array_equal(answers, task.intruders.numpy())
        np.testing.assert_array_equal(weights, task.valid.numpy())
        return
    elif style is Style.SLICE_MATCH:
        _check_keys(answers, task)
    elif isinstance(task, PairMasks):
        _check_pair_weights(answers, task, k)
    else:
        assert (answers == 1).all()
    assert (weights == 1).all()


def _check_pair_weights(answers: np.ndarray, masks: PairMasks, k: int) -> None:
    """Today's positive weights are the products of the reads' weights."""
    positives = masks.positives.numpy()
    flat = answers.reshape(-1)
    for i, j in zip(*np.nonzero(positives)):
        assert i // k == j // k
        assert positives[i, j] == pytest.approx(flat[i] * flat[j])


def _check_keys(answers: np.ndarray, task: UnitTask) -> None:
    """Two slices of different lessons share a key exactly where today's
    masks ignore them (the same cards)."""
    keys = answers.reshape(-1)
    ignored = task.masks.ignored.numpy()
    lessons = np.arange(len(keys)) // 2
    other = lessons[:, None] != lessons[None, :]
    same = keys[:, None] == keys[None, :]
    np.testing.assert_array_equal(same[other], ignored[other])


@pytest.mark.parametrize("kind", list(KINDS))
def test_drawn_lessons_hold_todays_task(fixture: MetricFixture, kind: str) -> None:
    dojo = _dojo(fixture, kind)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    today = DojoStepPlanner(parts)
    (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
    cursor = drafter.training_cursor(dojo.drafter_view(), 1)
    feed = _feed(parts, dojo)
    shape = _feed_shape(parts, dojo)
    target = StepInput.allocate(shape, CPU, pinned=False)
    name = dojo.lesson_writer(ScopeNumbering()).head_shape.name
    seen_weights: list[np.ndarray] = []
    seen_keys: list[np.ndarray] = []

    for step in range(STEPS):
        seeds = np.random.SeedSequence((SEED, step))
        planned = today.planned(drafter, cursor, seeds)
        builder = train_builder(parts.planner, target)
        kept = feed.draw(
            dojo.name, builder, 10**6, np.random.SeedSequence((SEED, step))
        )
        feed.advance(builder.finish(LEARNING_RATES))

        assert planned is not None
        assert kept == planned.fill.examples_kept > 0
        draft = planned.draft
        assert isinstance(draft, ContrastiveDraft)
        task = dojo.device_task(draft, COPIES)
        block = target.lessons[name]
        assert _lesson_rows(target, block.reads.numpy()[:kept]) == _today_rows(
            kind, draft, task, planned.step
        )
        answers, weights = block.answers.numpy()[:kept], block.weights.numpy()[:kept]
        _check_answers(kind, draft, task, answers, weights)
        assert (block.head_indices.numpy()[:kept] == HEAD_INDEX).all()
        if kind == "odd_one_out":
            assert block.scope_ids is None
        else:
            assert block.scope_ids is not None
            # The first key a fresh numbering sees: the step's, or a
            # teacher-KL dojo's teacher's (forced)
            expected = STEP_SCOPE if kind != "teacher_kl" else STEP_SCOPE + 1
            assert (block.scope_ids.numpy()[:kept] == expected).all()
        assert (block.head_indices.numpy()[kept:] == -1).all()
        seen_weights.append(weights if kind == "odd_one_out" else answers)
        seen_keys.append(answers)

    # The paths that matter are exercised
    if kind == "teacher_weighted":
        assert (np.concatenate(seen_weights) != 1).any()
    if kind == "odd_one_out":
        assert set(np.concatenate(seen_weights).tolist()) == {0.0, 1.0}
    if kind == "slice_match":
        keys = np.concatenate(seen_keys)
        assert len(np.unique(keys)) < keys.size  # some slices repeat


class TestHeadShape:
    def test_two_dojos_of_one_style_and_k_share_a_shape(
        self, fixture: MetricFixture
    ) -> None:
        assert (
            _dojo(fixture, "single_card").head_shape().name
            == _dojo(fixture, "self_pairs").head_shape().name
        )

    def test_k_is_part_of_the_shape(self, fixture: MetricFixture) -> None:
        assert (
            _dojo(fixture, "single_card").head_shape().name
            != _dojo(fixture, "single_card_k3").head_shape().name
        )

    def test_a_star_is_another_shape_than_a_clique(
        self, fixture: MetricFixture
    ) -> None:
        star = _dojo(fixture, "teacher_star").head_shape()
        clique = _dojo(fixture, "single_card_k3").head_shape()
        assert star.name != clique.name
        assert ("positives", "star") in star.settings

    @pytest.mark.parametrize(
        ("kind", "grader", "scoped"),
        [
            ("single_card", "InfoNceObjective", True),
            ("teacher_kl", "TeacherKlObjective", True),
            ("missing_card", "InfoNceObjective", True),
            ("slice_match", "InfoNceObjective", True),
            ("odd_one_out", "OddOneOutStyle", False),
        ],
    )
    def test_graders_and_scopes(
        self, fixture: MetricFixture, kind: str, grader: str, scoped: bool
    ) -> None:
        shape = _dojo(fixture, kind).head_shape()
        assert (shape.grader, shape.scoped, shape.parameters) == (grader, scoped, ())

    def test_the_name_constants_are_the_class_names(self) -> None:
        assert INFO_NCE_GRADER == InfoNceObjective.__name__
        assert SINGLE_CARD_REDUCTION == SingleCardStyle.__name__

    def test_teacher_kl_answers_are_teacher_vectors(
        self, fixture: MetricFixture
    ) -> None:
        shape = _dojo(fixture, "teacher_kl").head_shape()
        assert (shape.answer_shape, shape.answer_dtype) == ((2, 4), torch.float32)


class TestWriter:
    @pytest.mark.parametrize("unit", [UnitRead(False, 2), UnitRead(True, 2)])
    def test_a_unit_outside_the_layout_is_refused(self, unit: UnitRead) -> None:
        plan = PooledLessons("CrossSliceCardLayout", (unit,))
        with pytest.raises(ValueError, match="outside"):
            ContrastiveLessonWriter(plan, PlainHostLayout(2), STEP_SCOPE)

    def test_no_unit_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no unit"):
            ContrastiveLessonWriter(PooledLessons("X", ()), PlainHostLayout(2), 0)

    def test_a_negative_scope_is_refused(self) -> None:
        plan = PooledLessons("CrossSliceCardLayout", (UnitRead(False, 0),))
        with pytest.raises(ValueError, match="scope"):
            ContrastiveLessonWriter(plan, PlainHostLayout(2), -1)

    def test_a_draft_of_another_add_is_refused(self, fixture: MetricFixture) -> None:
        dojo = _dojo(fixture, "single_card")
        parts = one_dojo_parts(fixture, dojo, BUDGET)
        target = StepInput.allocate(_feed_shape(parts, dojo), CPU, pinned=False)
        (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
        cursor = drafter.training_cursor(dojo.drafter_view(), 1)
        builder = train_builder(parts.planner, target)
        added = builder.add_examples(
            dojo.name, cursor.peek(4), np.random.SeedSequence(0)
        )
        other = drafter.write_task(cursor.peek(3), 3, builder.limits)

        with pytest.raises(ValueError, match="another add"):
            dojo.lesson_writer(ScopeNumbering()).lessons_of(
                other, added, builder.shape, 0
            )


class TestMultisetKeys:
    def test_order_is_free(self) -> None:
        keys = multiset_keys(GameId.MTG, np.array([[1, 2, 3], [3, 1, 2]]))
        assert keys[0] == keys[1]

    def test_copies_count(self) -> None:
        keys = multiset_keys(GameId.MTG, np.array([[1, 1, 2], [1, 2, 2]]))
        assert keys[0] != keys[1]

    def test_a_negative_row_is_refused(self) -> None:
        with pytest.raises(ValueError, match=">= 0"):
            multiset_keys(GameId.MTG, np.array([[1, -1]]))

    def test_games_differ(self) -> None:
        rows = np.array([[1, 2]])
        assert (
            multiset_keys(GameId.MTG, rows)[0] != multiset_keys(GameId.GUNDAM, rows)[0]
        )
