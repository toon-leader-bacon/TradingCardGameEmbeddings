"""Tests for DrafterFeed over metric dojos (plans/archive/step_program.md, build
step 2): a draw's lessons hold today's task and labels.

Equivalence, step by step against DojoStepPlanner under one seed: each
lesson's reads, decoded through the finished batch (a card read is its
card row; a deck read every card row whose deck id is that deck; the
empty unit read no rows), equal today's units' bay rows in the shape's
read order; each answer equals the labels today's task_loss hands the
head (flipped where swapped; NaN where a masked vector is unobserved).
"""

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import torch

from src.dojos.resident.dojo_loss import DojoLoss
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.dojos.resident.example_feed import DrafterFeed, FeedWindow
from src.dojos.resident.metric.head_capacity import MlpCapacity
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.metric.metric_drafting import MetricDraft
from src.dojos.resident.metric.metric_task import LabelTensors
from src.training.resident.dojo_planning import DojoStepPlanner, PlanningParts
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_input import EMPTY_UNIT_READ, StepInput, StepShape
from src.utils.task_staging import DirectTaskCopier
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MetricFixture,
    card_dojo,
    class_pair_dojo,
    deck_dojo,
    embeddings,
    masked_vector_dojo,
    pair_dojo,
    pick_dojo,
    two_game_dojo,
)
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.resident_fakes import (
    one_dojo_parts,
    step_shape_of,
    train_builder,
)

BUDGET = 64
STEPS = 3
SEED = 0
HEAD_INDEX = 2
LEARNING_RATES = (0.0, 0.0)
COPIES = DirectTaskCopier(CPU)

KINDS: dict[str, Callable[[MetricFixture], MetricDojo]] = {
    "card": card_dojo,
    "deck": deck_dojo,
    "pair": pair_dojo,
    "two_game": two_game_dojo,
    "pick": pick_dojo,
    "pick_context": lambda fixture: pick_dojo(fixture, with_context=True),
    "pick_empty_context": lambda fixture: pick_dojo(
        fixture, with_context=True, empty_pools=True
    ),
    "masked_vector": masked_vector_dojo,
    "class_pair": class_pair_dojo,
}

# Each kind's read order (LessonReads.roles): the context first for a pick
ROLES = {
    "card": (0,),
    "deck": (0,),
    "pair": (0, 1),
    "two_game": (0,),
    "pick": (1, 0),
    "pick_context": (1, 0),
    "pick_empty_context": (1, 0),
    "masked_vector": (0,),
    "class_pair": (0, 1),
}

UnitRows = list[int] | None  # a read's card rows; None for an unused read


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


def _feed_shape(
    parts: PlanningParts, dojo: MetricDojo, extra_reads: int = 0
) -> StepShape:
    writer = dojo.lesson_writer(ScopeNumbering())
    head = writer.head_shape
    budget = head.budget(parts.limits.max_cards, writer.reads + extra_reads)
    return step_shape_of(parts, {head.name: budget})


def _feed(parts: PlanningParts, dojo: MetricDojo) -> DrafterFeed[Any, MetricDraft]:
    (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
    feed: DrafterFeed[Any, MetricDraft] = DrafterFeed(
        dojo.name, drafter, dojo.lesson_writer(ScopeNumbering()), HEAD_INDEX
    )
    feed.on_window(FeedWindow(1, {dojo.name: dojo.drafter_view()}))
    return feed


def _today_rows(
    draft: MetricDraft, bay: StepBuffers, roles: tuple[int, ...], width: int
) -> list[list[UnitRows]]:
    """Each example's units as bay rows, in read order, None-padded."""
    rows = bay.rows.numpy()
    result: list[list[UnitRows]] = []
    for example in range(len(draft.example_ids)):
        units = np.flatnonzero(draft.unit_examples == example)
        first = [u for u in units if draft.unit_roles[u] == roles[0]]
        reads: list[UnitRows] = (
            [None] if not first else [rows[draft.units == first[0]].tolist()]
        )
        for role in roles[1:]:
            reads += [
                rows[draft.units == u].tolist()
                for u in units
                if draft.unit_roles[u] == role
            ]
        result.append(reads + [None] * (width - len(reads)))
    return result


def _lesson_rows(step: StepInput, reads: np.ndarray) -> list[list[UnitRows]]:
    """Each lesson's reads decoded through the finished batch."""
    batch, cards = step.batch, step.shape.max_cards
    card_rows = batch.card_rows.numpy()
    deck_ids = batch.deck_ids.numpy()
    result: list[list[UnitRows]] = []
    for lesson in reads:
        decoded: list[UnitRows] = []
        for read in lesson.tolist():
            if read == -1:
                decoded.append(None)
            elif read == EMPTY_UNIT_READ:
                decoded.append([])
            elif read < cards:
                decoded.append([int(card_rows[read])])
            else:
                decoded.append(card_rows[deck_ids == read - cards].tolist())
        result.append(decoded)
    return result


def _today_labels(
    dojo: MetricDojo, draft: MetricDraft, monkeypatch: pytest.MonkeyPatch
) -> np.ndarray:
    """The labels today's task_loss hands the head, NaN where masked."""
    seen: list[LabelTensors] = []

    def recorded(embedded: torch.Tensor, task: Any, labels: LabelTensors) -> DojoLoss:
        seen.append(labels)
        return DojoLoss(torch.zeros(()), torch.zeros(()))

    head = dojo.head()
    assert head is not None
    monkeypatch.setattr(head, "loss", recorded)
    dojo.task_loss(embeddings(BUDGET), dojo.device_task(draft, COPIES))
    monkeypatch.undo()
    (labels,) = seen
    values = labels.values.numpy()
    if labels.mask is not None:
        values = np.where(labels.mask.numpy(), values, np.nan).astype(np.float32)
    return values


@pytest.mark.parametrize("kind", list(KINDS))
def test_drawn_lessons_hold_todays_task_and_labels(
    fixture: MetricFixture, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dojo = KINDS[kind](fixture)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    today = DojoStepPlanner(parts)
    (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
    cursor = drafter.training_cursor(dojo.drafter_view(), 1)
    feed = _feed(parts, dojo)
    shape = _feed_shape(parts, dojo)
    target = StepInput.allocate(shape, CPU, pinned=False)
    name = dojo.lesson_writer(ScopeNumbering()).head_shape.name
    roles = ROLES[kind]
    swaps = unobserved = 0

    for step in range(STEPS):
        planned = today.planned(drafter, cursor, np.random.SeedSequence((SEED, step)))
        builder = train_builder(parts.planner, target)
        kept = feed.draw(
            dojo.name, builder, 10**6, np.random.SeedSequence((SEED, step))
        )
        feed.advance(builder.finish(LEARNING_RATES))

        assert planned is not None
        assert kept == planned.fill.examples_kept
        draft = planned.draft
        assert isinstance(draft, MetricDraft)
        block = target.lessons[name]
        width = shape.lessons[name].reads
        assert _lesson_rows(target, block.reads.numpy()[:kept]) == _today_rows(
            draft, planned.step, roles, width
        )
        np.testing.assert_array_equal(
            block.answers.numpy()[:kept], _today_labels(dojo, draft, monkeypatch)
        )
        assert (block.head_indices.numpy()[:kept] == HEAD_INDEX).all()
        assert (block.weights.numpy()[:kept] == 1).all()
        assert (block.head_indices.numpy()[kept:] == -1).all()
        swaps += 0 if draft.swapped is None else int(draft.swapped.sum())
        unobserved += int(np.isnan(block.answers.numpy()[:kept]).sum())

    if kind in ("pair", "class_pair"):
        assert swaps > 0  # the flip is exercised
    if kind == "masked_vector":
        assert unobserved > 0  # the NaN path is exercised


def test_the_empty_context_is_read_as_the_empty_unit(fixture: MetricFixture) -> None:
    dojo = pick_dojo(fixture, with_context=True, empty_pools=True)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    target = StepInput.allocate(_feed_shape(parts, dojo), CPU, pinned=False)
    builder = train_builder(parts.planner, target)

    kept = _feed(parts, dojo).draw(dojo.name, builder, 10**6, np.random.SeedSequence(0))
    builder.finish(LEARNING_RATES)

    contexts = target.lessons[
        dojo.lesson_writer(ScopeNumbering()).head_shape.name
    ].reads.numpy()[:kept, 0]
    assert (contexts == EMPTY_UNIT_READ).any() and (contexts >= 0).any()


def test_a_wider_block_pads_each_lesson(fixture: MetricFixture) -> None:
    dojo = pick_dojo(fixture)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    shape = _feed_shape(parts, dojo, extra_reads=3)
    target = StepInput.allocate(shape, CPU, pinned=False)
    builder = train_builder(parts.planner, target)

    kept = _feed(parts, dojo).draw(dojo.name, builder, 10**6, np.random.SeedSequence(0))
    builder.finish(LEARNING_RATES)

    reads = target.lessons[
        dojo.lesson_writer(ScopeNumbering()).head_shape.name
    ].reads.numpy()[:kept]
    assert kept > 0 and reads.shape[1] == dojo.lesson_writer(ScopeNumbering()).reads + 3
    assert (reads[:, -3:] == -1).all()


class TestHeadShape:
    def test_options_with_and_without_context_are_other_shapes(
        self, fixture: MetricFixture
    ) -> None:
        alone = pick_dojo(fixture).head_shape()
        with_context = pick_dojo(fixture, with_context=True).head_shape()

        assert alone.grader == with_context.grader == "OptionChoiceReadout"
        assert alone.name != with_context.name

    def test_two_dojos_of_one_kind_share_a_shape(self, fixture: MetricFixture) -> None:
        assert (
            card_dojo(fixture).head_shape().name == card_dojo(fixture).head_shape().name
        )

    def test_the_hidden_width_is_part_of_the_shape(
        self, fixture: MetricFixture
    ) -> None:
        narrow = card_dojo(fixture, head=MlpCapacity(32)).head_shape()
        wide = card_dojo(fixture, head=MlpCapacity(64)).head_shape()

        assert narrow.name != wide.name

    def test_a_regression_names_its_loss(self, fixture: MetricFixture) -> None:
        assert ("loss", "mse") in card_dojo(fixture).head_shape().settings


class TestFeedRules:
    def _setup(
        self, fixture: MetricFixture
    ) -> tuple[MetricDojo, PlanningParts, StepInput]:
        dojo = card_dojo(fixture)
        parts = one_dojo_parts(fixture, dojo, BUDGET)
        return (
            dojo,
            parts,
            StepInput.allocate(_feed_shape(parts, dojo), CPU, pinned=False),
        )

    def test_a_second_draw_into_one_step_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        dojo, parts, target = self._setup(fixture)
        feed, builder = _feed(parts, dojo), train_builder(parts.planner, target)
        feed.draw(dojo.name, builder, 4, np.random.SeedSequence(0))

        with pytest.raises(ValueError, match="already drew"):
            feed.draw(dojo.name, builder, 4, np.random.SeedSequence(1))

    def test_a_finished_step_must_be_advanced_past(
        self, fixture: MetricFixture
    ) -> None:
        dojo, parts, target = self._setup(fixture)
        feed, builder = _feed(parts, dojo), train_builder(parts.planner, target)
        feed.draw(dojo.name, builder, 4, np.random.SeedSequence(0))
        builder.finish(LEARNING_RATES)

        with pytest.raises(ValueError, match="advance"):
            feed.draw(
                dojo.name,
                train_builder(parts.planner, target),
                4,
                np.random.SeedSequence(1),
            )

    def test_a_dropped_step_is_forgotten(self, fixture: MetricFixture) -> None:
        dojo, parts, target = self._setup(fixture)
        feed = _feed(parts, dojo)
        first = train_builder(parts.planner, target)
        feed.draw(dojo.name, first, 4, np.random.SeedSequence(0))

        second = train_builder(parts.planner, target)
        kept = feed.draw(dojo.name, second, 4, np.random.SeedSequence(0))
        manifest = second.finish(LEARNING_RATES)
        feed.advance(manifest)

        assert kept == 4
        assert manifest.drawn() == {dojo.name: 4}

    def test_advance_refuses_a_manifest_of_other_draws(
        self, fixture: MetricFixture
    ) -> None:
        dojo, parts, target = self._setup(fixture)
        feed, builder = _feed(parts, dojo), train_builder(parts.planner, target)
        manifest = builder.finish(LEARNING_RATES)
        feed.draw(
            dojo.name,
            train_builder(parts.planner, target),
            4,
            np.random.SeedSequence(0),
        )

        with pytest.raises(ValueError, match="the manifest drew 0"):
            feed.advance(manifest)

    def test_advance_refuses_another_steps_manifest_of_one_count(
        self, fixture: MetricFixture
    ) -> None:
        dojo, parts, target = self._setup(fixture)
        other_feed, other = _feed(parts, dojo), train_builder(parts.planner, target)
        other_feed.draw(dojo.name, other, 4, np.random.SeedSequence(0))
        foreign = other.finish(LEARNING_RATES)
        feed = _feed(parts, dojo)
        feed.draw(
            dojo.name,
            train_builder(parts.planner, target),
            4,
            np.random.SeedSequence(0),
        )

        with pytest.raises(ValueError, match="another step's"):
            feed.advance(foreign)

    def test_a_step_without_the_dojos_block_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        dojo, parts, _ = self._setup(fixture)
        target = StepInput.allocate(step_shape_of(parts), CPU, pinned=False)

        with pytest.raises(KeyError, match="no lesson block"):
            _feed(parts, dojo).draw(
                dojo.name,
                train_builder(parts.planner, target),
                4,
                np.random.SeedSequence(0),
            )

    def test_no_lessons_left_draws_nothing(self, fixture: MetricFixture) -> None:
        dojo, parts, _ = self._setup(fixture)
        head = dojo.lesson_writer(ScopeNumbering()).head_shape
        shape = step_shape_of(parts, {head.name: head.budget(0, 1)})
        builder = train_builder(
            parts.planner, StepInput.allocate(shape, CPU, pinned=False)
        )

        assert (
            _feed(parts, dojo).draw(dojo.name, builder, 4, np.random.SeedSequence(0))
            == 0
        )
        assert builder.room().cards == parts.limits.max_cards

    def test_before_a_window_and_for_another_dojo_it_refuses(
        self, fixture: MetricFixture
    ) -> None:
        dojo, parts, target = self._setup(fixture)
        (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
        feed: DrafterFeed[Any, MetricDraft] = DrafterFeed(
            dojo.name, drafter, dojo.lesson_writer(ScopeNumbering()), 0
        )
        builder = train_builder(parts.planner, target)

        with pytest.raises(ValueError, match="no window"):
            feed.draw(dojo.name, builder, 4, np.random.SeedSequence(0))
        with pytest.raises(ValueError, match="serves"):
            feed.draw("another", builder, 4, np.random.SeedSequence(0))
        with pytest.raises(ValueError, match="head index"):
            DrafterFeed(dojo.name, drafter, dojo.lesson_writer(ScopeNumbering()), -1)
