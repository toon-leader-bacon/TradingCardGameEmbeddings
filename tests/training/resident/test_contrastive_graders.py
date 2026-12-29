"""Contrastive graders over headless banks equal today's DojoLoss
(plans/archive/step_program.md, build step 3): every style's one-dojo step,
graded through a bank of three dojos' temperatures (the dojo's in the
middle), gives today's task_loss value, baseline and embedding
gradient; and scopes keep lessons of different scope ids apart."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.loss.info_nce import info_nce_terms
from src.dojos.resident.contrastive.contrastive_graders import (
    TEMPERATURE,
    CardPairs,
    InfoNceGrader,
    OddOneOutGrader,
    pair_units,
)
from src.dojos.resident.contrastive.positive_source import PositiveLayout
from src.dojos.resident.grader_registry import UnknownGrader, grader_of
from src.dojos.resident.head_banks import HeadBank
from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.training.resident.dojo_planning import DojoStepPlanner
from src.utils.step_planning.step_input import LessonBlock, StepInput
from src.utils.task_staging import DirectTaskCopier
from tests.dojos.resident.metric.metric_dojo_fakes import MetricFixture, embeddings
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.contrastive_lesson_fakes import (
    HEAD_INDEX,
    KINDS,
    SEED,
    dojo_of,
    feed_of,
    feed_shape_of,
)
from tests.training.resident.resident_fakes import one_dojo_parts, train_builder

BUDGET = 64
STEPS = 2
LEARNING_RATES = (0.0, 0.0)
COPIES = DirectTaskCopier(CPU)


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


def _bank(dojo: ContrastiveDojo[Any]) -> HeadBank:
    """Three dojos' temperatures, dojo's in the middle (others differ)."""
    mine = dojo.bank_constants()
    others = {TEMPERATURE: mine[TEMPERATURE] * 3.0}
    constants = {"other.0": others, dojo.name: mine, "other.2": others}
    return HeadBank.of_constants(dojo.head_shape(), constants)


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_bank_grades_as_todays_task_loss(fixture: MetricFixture, kind: str) -> None:
    dojo = dojo_of(fixture, kind)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    today = DojoStepPlanner(parts)
    (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
    cursor = drafter.training_cursor(dojo.drafter_view(), 1)
    feed = feed_of(parts, dojo)
    target = StepInput.allocate(feed_shape_of(parts, dojo), CPU, pinned=False)
    shape = dojo.lesson_writer(ScopeNumbering()).head_shape
    bank, grader = _bank(dojo), grader_of(shape)

    for step in range(STEPS):
        planned = today.planned(drafter, cursor, np.random.SeedSequence((SEED, step)))
        builder = train_builder(parts.planner, target)
        feed.draw(dojo.name, builder, 10**6, np.random.SeedSequence((SEED, step)))
        feed.advance(builder.finish(LEARNING_RATES))
        assert planned is not None

        # Today's loss and gradient over the bay's rows
        rows = embeddings(BUDGET, seed=step)
        expected = dojo.task_loss(rows, dojo.device_task(planned.draft, COPIES))
        (expected_gradient,) = torch.autograd.grad(expected.value, rows)

        # The bank's grading of the step's lessons over the same rows
        tallies = grader.grade(bank, target.lessons[shape.name], rows, target.batch)
        (gradient,) = torch.autograd.grad(tallies.values[HEAD_INDEX], rows)

        torch.testing.assert_close(tallies.values[HEAD_INDEX], expected.value)
        torch.testing.assert_close(tallies.baselines[HEAD_INDEX], expected.baseline)
        torch.testing.assert_close(gradient, expected_gradient)
        assert tallies.weights[0] == 0 and tallies.weights[2] == 0
        assert bool(tallies.finite.all())
        assert float(expected.value.detach()) > 0  # non-vacuous


def _two_lessons(scopes: list[int]) -> tuple[LessonBlock, Any]:
    """Two clique lessons of two cards each, cards 0-3, plus a padding
    lesson; scope ids as given."""
    block = LessonBlock(
        head_indices=torch.tensor([0, 0, -1], dtype=torch.int32),
        reads=torch.tensor([[0, 1], [2, 3], [-1, -1]], dtype=torch.int32),
        weights=torch.tensor([1.0, 1.0, 0.0]),
        answers=torch.ones(3, 2),
        scope_ids=torch.tensor([*scopes, -1], dtype=torch.int32),
    )
    batch = SimpleNamespace(
        card_ids=torch.arange(4, dtype=torch.int64),
        deck_ids=torch.zeros(4, dtype=torch.int32),
        deck_games=torch.zeros(8, dtype=torch.int16),
    )
    return block, batch


class TestScopes:
    def _baseline(self, scopes: list[int]) -> float:
        block, batch = _two_lessons(scopes)
        shape = HeadShape(
            "InfoNceObjective", "SingleCardStyle", (), (), (2,), torch.float32, True
        )
        bank = HeadBank.of_constants(shape, {"a": {TEMPERATURE: torch.tensor(0.1)}})
        rows = torch.randn(4, 3, generator=torch.Generator().manual_seed(0))
        grader = InfoNceGrader(CardPairs(PositiveLayout.CLIQUE))
        return float(grader.grade(bank, block, rows, batch).baselines[0])

    def test_one_scope_compares_both_lessons(self) -> None:
        # Each anchor: one positive, two negatives (the other lesson)
        assert self._baseline([0, 0]) == pytest.approx(np.log1p(2))

    def test_two_scopes_compare_nothing_across(self) -> None:
        # Each anchor: one positive, no negative
        assert self._baseline([0, 1]) == pytest.approx(0.0)

    def test_padding_and_unused_reads_are_no_unit(self) -> None:
        block, batch = _two_lessons([0, 0])
        units = pair_units(torch.randn(4, 3), batch, block)

        assert units.present.tolist() == [True] * 4 + [False] * 2


class TestRegistry:
    def test_an_unknown_layout_is_refused(self) -> None:
        shape = HeadShape(
            "InfoNceObjective", "NoLayout", (), (), (2,), torch.float32, True
        )

        with pytest.raises(UnknownGrader):
            grader_of(shape)

    def test_a_headless_bank_stacks_each_dojo_s_constants(self) -> None:
        shape = HeadShape(
            "InfoNceObjective", "SingleCardStyle", (), (), (2,), torch.float32, True
        )
        bank = HeadBank.of_constants(
            shape,
            {
                "a": {TEMPERATURE: torch.tensor(0.1)},
                "b": {TEMPERATURE: torch.tensor(0.2)},
            },
        )

        torch.testing.assert_close(
            bank.constant_of(TEMPERATURE), torch.tensor([0.1, 0.2])
        )
        with pytest.raises(ValueError, match="not of the bank's"):
            HeadBank.of_constants(
                shape,
                {
                    "a": {TEMPERATURE: torch.tensor(0.1)},
                    "b": {"other": torch.tensor(0.2)},
                },
            )


def _batch(cards: int) -> Any:
    return SimpleNamespace(
        card_ids=torch.arange(cards, dtype=torch.int64),
        deck_ids=torch.zeros(cards, dtype=torch.int32),
        deck_games=torch.zeros(2 * cards, dtype=torch.int16),
    )


class TestSharedBlocks:
    def test_each_anchor_reads_its_own_dojo_s_temperature(self) -> None:
        # Dojo 0's lesson (cards 0, 1) and dojo 1's (cards 2, 3), one scope
        block, batch = _two_lessons([0, 0])
        block.head_indices[1] = 1
        shape = HeadShape(
            "InfoNceObjective", "SingleCardStyle", (), (), (2,), torch.float32, True
        )
        temperatures = {"a": 0.1, "b": 0.5}
        bank = HeadBank.of_constants(
            shape, {d: {TEMPERATURE: torch.tensor(t)} for d, t in temperatures.items()}
        )
        rows = torch.randn(4, 3, generator=torch.Generator().manual_seed(1))
        grader = InfoNceGrader(CardPairs(PositiveLayout.CLIQUE))

        tallies = grader.grade(bank, block, rows, batch)

        # By hand: the 4 x 4 masks, each dojo's anchors at its temperature
        positives = torch.zeros(4, 4)
        positives[0, 1] = positives[1, 0] = positives[2, 3] = positives[3, 2] = 1.0
        ignored = torch.eye(4, dtype=torch.bool)
        for head, (dojo, temperature) in enumerate(temperatures.items()):
            terms = info_nce_terms(rows, positives, ignored, temperature)
            expected = terms.losses[2 * head : 2 * head + 2].mean()
            torch.testing.assert_close(tallies.values[head], expected)

    def test_odd_one_out_lessons_of_two_widths_share_a_block(self) -> None:
        # Lesson 0: 3 cards; lesson 1: 4 cards; padding
        block = LessonBlock(
            head_indices=torch.tensor([0, 0, -1], dtype=torch.int32),
            reads=torch.tensor(
                [[0, 1, 2, -1], [3, 4, 5, 6], [-1, -1, -1, -1]], dtype=torch.int32
            ),
            weights=torch.tensor([1.0, 1.0, 0.0]),
            answers=torch.tensor([2, 0, 0]),
            scope_ids=None,
        )
        shape = HeadShape(
            "OddOneOutStyle", "OddOneOutStyle", (), (), (), torch.int64, False
        )
        bank = HeadBank.of_constants(shape, {"a": {TEMPERATURE: torch.tensor(1.0)}})
        rows = torch.randn(7, 3, generator=torch.Generator().manual_seed(2))

        tallies = OddOneOutGrader().grade(bank, block, rows, _batch(7))

        torch.testing.assert_close(
            tallies.baselines[0],
            torch.tensor((np.log(3) + np.log(4)) / 2, dtype=torch.float32),
        )
        assert bool(tallies.finite.all())
