"""Metric graders over head banks equal today's DojoLoss
(plans/archive/step_program.md, build step 3): every kind's one-dojo step,
graded through a bank of three heads (the dojo's in the middle), gives
today's task_loss value, baseline and embedding gradient."""

import copy
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import torch
from torch import nn

from src.dojos.resident.example_feed import DrafterFeed, FeedWindow
from src.dojos.resident.grader_registry import UnknownGrader, grader_of
from src.dojos.resident.graders import UnitPooling, tallies_of, unit_vectors
from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.metric.metric_drafting import MetricDraft
from src.dojos.resident.metric.metric_reductions import PoolingKind
from src.training.resident.dojo_planning import DojoStepPlanner
from src.utils.step_planning.step_input import EMPTY_UNIT_READ, StepInput
from src.utils.task_staging import DirectTaskCopier
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MetricFixture,
    card_dojo,
    class_pair_dojo,
    deck_dojo,
    distribution_dojo,
    embeddings,
    masked_vector_dojo,
    multi_label_dojo,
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
STEPS = 2
SEED = 0
HEAD_INDEX = 1
LEARNING_RATES = (0.0, 0.0)
COPIES = DirectTaskCopier(CPU)

KINDS: dict[str, Callable[[MetricFixture], MetricDojo]] = {
    "card": card_dojo,
    "card_huber": lambda fixture: card_dojo(fixture),
    "card_attention": lambda fixture: card_dojo(fixture, pooling=PoolingKind.ATTENTION),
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
    "distribution": distribution_dojo,
    "multi_label": multi_label_dojo,
}


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


def _bank(dojo: MetricDojo) -> HeadBank:
    """A bank of three heads: two others (fresh weights, shifted
    constants) around dojo's."""
    head = dojo.head()
    assert head is not None
    others = []
    for seed in (1, 2):
        other = copy.deepcopy(head)
        torch.manual_seed(seed)
        for module in other.modules():
            reset = getattr(module, "reset_parameters", None)
            if module is not other and callable(reset):
                reset()
        with torch.no_grad():  # other constants too: a grader must read its row
            for buffer in other.buffers():
                if buffer.is_floating_point():
                    buffer.add_(0.5 * seed)
        others.append(other)
    heads: dict[str, nn.Module] = {
        "other.0": others[0],
        dojo.name: head,
        "other.2": others[1],
    }
    return HeadBank.of_heads(dojo.head_shape(), heads)


def _feed(parts: Any, dojo: MetricDojo) -> DrafterFeed[Any, MetricDraft]:
    (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
    feed: DrafterFeed[Any, MetricDraft] = DrafterFeed(
        dojo.name, drafter, dojo.lesson_writer(ScopeNumbering()), HEAD_INDEX
    )
    feed.on_window(FeedWindow(1, {dojo.name: dojo.drafter_view()}))
    return feed


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_bank_grades_as_todays_task_loss(fixture: MetricFixture, kind: str) -> None:
    if kind == "card_huber":
        fixture.context = _huber(fixture.context)
    dojo = KINDS[kind](fixture)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    today = DojoStepPlanner(parts)
    (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
    cursor = drafter.training_cursor(dojo.drafter_view(), 1)
    feed = _feed(parts, dojo)
    writer = dojo.lesson_writer(ScopeNumbering())
    shape = writer.head_shape
    step_shape = step_shape_of(
        parts, {shape.name: shape.budget(parts.limits.max_cards, writer.reads)}
    )
    target = StepInput.allocate(step_shape, CPU, pinned=False)
    bank, grader = _bank(dojo), grader_of(shape)
    if kind == "card_huber":
        assert ("loss", "huber") in shape.settings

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


def _huber(context: Any) -> Any:
    """context with the run's regression loss set to Huber."""
    import dataclasses

    from src.dojos.loss.regression_objective import RegressionLossKind

    return dataclasses.replace(context, regression_loss=RegressionLossKind.HUBER)


class TestTallies:
    def test_means_per_head_drop_padding(self) -> None:
        heads = torch.tensor([0, 1, 1, -1])
        values = torch.tensor([1.0, 2.0, 4.0, 100.0])
        weights = torch.tensor([1.0, 1.0, 1.0, 0.0])

        tallies = tallies_of(heads, values, values, weights, 3)

        assert tallies.values.tolist() == [1.0, 3.0, 0.0]
        assert tallies.weights.tolist() == [1.0, 2.0, 0.0]
        assert tallies.finite.all()

    def test_a_negative_baseline_floors_at_zero(self) -> None:
        heads, ones = torch.tensor([0]), torch.ones(1)

        assert tallies_of(heads, ones, -ones, ones, 1).baselines.tolist() == [0.0]


class TestUnitVectors:
    def _batch(self) -> Any:
        from types import SimpleNamespace

        # Cards 0, 1 in deck 0; card 2 in deck 1; card 3 padding (deck 3)
        return SimpleNamespace(
            deck_ids=torch.tensor([0, 0, 1, 3]),
            deck_games=torch.zeros(2 + 4, dtype=torch.int16),
        )

    def test_reads_gather_pool_and_fill(self) -> None:
        rows = torch.arange(8.0).reshape(4, 2)
        placeholders = torch.tensor([[9.0, 9.0], [7.0, 7.0]])
        reads = torch.tensor([1, 4 + 0, EMPTY_UNIT_READ, -1])
        heads = torch.tensor([0, 0, 1, 0])

        vectors = unit_vectors(
            rows, self._batch(), reads, heads, UnitPooling(None, placeholders)
        )

        assert vectors.tolist() == [[2.0, 3.0], [1.0, 2.0], [7.0, 7.0], [0.0, 0.0]]

    def test_attention_pools_with_the_read_s_query(self) -> None:
        rows = torch.tensor([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0], [0.0, 0.0]])
        queries = torch.tensor([[100.0, 0.0], [0.0, 100.0]])

        vectors = unit_vectors(
            rows,
            self._batch(),
            torch.tensor([4, 4]),
            torch.tensor([0, 1]),
            UnitPooling(queries, None),
        )

        torch.testing.assert_close(
            vectors, torch.tensor([[1.0, 0.0], [0.0, 1.0]]), atol=1e-4, rtol=0
        )


class TestBanks:
    def test_reset_head_redraws_one_row_only(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        bank = _bank(dojo)
        name = "readout.mlp.0.weight"
        before = bank.parameter_of(name).detach().clone()

        bank.reset_head(dojo.name)

        after = bank.parameter_of(name).detach()
        assert not torch.equal(after[HEAD_INDEX], before[HEAD_INDEX])
        assert torch.equal(after[0], before[0]) and torch.equal(after[2], before[2])

    def test_a_head_of_another_shape_is_refused(self, fixture: MetricFixture) -> None:
        card, deck = card_dojo(fixture), deck_dojo(fixture)
        card_head, deck_head = card.head(), deck.head()
        assert card_head is not None and deck_head is not None
        heads: dict[str, nn.Module] = {"a": card_head, "b": deck_head}

        with pytest.raises(ValueError, match="not of the bank's shape"):
            HeadBank.of_heads(card.head_shape(), heads)

    def test_a_bank_s_parameters_are_its_stacked_ones_only(
        self, fixture: MetricFixture
    ) -> None:
        bank = _bank(card_dojo(fixture))

        assert all(p.shape[0] == 3 for p in bank.parameters())

    def test_banks_are_keyed_by_shape(self, fixture: MetricFixture) -> None:
        card, deck = card_dojo(fixture), deck_dojo(fixture)
        banks = HeadBanks([_bank(card), _bank(deck)])

        assert banks.bank_of(deck.head_shape()).shape == deck.head_shape()
        with pytest.raises(ValueError, match="one bank per head shape"):
            HeadBanks([_bank(card), _bank(card)])

    def test_an_unknown_grader_is_refused(self) -> None:
        shape = HeadShape("NoReadout", "NoReduction", (), (), (), torch.float32, False)

        with pytest.raises(UnknownGrader):
            grader_of(shape)
