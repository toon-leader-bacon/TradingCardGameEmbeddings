"""Head banks grade heads of any capacity (head_capacity.py) as today's
DojoLoss does: linear heads and wider, deeper MLPs, chosen run-wide,
build, grade equal to task_loss through a bank, and backprop into the
bank's parameters."""

import copy
import dataclasses
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
import torch
from torch import nn

from src.dojos.resident.example_feed import DrafterFeed, FeedWindow
from src.dojos.resident.grader_registry import grader_of
from src.dojos.resident.head_banks import HeadBank
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.dojos.resident.metric.head_capacity import (
    HeadCapacity,
    LinearCapacity,
    MetricHeadCapacities,
    MlpCapacity,
)
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.metric.metric_drafting import MetricDraft
from src.training.resident.dojo_planning import DojoStepPlanner
from src.utils.step_planning.step_input import StepInput
from src.utils.task_staging import DirectTaskCopier
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MetricFixture,
    card_dojo,
    class_pair_dojo,
    embeddings,
    masked_vector_dojo,
    pick_dojo,
)
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.resident_fakes import (
    one_dojo_parts,
    step_shape_of,
    train_builder,
)

BUDGET = 64
SEED = 0
HEAD_INDEX = 1
LEARNING_RATES = (0.0, 0.0)
COPIES = DirectTaskCopier(CPU)

KINDS: dict[str, Callable[[MetricFixture], MetricDojo]] = {
    "card": card_dojo,
    "class_pair": class_pair_dojo,
    "masked_vector": masked_vector_dojo,
    "pick_context": lambda fixture: pick_dojo(fixture, with_context=True),
    "pick": pick_dojo,
}
CAPACITIES: dict[str, HeadCapacity] = {
    "linear": LinearCapacity(),
    "deep": MlpCapacity(48, depth=3),
}


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    torch.manual_seed(SEED)
    return MetricFixture(tmp_path)


def _bank(dojo: MetricDojo) -> HeadBank:
    """A bank of three heads: two reseeded copies around dojo's."""
    head = dojo.head()
    assert head is not None
    heads: dict[str, nn.Module] = {}
    for seed, name in ((1, "other.0"), (None, dojo.name), (2, "other.2")):
        if seed is None:
            heads[name] = head
            continue
        other = copy.deepcopy(head)
        torch.manual_seed(seed)
        for module in other.modules():
            reset = getattr(module, "reset_parameters", None)
            if module is not other and callable(reset):
                reset()
        heads[name] = other
    return HeadBank.of_heads(dojo.head_shape(), heads)


@pytest.mark.parametrize("capacity", list(CAPACITIES))
@pytest.mark.parametrize("kind", list(KINDS))
def test_a_bank_grades_any_capacity_as_today(
    fixture: MetricFixture, kind: str, capacity: str
) -> None:
    fixture.context = dataclasses.replace(
        fixture.context, metric_heads=MetricHeadCapacities(CAPACITIES[capacity])
    )
    dojo = KINDS[kind](fixture)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
    cursor = drafter.training_cursor(dojo.drafter_view(), 1)
    feed: DrafterFeed[object, MetricDraft] = DrafterFeed(
        dojo.name, drafter, dojo.lesson_writer(ScopeNumbering()), HEAD_INDEX
    )
    feed.on_window(FeedWindow(1, {dojo.name: dojo.drafter_view()}))
    writer = dojo.lesson_writer(ScopeNumbering())
    shape = writer.head_shape
    step_shape = step_shape_of(
        parts, {shape.name: shape.budget(parts.limits.max_cards, writer.reads)}
    )
    target = StepInput.allocate(step_shape, CPU, pinned=False)
    bank, grader = _bank(dojo), grader_of(shape)

    # One step, drafted today's way and into the bank's lesson block
    planned = DojoStepPlanner(parts).planned(
        drafter, cursor, np.random.SeedSequence((SEED, 0))
    )
    builder = train_builder(parts.planner, target)
    feed.draw(dojo.name, builder, 10**6, np.random.SeedSequence((SEED, 0)))
    feed.advance(builder.finish(LEARNING_RATES))
    assert planned is not None

    # Today's loss and the bank's grading over the same rows
    rows = embeddings(BUDGET, seed=0)
    expected = dojo.task_loss(rows, dojo.device_task(planned.draft, COPIES))
    (expected_gradient,) = torch.autograd.grad(expected.value, rows)
    tallies = grader.grade(bank, target.lessons[shape.name], rows, target.batch)
    value = tallies.values[HEAD_INDEX]
    names = [name for name, _ in bank.shape.parameters if _is_task_layer(name)]
    gradient, *layer_gradients = torch.autograd.grad(
        value, [rows, *(bank.parameter_of(name) for name in names)]
    )

    torch.testing.assert_close(value, expected.value)
    torch.testing.assert_close(tallies.baselines[HEAD_INDEX], expected.baseline)
    torch.testing.assert_close(gradient, expected_gradient)
    # Every task-head layer's weights learn, and only the dojo's own row
    # (an option score's output bias is shift-invariant: no gradient)
    assert len(names) == 2 * (1 if capacity == "linear" else 4)
    for name, grad in zip(names, layer_gradients):
        assert bool(torch.isfinite(grad).all())
        if name.endswith(".weight"):
            assert bool(grad[HEAD_INDEX].abs().sum() > 0)
        assert not bool(grad[0].any()) and not bool(grad[2].any())


def _is_task_layer(name: str) -> bool:
    """Whether name is a parameter of the readout's (or the options')
    task head; the skip head is left out (a step may pick no skip)."""
    return name.startswith(("readout.mlp.", "readout.option_mlp."))
