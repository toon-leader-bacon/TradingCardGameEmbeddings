"""The metric reductions at fixed shapes give what a boolean-mask pick of
the real rows (the earlier, syncing form) gave."""

import math

import pytest
import torch
from torch import Tensor

from src.dojos.resident.metric.head_capacity import MlpCapacity
from src.dojos.resident.metric.metric_reductions import (
    OptionInputs,
    OptionsReduction,
    PoolingKind,
    UnitPool,
)
from src.dojos.resident.metric.metric_task import LabelTensors, MetricTask
from src.dojos.resident.metric.readouts import OptionChoiceReadout
from src.schema.splits import Split


def _task(units: list[int], unit_examples: list[int], roles: list[int]) -> MetricTask:
    """A MetricTask over the given row units, unit examples and roles."""
    examples = max(unit_examples) + 1
    return MetricTask(
        Split.TRAIN,
        torch.tensor(units),
        torch.tensor(unit_examples),
        torch.tensor(roles),
        None,
        torch.arange(examples),
    )


def _masked_pool(pool: UnitPool, embeddings: Tensor, task: MetricTask) -> Tensor:
    """The reference: pool only the real rows, picked by a boolean mask."""
    real = task.units >= 0
    rows, owners = embeddings[real], task.units[real]
    units, dim = task.unit_count, embeddings.shape[1]
    counts = torch.zeros(units).index_add_(0, owners, torch.ones(len(owners)))
    if pool.query is None:
        weights = 1.0 / counts.clamp(min=1.0)[owners]
    else:
        scores = rows @ pool.query / math.sqrt(dim)
        weights = torch.zeros(len(owners))
        for unit in range(units):
            mine = owners == unit
            if mine.any():
                weights[mine] = torch.softmax(scores[mine], dim=0)
    pooled = torch.zeros(units, dim).index_add_(0, owners, rows * weights[:, None])
    return torch.where(counts[:, None] > 0, pooled, pool.empty.expand(units, dim))


# Rows 0-1 unit 0, row 2 unit 2, rows 3-4 padding; unit 1 has no rows
_UNITS = [0, 0, 2, -1, -1]


@pytest.mark.parametrize("pooling", [PoolingKind.MEAN, PoolingKind.ATTENTION])
def test_padding_rows_never_reach_a_unit(pooling: PoolingKind) -> None:
    torch.manual_seed(0)
    pool = UnitPool(4, pooling)
    embeddings = torch.randn(5, 4)
    task = _task(_UNITS, [0, 1, 2], [0, 0, 0])

    pooled = pool(embeddings, task)

    assert torch.allclose(pooled, _masked_pool(pool, embeddings, task), atol=1e-6)
    assert torch.equal(pooled[1], pool.empty.detach())


def test_padding_rows_get_no_gradient() -> None:
    torch.manual_seed(0)
    pool = UnitPool(4, PoolingKind.ATTENTION)
    embeddings = torch.randn(5, 4, requires_grad=True)
    # A padding row that is not finite must not poison the real rows
    with torch.no_grad():
        embeddings[4] = float("inf")
    task = _task(_UNITS, [0, 1, 2], [0, 0, 0])

    pool(embeddings, task).sum().backward()

    assert embeddings.grad is not None
    assert torch.all(embeddings.grad[3:] == 0)
    assert torch.isfinite(embeddings.grad).all()
    assert pool.query is not None and pool.query.grad is not None
    assert torch.isfinite(pool.query.grad).all()


def test_options_meet_their_own_examples_context() -> None:
    torch.manual_seed(0)
    reduction = OptionsReduction(3, PoolingKind.MEAN, has_context=True, can_skip=True)
    # Example 0: options 0-1, context 2; example 1: option 3, context 4
    task = _task([0, 1, 2, 2, 3, 4, -1], [0, 0, 0, 1, 1], [0, 0, 1, 0, 1])
    embeddings = torch.randn(7, 3)

    inputs = reduction(embeddings, task)

    pooled = reduction.pool(embeddings, task)
    contexts = pooled[torch.tensor([2, 4])]
    assert torch.equal(inputs.is_option, torch.tensor([True, True, False, True, False]))
    assert torch.allclose(inputs.skips, contexts)
    expected_option_3 = torch.cat([pooled[3], contexts[1], pooled[3] * contexts[1]])
    assert torch.allclose(inputs.unit_features[3], expected_option_3)
    assert inputs.unit_features.shape == (5, 9)


def test_without_a_context_every_unit_is_an_option() -> None:
    torch.manual_seed(0)
    reduction = OptionsReduction(3, PoolingKind.MEAN, has_context=False, can_skip=True)
    task = _task([0, 1, 2, -1], [0, 0, 1], [0, 0, 0])

    inputs = reduction(torch.randn(4, 3), task)

    assert bool(inputs.is_option.all())
    assert inputs.skips.shape == (2, 3)


def test_a_bf16_unit_past_256_rows_is_still_a_mean() -> None:
    pool = UnitPool(2, PoolingKind.MEAN)
    rows = 300
    embeddings = torch.randn(rows, 2)
    task = _task([0] * rows, [0], [0])

    pooled = pool(embeddings.to(torch.bfloat16), task)

    expected = embeddings.to(torch.bfloat16).float().mean(dim=0)
    assert torch.allclose(pooled[0].float(), expected, atol=2e-2)


def test_an_attention_context_reaches_its_options() -> None:
    torch.manual_seed(0)
    reduction = OptionsReduction(
        3, PoolingKind.ATTENTION, has_context=True, can_skip=False
    )
    task = _task([0, 0, 1, 2, 2], [0, 0, 0], [0, 0, 1])
    embeddings = torch.randn(5, 3)

    inputs = reduction(embeddings, task)

    pooled = reduction.pool(embeddings, task)
    assert torch.allclose(inputs.skips[0], pooled[2])
    assert torch.allclose(inputs.unit_features[0, 3:6], pooled[2])


def test_context_units_get_no_gradient_from_the_option_logits() -> None:
    torch.manual_seed(0)
    readout = OptionChoiceReadout(2, 2, MlpCapacity(3), can_skip=False)
    units = torch.tensor([[0.1, 0.2], [0.3, -0.1], [1e4, -1e4]], requires_grad=True)
    inputs = OptionInputs(
        units,
        torch.tensor([0, 0, 0]),
        torch.tensor([True, True, False]),
        torch.zeros(1, 2),
    )

    readout.loss(inputs, LabelTensors(torch.tensor([1]), None)).value.backward()

    assert units.grad is not None
    assert torch.all(units.grad[2] == 0)
    assert torch.isfinite(units.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_option_path_never_syncs_on_the_gpu() -> None:
    device = torch.device("cuda")
    task = MetricTask(
        Split.TRAIN,
        torch.tensor([0, 1, 2, 2, 3, 4, -1], device=device),
        torch.tensor([0, 0, 0, 1, 1], device=device),
        torch.tensor([0, 0, 1, 0, 1], device=device),
        None,
        torch.arange(2, device=device),
    )
    labels = LabelTensors(torch.tensor([1, 1], device=device), None)
    for pooling in PoolingKind:
        reduction = OptionsReduction(8, pooling, True, True).to(device)
        readout = OptionChoiceReadout(
            reduction.option_size, reduction.skip_size, MlpCapacity(16), True
        ).to(device)
        embeddings = torch.randn(7, 8, device=device, requires_grad=True)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            readout.loss(reduction(embeddings, task), labels).value.backward()
        finally:
            torch.cuda.set_sync_debug_mode("default")
