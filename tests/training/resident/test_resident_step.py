"""Tests for TrainingStep: a good step trains, a non-finite one changes
nothing (decided on the device), the order fills the budget, and the
loss is weighted over its floored baseline."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.dojos.resident.orders import DojoLoss, StepDraws
from src.training.loss_weighting import LossWeighting
from src.training.plan import FaultPolicy
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.order_composition import OrderRunner
from src.training.resident.resident_step import (
    StepOptimizers,
    TrainingStep,
    clear_gradients,
)
from src.training.resident.step_ledger import StepLedger
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.resident_fakes import (
    FakeDojo,
    chunked_model,
    composer,
    run_tables,
)

BUDGET = 6


def _draws() -> StepDraws:
    return StepDraws(np.random.default_rng(0), torch.Generator().manual_seed(0))


class _Setup:
    def __init__(
        self, tmp_path: Path, weighting: LossWeighting | None = None, **dojo: bool
    ) -> None:
        tables = run_tables(tmp_path)
        self.model = chunked_model(tables)
        self.dojo = FakeDojo("d", self.model.output_dim, **dojo)
        heads = HeadOptimizers()
        heads.register("d", self.dojo.head())
        heads.set_learning_rate(1e-2)
        encoder = torch.optim.AdamW(self.model.parameters(), lr=1e-2, fused=True)
        self.optimizers = StepOptimizers(encoder, heads)
        self.ledger = StepLedger(("d",), FaultPolicy(), CPU)
        self.step = TrainingStep(
            OrderRunner(self.model, composer(tables), BUDGET), weighting, _draws()
        )

    def weights(self) -> list[torch.Tensor]:
        head = self.dojo.head()
        assert head is not None
        modules = [self.model, head]
        return [p.detach().clone() for m in modules for p in m.parameters()]


def test_a_good_step_trains_the_model_and_head(tmp_path: Path) -> None:
    setup = _Setup(tmp_path)
    before = setup.weights()

    setup.step.take(setup.dojo, setup.optimizers, 1.0, setup.ledger, 0)

    after = setup.weights()
    assert any(not torch.equal(b, a) for b, a in zip(before, after))
    window = setup.ledger.log_window()
    assert window.steps == {"d": 1} and window.failed == {"d": 0}
    assert all(p.grad is None for p in setup.model.parameters())


def test_a_non_finite_step_changes_nothing_and_counts_a_failure(tmp_path: Path) -> None:
    setup = _Setup(tmp_path, non_finite=True)
    before = setup.weights()

    setup.step.take(setup.dojo, setup.optimizers, 1.0, setup.ledger, 0)

    assert all(torch.equal(b, a) for b, a in zip(before, setup.weights()))
    assert setup.ledger.log_window().failed == {"d": 1}
    # Fused AdamW also rolled its step count back
    encoder = setup.optimizers.encoder
    assert encoder is not None
    steps = [state["step"].item() for state in encoder.state.values()]
    assert steps and all(step == 0 for step in steps)


def test_an_order_off_the_budget_is_refused(tmp_path: Path) -> None:
    setup = _Setup(tmp_path)

    class Short(FakeDojo):
        def train_order(self, budget: int, draws: StepDraws):  # type: ignore[no-untyped-def]
            return super().train_order(budget - 1, draws)

    with pytest.raises(ValueError, match="fill the budget"):
        setup.step.take(Short("d", 4), setup.optimizers, 1.0, setup.ledger, 0)


class TestWeighting:
    LOSS = DojoLoss(torch.tensor(2.0), torch.tensor(0.01))

    def test_weighted_loss_divides_by_the_floored_baseline(
        self, tmp_path: Path
    ) -> None:
        setup = _Setup(tmp_path, LossWeighting({"d": 3.0}, baseline_floor=0.5))

        weighted = setup.step._weighted("d", self.LOSS)

        assert weighted.normalized.item() == pytest.approx(4.0)
        assert weighted.total.item() == pytest.approx(12.0)

    def test_without_weighting_the_raw_loss_trains(self, tmp_path: Path) -> None:
        setup = _Setup(tmp_path, None)

        weighted = setup.step._weighted("d", self.LOSS)

        assert weighted.total.item() == pytest.approx(2.0)
        assert weighted.normalized.item() == pytest.approx(2.0 / 0.05)


def test_clear_gradients_drops_every_gradient(tmp_path: Path) -> None:
    setup = _Setup(tmp_path)
    head = setup.dojo.head()
    assert head is not None
    for parameter in [*setup.model.parameters(), *head.parameters()]:
        parameter.grad = torch.ones_like(parameter)

    clear_gradients(setup.optimizers, ["d"])

    assert all(p.grad is None for p in [*setup.model.parameters(), *head.parameters()])


def test_a_budget_below_one_is_refused(tmp_path: Path) -> None:
    tables = run_tables(tmp_path)
    with pytest.raises(ValueError, match="budget"):
        OrderRunner(chunked_model(tables), composer(tables), 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_steps_never_read_the_device(tmp_path: Path) -> None:
    device = torch.device("cuda")
    tables = run_tables(tmp_path, device)
    model = chunked_model(tables)
    good = FakeDojo("good", model.output_dim, device=device)
    bad = FakeDojo("bad", model.output_dim, non_finite=True, device=device)
    heads = HeadOptimizers()
    for dojo in (good, bad):
        heads.register(dojo.name, dojo.head())
    heads.set_learning_rate(1e-2)
    encoder = torch.optim.AdamW(model.parameters(), lr=1e-2, fused=True)
    optimizers = StepOptimizers(encoder, heads)
    ledger = StepLedger(("good", "bad"), FaultPolicy(), device)
    draws = StepDraws(
        np.random.default_rng(0), torch.Generator(device=device).manual_seed(0)
    )
    step = TrainingStep(OrderRunner(model, composer(tables), BUDGET), None, draws)
    # A first step outside the guard: lazy optimizer state and kernels
    step.take(good, optimizers, 1.0, ledger, 0)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        for dojo in (good, bad, good):
            step.take(dojo, optimizers, 1.0, ledger, 0)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert ledger.log_window().failed == {"good": 0, "bad": 1}
