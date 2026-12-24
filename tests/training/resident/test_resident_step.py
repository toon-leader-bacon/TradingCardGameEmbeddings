"""Tests for TrainingStep: a good step trains, a non-finite one changes
nothing (decided on the device), and the loss is weighted over its
floored baseline. Steps are planned by the inline runway."""

from pathlib import Path
from typing import Any, Mapping, NamedTuple, cast

import pytest
import torch

from src.dojos.resident.dojo_loss import DojoLoss
from src.training.loss_weighting import LossWeighting
from src.training.plan import FaultPolicy
from src.training.resident.head_optimizers import HeadOptimizers
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.resident.dojo_planning import (
    PlannedRunner,
    PlannedStep,
    PlanningParts,
)
from src.training.resident.inline_runway import InlineRunway
from src.training.resident.threaded_runway import ThreadedRunway
from src.training.resident.resident_step import (
    PlannedTraining,
    StepOptimizers,
    TrainingStep,
    clear_gradients,
)
from src.training.resident.runway import Runway, RunwayStep, StepRequest
from src.training.resident.step_copies import (
    CopiedStep,
    SIDE_COPY_SETS,
    InlineStepCopies,
    SideStepCopies,
    StepCopies,
    bays_pinned_for,
    step_copies_for,
)
from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.training.resident.step_ledger import StepLedger
from src.utils.task_staging import DirectTaskCopier, task_staging_for
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.resident_fakes import (
    FakeDojo,
    FakeDraft,
    chunked_model,
    planning_of,
    run_tables,
    typed,
)

BUDGET = 6


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(0)


class _Steps:
    """A TrainingStep over dojos' planned steps: take requests each step
    of the runway first, as the trainer does."""

    def __init__(
        self,
        root: Path,
        tables: ChunkTables,
        model: ChunkedCardModel,
        dojos: Mapping[str, FakeDojo],
        weighting: LossWeighting | None,
        generator: torch.Generator,
    ) -> None:
        parts = planning_of(root, tables, typed(dojos), BUDGET)
        device = tables.device
        self.runway = InlineRunway(parts, typed(dojos), 0, bays_pinned_for(device))
        self.runway.send_views({n: d.drafter_view() for n, d in dojos.items()}, 0)
        staging = task_staging_for(device, parts.limits.max_cards, SIDE_COPY_SETS + 1)
        runner = PlannedRunner(model, parts.assembler, staging)
        copies = step_copies_for(parts.limits, parts.vector_mods, device)
        self.step = TrainingStep(
            weighting, generator, PlannedTraining(self.runway, copies, runner)
        )
        self._taken = 0

    def take(
        self,
        dojo: FakeDojo,
        optimizers: StepOptimizers,
        max_grad_norm: float,
        ledger: StepLedger,
    ) -> int:
        self.runway.request(StepRequest(0, self._taken, dojo.name, 0))
        self._taken += 1
        return self.step.take(dojo, optimizers, max_grad_norm, ledger, self._taken - 1)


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
        self.steps = _Steps(
            tmp_path, tables, self.model, {"d": self.dojo}, weighting, _generator()
        )
        self.step = self.steps.step

    def weights(self) -> list[torch.Tensor]:
        head = self.dojo.head()
        assert head is not None
        modules = [self.model, head]
        return [p.detach().clone() for m in modules for p in m.parameters()]


def test_a_good_step_trains_the_model_and_head(tmp_path: Path) -> None:
    setup = _Setup(tmp_path)
    before = setup.weights()

    setup.steps.take(setup.dojo, setup.optimizers, 1.0, setup.ledger)

    after = setup.weights()
    assert any(not torch.equal(b, a) for b, a in zip(before, after))
    window = setup.ledger.log_window()
    assert window.steps == {"d": 1} and window.failed == {"d": 0}
    assert all(p.grad is None for p in setup.model.parameters())
    # The planned step's fill is counted beside it
    assert window.fills["d"].steps == 1 and window.fills["d"].mean_cards > 0


class _CountedCopies:
    """Satisfies StepCopies over inner, counting copies and finishes."""

    def __init__(self, inner: StepCopies) -> None:
        self._inner = inner
        self.copies = self.finishes = 0

    def copied(self, bay: StepBuffers) -> CopiedStep:
        self.copies += 1
        return self._inner.copied(bay)

    def finished(self, copied: CopiedStep) -> None:
        self.finishes += 1
        self._inner.finished(copied)


def test_a_step_that_raises_releases_its_bay_and_finishes_its_set(
    tmp_path: Path,
) -> None:
    setup = _Setup(tmp_path, raising=True)
    planned = setup.step._planned
    counted = _CountedCopies(planned.copies)
    object.__setattr__(planned, "copies", counted)

    with pytest.raises(RuntimeError, match="a broken dojo"):
        setup.steps.take(setup.dojo, setup.optimizers, 1.0, setup.ledger)

    assert (counted.copies, counted.finishes) == (1, 1)
    # Released: the next step is taken, not refused as unreleased
    with pytest.raises(RuntimeError, match="a broken dojo"):
        setup.steps.take(setup.dojo, setup.optimizers, 1.0, setup.ledger)
    assert counted.finishes == 2


def test_a_non_finite_step_changes_nothing_and_counts_a_failure(tmp_path: Path) -> None:
    setup = _Setup(tmp_path, non_finite=True)
    before = setup.weights()

    setup.steps.take(setup.dojo, setup.optimizers, 1.0, setup.ledger)

    assert all(torch.equal(b, a) for b, a in zip(before, setup.weights()))
    assert setup.ledger.log_window().failed == {"d": 1}
    # Fused AdamW also rolled its step count back
    encoder = setup.optimizers.encoder
    assert encoder is not None
    steps = [state["step"].item() for state in encoder.state.values()]
    assert steps and all(step == 0 for step in steps)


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


class _GpuRun(NamedTuple):
    """A good and a non-finite dojo on the GPU, their optimizers and
    ledger, X and the planning parts over it."""

    tables: ChunkTables
    model: ChunkedCardModel
    dojos: dict[str, FakeDojo]
    optimizers: StepOptimizers
    ledger: StepLedger
    parts: PlanningParts
    generator: torch.Generator


def _gpu_run(tmp_path: Path) -> _GpuRun:
    device = torch.device("cuda")
    tables = run_tables(tmp_path, device)
    model = chunked_model(tables)
    dojos = {
        "good": FakeDojo("good", model.output_dim, device=device),
        "bad": FakeDojo("bad", model.output_dim, non_finite=True, device=device),
    }
    heads = HeadOptimizers()
    for dojo in dojos.values():
        heads.register(dojo.name, dojo.head())
    heads.set_learning_rate(1e-2)
    encoder = torch.optim.AdamW(model.parameters(), lr=1e-2, fused=True)
    return _GpuRun(
        tables,
        model,
        dojos,
        StepOptimizers(encoder, heads),
        StepLedger(("good", "bad"), FaultPolicy(), device),
        planning_of(tmp_path, tables, typed(dojos), BUDGET),
        torch.Generator(device=device).manual_seed(0),
    )


class _ReadyRunway:
    """Satisfies Runway over steps taken beforehand: ready(request) has
    the inline runway plan the step now; take hands it back."""

    def __init__(self, runway: InlineRunway) -> None:
        self._runway = runway
        self._taken: dict[int, RunwayStep] = {}

    def ready(self, request: StepRequest) -> RunwayStep:
        self._runway.request(request)
        self._taken[request.step] = self._runway.take(request.step)
        self._runway.release(request.step, None)
        return self._taken[request.step]

    def release(self, step: int, landed: Any) -> None:
        pass

    def request(self, request: StepRequest) -> None:
        raise AssertionError("steps are readied, never requested")

    def take(self, step: int) -> RunwayStep:
        return self._taken.pop(step)

    def send_views(self, views: Any, window: int) -> None:
        self._runway.send_views(views, window)


class _ReadyRunner(PlannedRunner):
    """A PlannedRunner whose steps were assembled and their tasks copied
    beforehand (ready): loss_of runs only the model and the dojo's loss,
    what follows the bay copy."""

    def __init__(self, model: ChunkedCardModel, parts: PlanningParts) -> None:
        super().__init__(
            model, parts.assembler, DirectTaskCopier(parts.assembler.device)
        )
        self._copier = DirectTaskCopier(parts.assembler.device)
        self._embed = model
        self._assembler_of = parts.assembler
        self._ready: dict[int, tuple[Any, Any]] = {}

    def ready(
        self, dojo: FakeDojo, planned: PlannedStep, generator: torch.Generator
    ) -> None:
        on_device = DeviceStep.copied_from(planned.step, self._assembler_of.device)
        batch = self._assembler_of.assembled(on_device, generator)
        draft = cast(FakeDraft, planned.draft)
        self._ready[id(draft)] = (batch, dojo.device_task(draft, self._copier))

    def loss_of(  # type: ignore[override]
        self,
        dojo: FakeDojo,
        step: DeviceStep,
        draft: object,
        generator: torch.Generator,
    ) -> DojoLoss:
        batch, task = self._ready.pop(id(draft))
        return dojo.task_loss(self._embed(batch.batch, batch.groups), task)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_a_step_reads_no_device_value_after_its_copy(tmp_path: Path) -> None:
    run = _gpu_run(tmp_path)
    inline = InlineRunway(run.parts, typed(run.dojos), 0, pinned=True)
    inline.send_views({n: d.drafter_view() for n, d in run.dojos.items()}, 0)
    runway = _ReadyRunway(inline)
    runner = _ReadyRunner(run.model, run.parts)
    parts = run.parts
    copies = SideStepCopies(parts.limits, parts.vector_mods, torch.device("cuda"))
    step = TrainingStep(None, run.generator, PlannedTraining(runway, copies, runner))

    def readied(dojo: FakeDojo, index: int) -> None:
        taken = runway.ready(StepRequest(0, index, dojo.name, 0))
        runner.ready(dojo, taken.planned, run.generator)
        torch.cuda.synchronize()

    # A first step outside the guard: lazy optimizer state and kernels
    good, bad = run.dojos["good"], run.dojos["bad"]
    readied(good, 0)
    step.take(good, run.optimizers, 1.0, run.ledger, 0)
    torch.cuda.synchronize()

    # Model, loss, backward, clip, optimizers and ledger: no device read
    for index, dojo in enumerate((good, bad, good), start=1):
        readied(dojo, index)
        torch.cuda.set_sync_debug_mode("error")
        try:
            step.take(dojo, run.optimizers, 1.0, run.ledger, index)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    assert run.ledger.log_window().failed == {"good": 0, "bad": 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype")
def test_steps_never_read_the_device(tmp_path: Path) -> None:
    run = _gpu_run(tmp_path)
    good, bad = run.dojos["good"], run.dojos["bad"]
    optimizers, ledger = run.optimizers, run.ledger
    steps = _Steps(tmp_path, run.tables, run.model, run.dojos, None, run.generator)
    # A first step outside the guard: lazy optimizer state and kernels
    steps.take(good, optimizers, 1.0, ledger)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        for dojo in (good, bad, good):
            steps.take(dojo, optimizers, 1.0, ledger)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert ledger.log_window().failed == {"good": 0, "bad": 1}


def _trained_on_gpu(root: Path, threaded: bool) -> list[torch.Tensor]:
    """The model's weights after four good steps on the GPU: planned
    ahead with side-stream copies (threaded), or inline with blocking
    copies."""
    run = _gpu_run(root)
    good = run.dojos["good"]
    parts = run.parts
    runway: Runway
    copies: StepCopies
    if threaded:
        runway = ThreadedRunway(parts, typed(run.dojos), 0, 2, pinned=True)
        copies = SideStepCopies(parts.limits, parts.vector_mods, torch.device("cuda"))
    else:
        runway = InlineRunway(parts, typed(run.dojos), 0)
        copies = InlineStepCopies(parts.limits, parts.vector_mods, torch.device("cuda"))
    runway.send_views({n: d.drafter_view() for n, d in run.dojos.items()}, 0)
    staging = task_staging_for(
        torch.device("cuda"), parts.limits.max_cards, SIDE_COPY_SETS + 1
    )
    runner = PlannedRunner(run.model, parts.assembler, staging)
    step = TrainingStep(None, run.generator, PlannedTraining(runway, copies, runner))
    try:
        # Threaded: every step requested ahead; inline: one at a time
        ahead = 4 if threaded else 1
        for index in range(ahead):
            runway.request(StepRequest(0, index, good.name, 0))
        for index in range(4):
            if index >= ahead:
                runway.request(StepRequest(0, index, good.name, 0))
            step.take(good, run.optimizers, 1.0, run.ledger, index)
    finally:
        runway.stop()
    assert run.ledger.log_window().failed == {"good": 0}
    return [p.detach().cpu() for p in run.model.parameters()]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_side_copies_train_like_blocking_copies(tmp_path: Path) -> None:
    ahead = _trained_on_gpu(tmp_path / "ahead", threaded=True)
    inline = _trained_on_gpu(tmp_path / "inline", threaded=False)

    assert all(torch.equal(a, b) for a, b in zip(ahead, inline))
