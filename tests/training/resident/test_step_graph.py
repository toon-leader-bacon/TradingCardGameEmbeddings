"""Graph mode (plans/archive/step_program.md, build step 5b): a held step learns
nothing; StepGraph's refusals and broken state; on a GPU, graph steps
equal eager ones bitwise (deterministic algorithms) through the trainer.
"""

from pathlib import Path
from typing import Any, Iterator

import pytest
import torch

from src.training.resident.program_assembly import program_engine_of
from src.training.resident.resident_trainer import ResidentTrainer
from src.training.resident.step_graph import (
    CaptureFault,
    EagerRunner,
    StepGraph,
    _GraphState,
)
from src.training.resident.step_program import StepProgram
from src.training.resident.step_spec import (
    ComposerSettings,
    DojoOrderSettings,
    ShareSettings,
    StepMode,
    StepSettings,
)
from tests.dojos.resident.metric.metric_dojo_fakes import MetricFixture, card_dojo
from tests.training.resident.resident_fakes import one_dojo_parts
from tests.training.resident.step_program_fakes import (
    ProgramUnderTest,
    bank_of,
    chunked_model,
)
from tests.training.resident.test_step_engines import DOJOS, SETTINGS, _Run

BUDGET = 64
GPU = torch.device("cuda")


def _program(tmp_path: Path) -> ProgramUnderTest:
    fixture = MetricFixture(tmp_path)
    dojo = card_dojo(fixture)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    model = chunked_model(parts.assembler.tables)
    return ProgramUnderTest(parts, dojo, model, bank_of(dojo))


def _state(program: StepProgram) -> list[torch.Tensor]:
    """Every weight and optimizer tensor the step could move."""
    result = [p.detach().clone() for p in program._model.parameters()]
    result += [p.detach().clone() for p in program._banks.parameters()]
    encoder = program._learning.encoder
    assert encoder is not None
    for state in encoder.state.values():
        result += [t.detach().clone() for t in state.values()]
    bank_state = program.bank_optimizer().state_dict()
    result += _tensors_of(bank_state)
    return result


def _tensors_of(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value.detach().clone()]
    if isinstance(value, dict):
        return [t for item in value.values() for t in _tensors_of(item)]
    if isinstance(value, (list, tuple)):
        return [t for item in value for t in _tensors_of(item)]
    return []


class TestHeld:
    def test_a_held_step_moves_no_weight_and_no_optimizer_state(
        self, tmp_path: Path
    ) -> None:
        under = _program(tmp_path)
        under.step(0)  # the optimizers' state exists
        before = _state(under.program)

        under.program.run(under.target, None, held=True)

        after = _state(under.program)
        assert len(after) == len(before)
        for mine, theirs in zip(after, before, strict=True):
            torch.testing.assert_close(mine, theirs, rtol=0, atol=0)
        assert bool(under.program.tallies().failed)

    def test_make_capturable_marks_every_encoder_group(self, tmp_path: Path) -> None:
        under = _program(tmp_path)
        under.program.make_capturable()
        encoder = under.program._learning.encoder
        assert encoder is not None
        assert all(group["capturable"] for group in encoder.param_groups)


class TestRunners:
    def test_the_eager_runner_runs_the_lessons_banks(self, tmp_path: Path) -> None:
        under = _program(tmp_path)
        under.step(0)
        EagerRunner(under.program, under.target).run({under.dojo.name})
        assert bool(under.program.tallies().counted.any())

    def test_a_graph_needs_a_gpu_and_a_warm_up(self, tmp_path: Path) -> None:
        under = _program(tmp_path)
        with pytest.raises(ValueError, match="GPU only"):
            StepGraph(under.program, under.target)
        with pytest.raises(ValueError, match="at least once"):
            StepGraph(under.program, under.target, warmups=0)

    def test_a_failed_capture_breaks_the_graph(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        under = _program(tmp_path)
        graph = StepGraph.__new__(StepGraph)
        graph._program, graph._inputs, graph._warmups = under.program, under.target, 1
        graph._graph, graph._state = None, _GraphState.FRESH

        def failing(self: StepGraph) -> None:
            raise RuntimeError("hipStreamEndCapture")

        monkeypatch.setattr(StepGraph, "_warm_up", failing)
        with pytest.raises(CaptureFault, match="failed") as raised:
            graph.run(set())
        assert isinstance(raised.value.__cause__, RuntimeError)
        with pytest.raises(CaptureFault, match="broken"):
            graph.run(set())
        graph.release()
        with pytest.raises(CaptureFault, match="released"):
            graph.run(set())


@pytest.fixture
def deterministic() -> Iterator[None]:
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(False)


MIXED = ShareSettings(draws_per_step=4, serve_limit=8)


def _trained(
    tmp_path: Path,
    mode: StepMode,
    heads_from: Any = None,
    composer: ComposerSettings = MIXED,
) -> _Run:
    fixture = MetricFixture(tmp_path, GPU)
    run = _Run(fixture, DOJOS, heads_from)
    run.model.to(GPU)
    step = StepSettings(composer, mode)
    engine = program_engine_of(
        run.plan,
        run.model,
        run.dojos,
        run.planning,
        fixture.context.card_snapshots,
        step,
    )
    run.initial = [  # type: ignore[attr-defined]
        p.detach().clone() for p in run.model.parameters()
    ]
    trainer = ResidentTrainer(
        run.plan, run.parts(engine), SETTINGS, None, [run.reports]
    )
    trainer.run()
    run.engine = engine  # type: ignore[attr-defined]
    return run


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize(
    "composer",
    # one_dojo: scoring steps share the training set between replays
    [MIXED, DojoOrderSettings()],
    ids=["mixed", "one_dojo"],
)
def test_graph_steps_equal_eager_steps_bitwise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deterministic: None,
    composer: ComposerSettings,
) -> None:
    # Eager grading every bank: the graph's fixed shape, the same kernels
    def every_bank(self: EagerRunner, lessons: Any) -> None:
        self._program.run(self._inputs, None)

    graph = _trained(tmp_path / "graph", StepMode.GRAPH, None, composer)
    as_run = _trained(tmp_path / "as_run", StepMode.EAGER, graph, composer)
    monkeypatch.setattr(EagerRunner, "run", every_bank)
    eager = _trained(tmp_path / "eager", StepMode.EAGER, graph, composer)

    # The steps trained (skipped steps would leave the encoder where it was)
    assert any(
        not torch.equal(p, q) for p, q in zip(graph.model.parameters(), graph.initial)
    )
    # Grading the empty banks too changes nothing beyond float noise
    for mine, theirs in zip(
        graph.model.parameters(), as_run.model.parameters(), strict=True
    ):
        torch.testing.assert_close(mine, theirs, rtol=1e-5, atol=1e-6)

    assert [r.step for r in graph.reports.rounds] == [
        r.step for r in eager.reports.rounds
    ]
    for mine, theirs in zip(
        graph.model.parameters(), eager.model.parameters(), strict=True
    ):
        torch.testing.assert_close(mine, theirs, rtol=0, atol=0)
    banks = graph.engine.head_state()["banks"]
    for key, value in eager.engine.head_state()["banks"].items():
        torch.testing.assert_close(banks[key], value, rtol=0, atol=0)
    for mine_r, theirs_r in zip(
        graph.reports.rounds, eager.reports.rounds, strict=True
    ):
        for name, loss in theirs_r.per_dojo_validation_loss.items():
            assert mine_r.per_dojo_validation_loss[name].loss == loss.loss, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_warm_up_leaves_both_generators_where_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _trained(tmp_path, StepMode.EAGER)
    engine = run.engine  # type: ignore[attr-defined]
    encoder = torch.optim.AdamW(run.model.parameters(), fused=True)
    engine.open_phase(run.plan.phases[0], 0, encoder)
    program = engine._open().program
    graph = StepGraph(program, engine._parts.feeder.device_set)
    ran = StepProgram.run

    # Each run draws from both, as vector edits and dropout do
    def drawing(self: StepProgram, *args: Any, **kwargs: Any) -> None:
        torch.rand(1, device=GPU, generator=self.generator)
        torch.rand(1, device=GPU)
        ran(self, *args, **kwargs)

    monkeypatch.setattr(StepProgram, "run", drawing)
    program.generator.manual_seed(5)
    torch.cuda.manual_seed(5)
    edits, dropout = program.generator.get_state(), torch.cuda.get_rng_state(GPU)

    graph._warm_up()

    assert torch.equal(program.generator.get_state(), edits)
    assert torch.equal(torch.cuda.get_rng_state(GPU), dropout)
