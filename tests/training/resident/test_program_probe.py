"""The step program's VRAM probe step (program_probe.py): it leaves the
model, the banks and their optimizer as they were, so a probed run trains
as an unprobed one; it runs before any phase only; in graph mode it
captures without replaying."""

from pathlib import Path
from typing import Any, Mapping

import pytest
import torch

from src.training.resident.step_spec import ShareSettings, StepMode, StepSettings
from src.training.resident.vram_probe import measured_vram
from tests.dojos.resident.metric.metric_dojo_fakes import MetricFixture
from tests.training.resident.test_program_assembly import _assembled
from tests.training.resident.test_step_engines import DOJOS, _Run

MIXED = StepSettings(ShareSettings(draws_per_step=2))


def _cpu_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """state's tensors cloned to the host, nested mappings kept."""
    result: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.detach().to("cpu", copy=True)
        elif isinstance(value, Mapping):
            result[key] = _cpu_state(value)
        elif isinstance(value, (list, tuple)):
            # BankAdamW's moments are lists of its live views: clone them
            result[key] = [_cpu_state({"v": item})["v"] for item in value]
        else:
            result[key] = value
    return result


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _equal(mine, theirs) for mine, theirs in zip(left, right)
        )
    if isinstance(left, Mapping):
        return left.keys() == right.keys() and all(
            _equal(left[key], right[key]) for key in left
        )
    return bool(left == right)


class TestEager:
    def test_the_model_banks_and_optimizer_are_as_before(self, tmp_path: Path) -> None:
        fixture = MetricFixture(tmp_path)
        run = _Run(fixture, DOJOS, None)
        engine = _assembled(run, fixture, step=MIXED)
        run.model.eval()
        model = _cpu_state(run.model.state_dict())
        heads = _cpu_state(engine.head_state())
        flags = [p.requires_grad for p in run.model.parameters()]
        rng = torch.get_rng_state()

        engine.probe_step()

        assert _equal(model, _cpu_state(run.model.state_dict()))
        assert _equal(heads, _cpu_state(engine.head_state()))
        assert [p.requires_grad for p in run.model.parameters()] == flags
        assert not run.model.training
        assert torch.equal(torch.get_rng_state(), rng)
        assert all(p.grad is None for p in run.model.parameters())
        assert all(
            p.grad is None for bank in engine._parts.banks for p in bank.parameters()
        )

    def test_a_probed_run_trains_as_an_unprobed_one(self, tmp_path: Path) -> None:
        plain_fixture = MetricFixture(tmp_path / "plain")
        plain = _Run(plain_fixture, DOJOS, None)
        fixture = MetricFixture(tmp_path / "probed")
        probed = _Run(fixture, DOJOS, plain)
        plain_engine = _assembled(plain, plain_fixture, step=MIXED)
        engine = _assembled(probed, fixture, step=MIXED)

        engine.probe_step()
        expected = plain.trained(plain_engine)
        actual = probed.trained(engine)

        assert expected and [r.step for r in actual] == [r.step for r in expected]
        for mine, theirs in zip(actual, expected, strict=True):
            for name, loss in theirs.per_dojo_validation_loss.items():
                got = mine.per_dojo_validation_loss[name].loss
                assert got == pytest.approx(loss.loss, rel=1e-6, abs=1e-7), name

    def test_a_held_gradient_is_refused(self, tmp_path: Path) -> None:
        fixture = MetricFixture(tmp_path)
        run = _Run(fixture, DOJOS, None)
        engine = _assembled(run, fixture, step=MIXED)
        first = next(run.model.parameters())
        first.grad = torch.zeros_like(first)

        with pytest.raises(ValueError, match="every gradient None"):
            engine.probe_step()

    def test_the_probe_runs_before_any_phase_only(self, tmp_path: Path) -> None:
        fixture = MetricFixture(tmp_path)
        run = _Run(fixture, DOJOS, None)
        engine = _assembled(run, fixture, step=MIXED)
        run.model.requires_grad_(False)
        engine.open_phase(run.plan.phases[0], 0, None)

        with pytest.raises(RuntimeError, match="before any phase"):
            engine.probe_step()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
class TestGraph:
    def _engine(self, tmp_path: Path, mode: StepMode) -> tuple[_Run, Any]:
        fixture = MetricFixture(tmp_path, device=torch.device("cuda"))
        run = _Run(fixture, DOJOS, None)
        return run, _assembled(run, fixture, step=StepSettings(ShareSettings(), mode))

    def test_the_graph_probe_leaves_the_run_as_it_was(self, tmp_path: Path) -> None:
        run, engine = self._engine(tmp_path, StepMode.GRAPH)
        model = _cpu_state(run.model.state_dict())
        heads = _cpu_state(engine.head_state())

        reading = measured_vram(run.model, run.planning, 0, 0, engine.probe_step)

        assert reading.peak_reserved > 0
        assert _equal(model, _cpu_state(run.model.state_dict()))
        assert _equal(heads, _cpu_state(engine.head_state()))
        assert all(p.grad is None for p in run.model.parameters())

    def test_the_graph_probe_holds_more_than_the_eager_one(
        self, tmp_path: Path
    ) -> None:
        run, engine = self._engine(tmp_path / "graph", StepMode.GRAPH)
        graph = measured_vram(run.model, run.planning, 0, 0, engine.probe_step)
        run, engine = self._engine(tmp_path / "eager", StepMode.EAGER)
        eager = measured_vram(run.model, run.planning, 0, 0, engine.probe_step)

        # The graph's pool stays held under the scoring step
        assert graph.peak_reserved - graph.allocated_before >= (
            eager.peak_allocated - eager.allocated_before
        )
