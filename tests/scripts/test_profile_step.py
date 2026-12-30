"""scripts/profile_step.py: the command line, the window ProfiledEngine
counts and stops at, and a mixed program run profiled through the
trainer on CPU, read back by range."""

from pathlib import Path
from typing import Any, Mapping

import pytest
import torch

from scripts.profile_step import (
    ProfileComplete,
    ProfiledEngine,
    ProfileWindow,
    parse_command_line,
    profiler_for,
)
from src.training.resident.resident_trainer import ResidentTrainer
from src.training.resident.step_profiles import step_profile_of, timed_events_of
from src.training.resident.step_ranges import ROOT_LABEL, RangeLabel, StepRange
from src.training.resident.step_spec import ShareSettings, StepSettings
from tests.dojos.resident.metric.metric_dojo_fakes import MetricFixture
from tests.training.resident.test_program_assembly import _assembled
from tests.training.resident.test_step_engines import DOJOS, SETTINGS, _Run


def test_the_command_line_has_a_default_window() -> None:
    result = parse_command_line(["run.yaml", "--set", "seed=1"])
    assert result.window == ProfileWindow(10, 5)
    assert result.overrides == ("seed=1",)
    assert result.out is None


@pytest.mark.parametrize("flags", [["--steps", "0"], ["--warmup", "-1"]])
def test_an_empty_window_is_refused(flags: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_command_line(["run.yaml", *flags])


class _Inner:
    """A StepEngine's take only: each result in turn."""

    def __init__(self, results: list[Mapping[str, int]]) -> None:
        self.results = results

    def take(self, *args: Any) -> Mapping[str, int]:
        return self.results.pop(0)


class _Profiler:
    def __init__(self) -> None:
        self.steps = 0
        self.stops = 0

    def step(self) -> None:
        self.steps += 1

    def stop(self) -> None:
        self.stops += 1


def test_the_engine_stops_after_the_windows_taken_steps() -> None:
    window = ProfileWindow(warmup=1, steps=1)
    results: list[Mapping[str, int]] = [{"a": 1}, {}, {"a": 1}, {"a": 1}]
    profiler = _Profiler()
    engine = ProfiledEngine(_Inner(results), profiler, window)  # type: ignore[arg-type]

    # One empty step does not count: the third step taken ends the window
    for _ in range(3):
        engine.take(None, 0, None, None)  # type: ignore[arg-type]
    with pytest.raises(ProfileComplete):
        engine.take(None, 0, None, None)  # type: ignore[arg-type]
    assert profiler.steps == window.taken
    engine.stop_profiler()
    assert profiler.stops == 1


def test_a_mixed_run_is_profiled_by_range(tmp_path: Path) -> None:
    torch.manual_seed(0)
    fixture = MetricFixture(tmp_path)
    run = _Run(fixture, DOJOS, None)
    shares = ShareSettings(draws_per_step=8, serve_limit=0, lesson_slack=1.0)
    inner = _assembled(run, fixture, step=StepSettings(shares))
    window = ProfileWindow(warmup=1, steps=2)
    trace = tmp_path / "trace.json"
    profiler = profiler_for(torch.device("cpu"), window, trace)
    engine = ProfiledEngine(inner, profiler, window)

    profiler.start()
    with pytest.raises(ProfileComplete):
        ResidentTrainer(run.plan, run.parts(engine), SETTINGS, None, []).run()
    engine.stop_profiler()
    result = step_profile_of(timed_events_of(profiler.events()))

    assert trace.exists()
    assert result.steps == window.steps
    labels = {row.label for row in result.ranges}
    fixed = {RangeLabel(part) for part in StepRange}
    assert fixed <= labels
    banks = {label for label in labels if label.bank is not None}
    # A mixed step grades the banks with lessons in it: two dojos, two shapes
    assert {label.bank for label in banks} <= {b.shape.name for b in inner._parts.banks}
    assert banks
    root = next(row for row in result.ranges if row.label == ROOT_LABEL)
    assert root.total.leaf_ops == sum(row.own.leaf_ops for row in result.ranges)
