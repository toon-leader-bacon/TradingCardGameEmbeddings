"""step_profiles: events owned by their innermost range, own and total
tallies that never count twice, only the step's threads, the top entries
and the CSVs; and a real CPU profile read by range."""

import csv
from pathlib import Path

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from src.training.resident.step_profiles import (
    RANGES_CSV,
    STEPS_CSV,
    TOP_CSV,
    EventKind,
    KernelTime,
    RangeTally,
    StepProfile,
    TimedEvent,
    TopKind,
    formatted_ranges,
    step_profile_of,
    timed_events_of,
    write_step_profile,
)
from src.training.resident.step_ranges import (
    ROOT_LABEL,
    RangeLabel,
    StepRange,
    bank_range,
    step_range,
)

STEP_THREAD = 1
WORKER = 2
GRADE = RangeLabel(StepRange.GRADE)
BANK = RangeLabel(StepRange.GRADE, "bank_a")
BACKWARD = RangeLabel(StepRange.BACKWARD)


def _window(start: float, end: float) -> TimedEvent:
    return TimedEvent(
        "ProfilerStep#1", EventKind.STEP, None, STEP_THREAD, start, end, 0.0, ()
    )


def _range(label: RangeLabel, start: float, end: float) -> TimedEvent:
    return TimedEvent(
        label.text, EventKind.RANGE, label, STEP_THREAD, start, end, 0.0, ()
    )


def _op(
    at: float, kernel_us: float = 0.0, thread: int = STEP_THREAD, name: str = "aten::mm"
) -> TimedEvent:
    kernels = (KernelTime("gemm", kernel_us),) if kernel_us else ()
    return TimedEvent(name, EventKind.LEAF_OP, None, thread, at, at + 1.0, 1.0, kernels)


def _two_steps() -> list[TimedEvent]:
    """Two 1,000 us steps: grade 100-600 (bank_a 200-400 inside it),
    backward 700-900; ops in each place, a worker's op in backward, a
    background thread's op in grade."""
    result: list[TimedEvent] = []
    for offset in (0.0, 1000.0):
        result += [
            _window(offset, offset + 1000.0),
            _range(GRADE, offset + 100.0, offset + 600.0),
            _range(BANK, offset + 200.0, offset + 400.0),
            _range(BACKWARD, offset + 700.0, offset + 900.0),
            _op(offset + 50.0),  # the step, outside every range
            _op(offset + 150.0, kernel_us=10.0),  # grade's own
            _op(offset + 250.0, kernel_us=30.0),  # bank_a's
            _op(offset + 300.0, kernel_us=30.0),  # bank_a's
            _op(offset + 750.0, thread=WORKER, kernel_us=5.0),  # autograd's worker
            _op(offset + 160.0, thread=3),  # a background thread: not the step's
        ]
    return result


def _row(profile: StepProfile, label: RangeLabel) -> RangeTally:
    return next(row for row in profile.ranges if row.label == label)


def test_events_belong_to_their_innermost_range() -> None:
    profile = step_profile_of(_two_steps())

    assert profile.steps == 2
    assert profile.ranges[0].label == ROOT_LABEL
    bank = _row(profile, BANK)
    assert bank.calls == 1.0
    assert bank.own.leaf_ops == 2.0
    assert bank.own.kernels == 2.0
    assert bank.own.device_ms == pytest.approx(0.06)
    grade = _row(profile, GRADE)
    assert grade.own.leaf_ops == 1.0
    assert grade.total.leaf_ops == 3.0
    assert grade.total.device_ms == pytest.approx(0.07)
    assert _row(profile, BACKWARD).own.leaf_ops == 1.0


def test_host_time_is_never_counted_twice() -> None:
    profile = step_profile_of(_two_steps())

    root, grade = _row(profile, ROOT_LABEL), _row(profile, GRADE)
    assert root.total.host_ms == pytest.approx(1.0)
    # 1,000 us less grade's 500 and backward's 200
    assert root.own.host_ms == pytest.approx(0.3)
    assert grade.total.host_ms == pytest.approx(0.5)
    assert grade.own.host_ms == pytest.approx(0.3)
    assert root.total.leaf_ops == 5.0
    assert sum(row.own.leaf_ops for row in profile.ranges) == root.total.leaf_ops


def test_each_step_sums_its_counted_events() -> None:
    profile = step_profile_of(_two_steps())

    assert [t.leaf_ops for t in profile.per_step] == [5.0, 5.0]
    assert [t.host_ms for t in profile.per_step] == [1.0, 1.0]
    assert profile.per_step[0].device_ms == pytest.approx(0.075)


def test_top_entries_are_each_ranges_heaviest() -> None:
    profile = step_profile_of(_two_steps())

    kernels = [e for e in profile.top if e.label == BANK and e.kind is TopKind.KERNEL]
    assert [(e.name, e.count, e.ms) for e in kernels] == [("gemm", 2.0, 0.06)]
    ops = [e for e in profile.top if e.label == BANK and e.kind is TopKind.OP]
    assert [(e.name, e.count) for e in ops] == [("aten::mm", 2.0)]


def test_a_profile_without_a_step_window_is_refused() -> None:
    with pytest.raises(ValueError, match="no step window"):
        step_profile_of([_op(1.0)])


def test_the_csvs_hold_a_row_per_range_entry_and_step(tmp_path: Path) -> None:
    profile = step_profile_of(_two_steps())
    write_step_profile(profile, tmp_path)

    def rows(name: str) -> list[dict[str, str]]:
        with open(tmp_path / name, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    ranges = rows(RANGES_CSV)
    assert [r["range"] for r in ranges][0] == "step"
    assert {r["range"] for r in ranges} == {
        "step",
        GRADE.text,
        BANK.text,
        BACKWARD.text,
    }
    assert float(ranges[0]["total_leaf_ops"]) == 5.0
    assert len(rows(TOP_CSV)) == len(profile.top)
    assert len(rows(STEPS_CSV)) == 2
    assert "bank_a" in formatted_ranges(profile)


def test_a_real_cpu_profile_reads_by_range() -> None:
    torch.manual_seed(0)
    weight = torch.randn(4, 4, requires_grad=True)
    with profile(
        activities=[ProfilerActivity.CPU],
        schedule=torch.profiler.schedule(wait=0, warmup=1, active=2, repeat=1),
    ) as profiler:
        for _ in range(3):
            with step_range(StepRange.GRADE):
                with bank_range("bank_a"):
                    loss = (torch.randn(2, 4) @ weight).square().sum()
            with step_range(StepRange.BACKWARD):
                loss.backward()
            profiler.step()

    result = step_profile_of(timed_events_of(profiler.events()))

    assert result.steps == 2
    assert _row(result, BANK).own.leaf_ops >= 2.0
    assert _row(result, BACKWARD).own.leaf_ops >= 1.0
    assert _row(result, ROOT_LABEL).own.kernels == 0.0
