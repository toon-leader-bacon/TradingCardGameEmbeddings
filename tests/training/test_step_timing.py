import time
from pathlib import Path
from typing import Iterator

import pytest
import torch

from src.training.resident_training.step_timing import (
    TIMING_FILE,
    DeviceTimes,
    StepPhase,
    StepTimer,
    TimingWindow,
    append_timing_row,
    merged_windows,
)

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _window(**overrides: object) -> TimingWindow:
    values: dict[str, object] = {
        "first_step": 10,
        "steps": 4,
        "cards": 400,
        "wall_seconds": 2.0,
        "host_seconds_by_phase": {phase: 0.25 for phase in StepPhase},
        "device": DeviceTimes(stream_seconds=1.5, backlog_seconds=0.03),
    }
    values.update(overrides)
    return TimingWindow(**values)  # type: ignore[arg-type]


def _timed_steps(timer: StepTimer, steps: int, cards: int) -> None:
    for _ in range(steps):
        timer.step_started()
        for phase in StepPhase:
            timer.phase_done(phase)
        timer.step_finished(cards)


@pytest.fixture
def sync_is_an_error() -> Iterator[None]:
    """Any implicit device sync (an .item(), a device-to-host copy) raises."""
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode("default")


class TestTimingWindow:
    def test_rates_and_per_step_times(self) -> None:
        window = _window()

        assert window.cards_per_second == 200.0
        assert window.steps_per_minute == 120.0
        assert window.wall_ms_per_step == 500.0
        assert window.host_ms_by_phase[StepPhase.DRAW] == 62.5
        assert window.host_ms_per_step == 250.0
        assert window.gpu_stream_ms_per_step == 375.0
        assert window.backlog_ms == pytest.approx(30.0)

    def test_no_device_reads_as_none(self) -> None:
        window = _window(device=None)

        assert window.gpu_stream_ms_per_step is None
        assert window.backlog_ms is None
        assert "GPU stream n/a" in window.summary()

    def test_merged_windows_sum(self) -> None:
        merged = merged_windows([_window(), _window(first_step=14, steps=2)])

        assert (merged.first_step, merged.steps, merged.cards) == (10, 6, 800)
        assert merged.wall_seconds == 4.0
        assert merged.host_seconds_by_phase[StepPhase.DRAW] == 0.5
        assert merged.device == DeviceTimes(3.0, pytest.approx(0.03))

    def test_merged_device_is_none_if_any_window_lacks_it(self) -> None:
        assert merged_windows([_window(), _window(device=None)]).device is None

    def test_merging_nothing_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no timing windows"):
            merged_windows([])


class TestStepTimer:
    def test_windows_count_steps_and_cards(self) -> None:
        timer = StepTimer(torch.device("cpu"), capacity=4)

        _timed_steps(timer, 3, cards=8)
        first = timer.close_window()
        _timed_steps(timer, 2, cards=8)
        second = timer.close_window()

        assert first is not None and second is not None
        assert (first.first_step, first.steps, first.cards) == (0, 3, 24)
        assert (second.first_step, second.steps) == (3, 2)
        assert first.device is None
        assert set(first.host_seconds_by_phase) == set(StepPhase)

    def test_time_between_windows_is_charged_to_none(self) -> None:
        timer = StepTimer(torch.device("cpu"), capacity=2)
        time.sleep(0.2)  # before the first window's first step
        _timed_steps(timer, 1, cards=1)
        timer.close_window()
        time.sleep(0.2)  # between windows: TEST scoring, checkpoints

        _timed_steps(timer, 1, cards=1)
        window = timer.close_window()

        assert window is not None
        assert window.wall_seconds < 0.1

    def test_an_empty_window_is_none(self) -> None:
        assert StepTimer(torch.device("cpu"), capacity=2).close_window() is None

    def test_a_full_window_refuses_another_step(self) -> None:
        timer = StepTimer(torch.device("cpu"), capacity=1)
        _timed_steps(timer, 1, cards=1)

        with pytest.raises(RuntimeError, match="at most 1 steps"):
            timer.step_started()

    @_CUDA
    def test_cuda_steps_record_without_a_sync(self, sync_is_an_error: None) -> None:
        timer = StepTimer(torch.device("cuda"), capacity=3)
        x = torch.randn(256, 256, device="cuda")

        for _ in range(3):
            timer.step_started()
            for phase in StepPhase:
                x = x @ x.T / 256
                timer.phase_done(phase)
            timer.step_finished(256)
        window = timer.close_window()

        assert window is not None and window.device is not None
        assert window.device.stream_seconds > 0
        assert window.device.backlog_seconds >= 0
        # The window ends when the device does: its wall covers the stream
        assert window.wall_seconds >= window.device.stream_seconds


def test_append_timing_row_writes_a_header_then_rows(tmp_path: Path) -> None:
    append_timing_row(tmp_path, 0, _window())
    append_timing_row(tmp_path, 1, _window(device=None))

    lines = (tmp_path / TIMING_FILE).read_text().splitlines()
    header = lines[0].split(",")
    assert header[:3] == ["round_index", "first_step", "steps"]
    assert "host_ms_backward" in header
    assert len(lines) == 3
    assert lines[1].split(",")[header.index("backlog_ms")] == "30.000"
    assert lines[2].split(",")[header.index("gpu_stream_ms_per_step")] == ""
