"""Where a resident step's time goes, measured without a host sync in the
step (rule 1).

StepTimer splits each step's host time into phases with perf_counter, a
CPU clock read. On a CUDA device it also records two events per step on
the stream (start, end) from a ring preallocated once. Nothing is read
from the device until a window closes, at a log_every or round boundary,
where the trainer reads the device anyway.

A window's numbers, side by side:
- wall ms/step: what the run costs. A window runs from its first step's
  start until the device has finished its last step (the close waits for
  it), so device work still queued is charged to the window that issued
  it, and work between windows (TEST scoring, checkpoints, logging) is
  charged to none.
- host ms/step, by phase: time the Python thread spent in the step's
  calls. Mostly launch and Python overhead, but it also absorbs any
  blocking inside those calls: a full launch queue, or the allocator
  growing. The phases do not cover the trainer's bookkeeping between
  steps (the device sums, the schedule), so wall - host is not purely
  waiting.
- GPU stream ms/step: stream time from a step's start event to its end
  event. An upper bound on the device's busy time for the step: when the
  host is slow, the device idles inside the step and that counts too.
- backlog ms: how long the close waited for the device to finish the
  window's queued work. The signal that separates the two regimes: near
  0 means the device kept up with the host (the loop is host-bound:
  launch overhead or Python; fewer, larger kernels would help); large (a
  few steps' worth or more) means the device is behind (device-bound).
The first window of a run also holds one-off warm-up (kernel selection,
allocator growth); read the later ones.

timing.csv (one row per window) is this module's format: it writes it
(append_timing_row) next to the trainer's other CSVs.
"""

import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Mapping, Sequence

import torch

from src.training.common.recording.csv_table import append_csv_rows

TIMING_FILE = "timing.csv"


class StepPhase(StrEnum):
    """The parts of a step the host times separately."""

    DRAW = "draw"  # the batch draw
    FORWARD = "forward"  # X gather, head and loss
    BACKWARD = "backward"  # zero_grad, backward, clip
    OPTIMIZER = "optimizer"  # the optimizer step


@dataclass(frozen=True)
class DeviceTimes:
    """A window's CUDA-event readings, both or neither.

    stream_seconds: each step's start-to-end event time, summed.
    backlog_seconds: how long the window's close waited for the device
        (for merged windows, the largest single wait).
    """

    stream_seconds: float
    backlog_seconds: float


@dataclass(frozen=True)
class TimingWindow:
    """One closed window of steps.

    first_step: global steps before the window. steps, cards: steps run
    and batch rows they processed. wall_seconds: first step's start to the
    device finishing the last (see the module docstring).
    host_seconds_by_phase: host time per StepPhase, summed over steps.
    device: the CUDA readings; None off CUDA.
    """

    first_step: int
    steps: int
    cards: int
    wall_seconds: float
    host_seconds_by_phase: Mapping[StepPhase, float]
    device: DeviceTimes | None

    @property
    def cards_per_second(self) -> float:
        """Batch rows per wall second. Inputs: none. Output: float.
        Side effects: none. Exceptions: none."""
        return self.cards / self.wall_seconds if self.wall_seconds else 0.0

    @property
    def steps_per_minute(self) -> float:
        """Optimizer steps (backward passes) per wall minute.
        Inputs: none. Output: float. Side effects: none. Exceptions: none."""
        return 60.0 * self.steps / self.wall_seconds if self.wall_seconds else 0.0

    @property
    def wall_ms_per_step(self) -> float:
        """Inputs: none. Output: float. Side effects: none.
        Exceptions: none."""
        return _per_step_ms(self.wall_seconds, self.steps)

    @property
    def host_ms_by_phase(self) -> dict[StepPhase, float]:
        """Each phase's host time per step, in StepPhase order.
        Inputs: none. Output: dict. Side effects: none. Exceptions: none."""
        return {
            phase: _per_step_ms(self.host_seconds_by_phase[phase], self.steps)
            for phase in StepPhase
        }

    @property
    def host_ms_per_step(self) -> float:
        """All phases' host time per step. Inputs: none. Output: float.
        Side effects: none. Exceptions: none."""
        return sum(self.host_ms_by_phase.values())

    @property
    def gpu_stream_ms_per_step(self) -> float | None:
        """Stream time from a step's start event to its end event, per
        step: an upper bound on the device's busy time (idling inside a
        step counts). Inputs: none. Output: float, or None off CUDA.
        Side effects: none. Exceptions: none."""
        if self.device is None:
            return None
        return _per_step_ms(self.device.stream_seconds, self.steps)

    @property
    def backlog_ms(self) -> float | None:
        """How long the close waited for the device to finish the
        window's queued work: near 0 host-bound, a few steps' worth or
        more device-bound. Inputs: none. Output: float, or None off CUDA.
        Side effects: none. Exceptions: none."""
        if self.device is None:
            return None
        return 1000.0 * self.device.backlog_seconds

    def summary(self) -> str:
        """One log line. Inputs: none. Output: str. Side effects: none.
        Exceptions: none.

        Example:
            >>> window.summary()
            '96,000 cards/s, 11,250 steps/min; ms/step: wall 5.33, host 4.90
            (...), GPU stream 5.10; backlog 31.2 ms'
        """
        phases = ", ".join(
            f"{phase.value} {ms:.2f}" for phase, ms in self.host_ms_by_phase.items()
        )
        stream, backlog = self.gpu_stream_ms_per_step, self.backlog_ms
        stream_text = "n/a" if stream is None else f"{stream:.2f}"
        backlog_text = "n/a" if backlog is None else f"{backlog:.1f} ms"
        return (
            f"{self.cards_per_second:,.0f} cards/s, {self.steps_per_minute:,.0f} "
            f"steps/min; ms/step: wall {self.wall_ms_per_step:.2f}, host "
            f"{self.host_ms_per_step:.2f} ({phases}), GPU stream {stream_text}; "
            f"backlog {backlog_text}"
        )


class StepTimer:
    """Times steps into windows. One step: step_started(), phase_done()
    after each StepPhase, step_finished(cards); close_window() at a log or
    round boundary, before anything else there waits on the device (so the
    wait it measures is the window's own backlog)."""

    def __init__(self, device: torch.device, capacity: int) -> None:
        """Inputs: device (the training device; events only on CUDA),
            capacity (most steps a window can hold).
        Output: none.
        Side effects: allocates 2 x capacity CUDA events on a CUDA device.
        Exceptions: ValueError if capacity < 1."""
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self._capacity = capacity
        self._events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        if device.type == "cuda":
            self._events = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(capacity)
            ]
        self._reset(0)

    def step_started(self) -> None:
        """Start a step's clocks (and, for a window's first step, the
        window's). Inputs: none. Output: none.
        Side effects: records the step's start event (no sync).
        Exceptions: RuntimeError when the window already holds capacity
            steps (the caller missed a close_window)."""
        if self._steps >= self._capacity:
            raise RuntimeError(f"a timing window holds at most {self._capacity} steps")
        now = time.perf_counter()
        if self._steps == 0:
            self._started = now
        if self._events:
            self._events[self._steps][0].record()
        self._mark = now

    def phase_done(self, phase: StepPhase) -> None:
        """Charge the host time since the last mark to phase.
        Inputs: phase. Output: none. Side effects: none.
        Exceptions: none."""
        now = time.perf_counter()
        self._host[phase] += now - self._mark
        self._mark = now

    def step_finished(self, cards: int) -> None:
        """End a step. Inputs: cards (its batch rows). Output: none.
        Side effects: records the step's end event (no sync).
        Exceptions: none."""
        if self._events:
            self._events[self._steps][1].record()
        self._steps += 1
        self._cards += cards

    def close_window(self) -> TimingWindow | None:
        """Close the window and start the next.

        Inputs: none.
        Output: TimingWindow, or None when no step ran since the last
            close.
        Side effects: on CUDA, waits for the window's last end event (one
            sync, at a boundary) and reads each step's elapsed time;
            resets the window.
        Exceptions: none.
        """
        steps = self._steps
        if steps == 0:
            return None
        device: DeviceTimes | None = None
        if self._events:
            used = self._events[:steps]
            waited_from = time.perf_counter()
            used[-1][1].synchronize()
            backlog = time.perf_counter() - waited_from
            # elapsed_time is in milliseconds
            stream = sum(start.elapsed_time(end) for start, end in used) / 1000
            device = DeviceTimes(stream, backlog)
        result = TimingWindow(
            first_step=self._first_step,
            steps=steps,
            cards=self._cards,
            wall_seconds=time.perf_counter() - self._started,
            host_seconds_by_phase=dict(self._host),
            device=device,
        )
        self._reset(self._first_step + steps)
        return result

    def _reset(self, first_step: int) -> None:
        """Private helper - consumers are __init__ and close_window.
        Inputs: first_step. Output: none. Side effects: restarts the
        window's counters (its clock starts at its first step).
        Exceptions: none."""
        self._first_step = first_step
        self._steps = 0
        self._cards = 0
        self._host = {phase: 0.0 for phase in StepPhase}
        # Both clocks are set by the window's first step_started
        self._started = 0.0
        self._mark = 0.0


def merged_windows(windows: Sequence[TimingWindow]) -> TimingWindow:
    """Several consecutive windows as one (a round's summary): counts and
    times summed; the device's stream time summed and its backlog the
    largest window's (so it reads like one window's); device None if any
    window lacks it.

    Inputs: windows (non-empty, consecutive). Output: TimingWindow.
    Side effects: none. Exceptions: ValueError for no windows.

    Example:
        >>> merged_windows(round_windows).cards_per_second
        81234.5
    """
    if not windows:
        raise ValueError("no timing windows to merge")
    host = {
        phase: sum(window.host_seconds_by_phase[phase] for window in windows)
        for phase in StepPhase
    }
    devices = [window.device for window in windows]
    device: DeviceTimes | None = None
    if all(times is not None for times in devices):
        present = [times for times in devices if times is not None]
        device = DeviceTimes(
            sum(times.stream_seconds for times in present),
            max(times.backlog_seconds for times in present),
        )
    return TimingWindow(
        first_step=windows[0].first_step,
        steps=sum(window.steps for window in windows),
        cards=sum(window.cards for window in windows),
        wall_seconds=sum(window.wall_seconds for window in windows),
        host_seconds_by_phase=host,
        device=device,
    )


_TIMING_HEADER = (
    "round_index",
    "first_step",
    "steps",
    "wall_seconds",
    "cards_per_second",
    "steps_per_minute",
    "wall_ms_per_step",
    "host_ms_per_step",
    *(f"host_ms_{phase.value}" for phase in StepPhase),
    "gpu_stream_ms_per_step",
    "backlog_ms",
)


def append_timing_row(
    run_directory: Path, round_index: int, window: TimingWindow
) -> None:
    """Append one window to run_directory's timing.csv (header on first use).

    Inputs: run_directory, round_index (the window's round), window.
    Output: none. Side effects: appends to the file.
    Exceptions: OSError; ValueError for an existing file with another
        header.

    Example:
        >>> append_timing_row(run_directory, 0, window)
    """
    stream, backlog = window.gpu_stream_ms_per_step, window.backlog_ms
    row = [
        round_index,
        window.first_step,
        window.steps,
        f"{window.wall_seconds:.4f}",
        f"{window.cards_per_second:.1f}",
        f"{window.steps_per_minute:.1f}",
        f"{window.wall_ms_per_step:.4f}",
        f"{window.host_ms_per_step:.4f}",
        *(f"{ms:.4f}" for ms in window.host_ms_by_phase.values()),
        "" if stream is None else f"{stream:.4f}",
        "" if backlog is None else f"{backlog:.3f}",
    ]
    append_csv_rows(run_directory / TIMING_FILE, _TIMING_HEADER, [row])


def _per_step_ms(seconds: float, steps: int) -> float:
    """Private helper - consumers are TimingWindow. Inputs: seconds,
    steps. Output: milliseconds per step (0 for no steps).
    Side effects: none. Exceptions: none."""
    return 1000.0 * seconds / steps if steps else 0.0
