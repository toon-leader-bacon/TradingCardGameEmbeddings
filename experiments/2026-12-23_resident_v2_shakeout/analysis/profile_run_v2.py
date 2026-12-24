"""Profile one resident run's step path: 2026-12-21_step_path_profile's
profiler, copied into 2026-12-23_resident_v2_shakeout on 2026-12-24 with
two changes (the parent's copy is left as it ran):

- Finer timers inside the step: task_loss_ms (the dojo's task_loss),
  backward_ms, clip_ms (clip_grad_norm_), optim_ms (the optimizer step).
- A self-correcting probe. The parent calibrated torch.cuda._sleep once,
  and in s1_sync_audit the sleep measured ~5 ms of the 30 ms asked (the
  GPU's clock had changed). Now each probe reads the last finished
  probe's measured span and rescales the cycles toward sleep_ms.

Wraps the step path's methods with host timers and CUDA events, then runs
scripts/run_resident_training.py in this process. Nothing in src/ changes:
the wrappers are installed on the classes before the run starts.

Per training step (TrainingStep.take, the training thread), steps.csv:
    n, phase_step, dojo, t_start_s     order, the phase's step, dojo, start
    take_ms        TrainingStep.take wall time
    wait_ms        inside Runway.take (waiting for the planner; with the
                   inline runway this is the planning itself)
    copy_host_ms   StepCopies.copied (enqueueing the bay's copy)
    loss_of_ms     PlannedRunner.loss_of (assembly + forward + task + loss)
    assemble_ms    PlannedAssembler.assembled
    task_ms        the dojo's device_task (the task's host-to-device copy)
    cpu_ms         time.thread_time delta (coarse on Windows: sum only)
    probe          1 if a GPU sleep was queued before this step
    gpu_behind     1 if the step's start event had not completed when the
                   host finished the step (the GPU was behind the host)
    gpu_ms         compute-stream event span over the step
    copy_gpu_ms    side-stream event span over DeviceStep.copy_from
    sleep_gpu_ms   event span over the probe's GPU sleep (0 when no probe)
Per planned step (ThreadedRunway._outcome_of, the planner thread), plans.csv:
    phase, step, dojo, plan_ms, plan_cpu_ms

Usage (from the project root, ROCm venv):
    PYTHONPATH=. python experiments/2026-12-21_step_path_profile/analysis/profile_run.py \
        <config.yaml> --out <dir> [--bare] [--probe-every 50] [--sleep-ms 30] \
        [--pin-tasks] [--set key=value ...]
--bare installs no wrapper (the instrumentation-overhead control).
--sync-debug turns on torch.cuda.set_sync_debug_mode("warn") inside each
training step and prints each distinct synchronizing call's stack once.
--pin-tasks makes src.utils.device_copy.to_device pin each task tensor
before its non-blocking copy (the what-if for pinned task buffers: a
pageable non-blocking copy waits for the GPU on this stack).
"""

from __future__ import annotations

import argparse
import csv
import functools
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

_STEP_COLUMNS = [
    "n", "phase_step", "dojo", "t_start_s", "take_ms", "wait_ms", "copy_host_ms",
    "loss_of_ms", "assemble_ms", "task_ms", "cpu_ms", "probe", "gpu_behind",
    "gpu_ms", "copy_gpu_ms", "sleep_gpu_ms",
    "task_loss_ms", "backward_ms", "clip_ms", "optim_ms",
    "model_ms", "normalization_ms", "reader_ms", "head_ms", "context_ms", "stage_wait_ms",
]
_PLAN_COLUMNS = ["phase", "step", "dojo", "plan_ms", "plan_cpu_ms"]


@dataclass
class _StepRecord:
    """One training step's timings; events resolved after the run."""

    n: int
    phase_step: int
    dojo: str
    t_start_s: float
    probe: bool
    start: torch.cuda.Event
    end: torch.cuda.Event
    take_ms: float = 0.0
    wait_ms: float = 0.0
    copy_host_ms: float = 0.0
    loss_of_ms: float = 0.0
    assemble_ms: float = 0.0
    task_ms: float = 0.0
    cpu_ms: float = 0.0
    task_loss_ms: float = 0.0
    backward_ms: float = 0.0
    clip_ms: float = 0.0
    optim_ms: float = 0.0
    model_ms: float = 0.0
    normalization_ms: float = 0.0
    reader_ms: float = 0.0
    head_ms: float = 0.0
    context_ms: float = 0.0
    stage_wait_ms: float = 0.0
    gpu_behind: bool = False
    sleep_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
    copy_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list)


class _Profile:
    """The records and the training thread's current step."""

    def __init__(self, probe_every: int, sleep_ms: float) -> None:
        self.steps: list[_StepRecord] = []
        self.plans: list[tuple[int, int, str, float, float]] = []
        self.current: _StepRecord | None = None
        self.origin = time.perf_counter()
        self.probe_every = probe_every
        self.sleep_ms = sleep_ms
        self._cycles_per_ms: float | None = None
        self._last_sleep: tuple[torch.cuda.Event, torch.cuda.Event, int] | None = None
        self.lock = threading.Lock()
        self.sync_debug = False

    def sleep_gpu(self) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        """Queue a GPU spin of about sleep_ms on the current stream; its events."""
        if self._cycles_per_ms is None:
            self._cycles_per_ms = _calibrated_cycles_per_ms()
        # Rescale from the last probe once it has run (query: no wait)
        if self._last_sleep is not None and self._last_sleep[1].query():
            start, end, cycles = self._last_sleep
            measured = start.elapsed_time(end)
            if measured > 0.1:
                self._cycles_per_ms = cycles / measured
        cycles = int(self._cycles_per_ms * self.sleep_ms)
        before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        before.record()
        torch.cuda._sleep(cycles)
        after.record()
        self._last_sleep = (before, after, cycles)
        return before, after


def _calibrated_cycles_per_ms() -> float:
    """Cycles of torch.cuda._sleep per millisecond on this GPU."""
    cycles = 10_000_000
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    torch.cuda._sleep(cycles)
    end.record()
    end.synchronize()
    return cycles / start.elapsed_time(end)


def _timed_into(attribute: str, profile: _Profile) -> Callable[[Callable], Callable]:
    """A decorator adding the call's wall ms to the current step's attribute."""

    def decorate(method: Callable) -> Callable:
        @functools.wraps(method)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            record = profile.current
            if record is None or threading.current_thread() is not threading.main_thread():
                return method(*args, **kwargs)
            started = time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                elapsed = (time.perf_counter() - started) * 1e3
                setattr(record, attribute, getattr(record, attribute) + elapsed)

        return wrapper

    return decorate


def _install(profile: _Profile) -> None:
    """Wrap the step path's methods (classes patched in place)."""
    from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
    from src.dojos.resident.metric.metric_dojo import MetricDojo
    from src.training.resident import inline_runway, resident_step, threaded_runway
    from src.training.resident.dojo_planning import PlannedRunner
    from src.training.resident.step_copies import InlineStepCopies, SideStepCopies
    from src.utils.chunk_mods.device_step import DeviceStep
    from src.utils.chunk_mods.planned_assembly import PlannedAssembler

    # The training step: events around it, its wall and thread time
    original_take = resident_step.TrainingStep.take

    @functools.wraps(original_take)
    def take(self: Any, dojo: Any, optimizers: Any, max_grad_norm: float,
             ledger: Any, step: int) -> int:
        n = len(profile.steps)
        probe = profile.probe_every > 0 and n > 0 and n % profile.probe_every == 0
        sleep_events = profile.sleep_gpu() if probe else None
        record = _StepRecord(
            n, step, dojo.name, time.perf_counter() - profile.origin, probe,
            torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True),
        )
        record.sleep_events = sleep_events
        record.start.record()
        profile.current = record
        if profile.sync_debug:
            if n == 0:
                _print_sync_stacks()  # after the run's logging took warnings over
            torch.cuda.set_sync_debug_mode("warn")
        cpu_before = time.thread_time()
        started = time.perf_counter()
        try:
            return original_take(self, dojo, optimizers, max_grad_norm, ledger, step)
        finally:
            if profile.sync_debug:
                torch.cuda.set_sync_debug_mode("default")
            record.take_ms = (time.perf_counter() - started) * 1e3
            record.cpu_ms = (time.thread_time() - cpu_before) * 1e3
            record.end.record()
            record.gpu_behind = not record.start.query()
            profile.current = None
            profile.steps.append(record)

    resident_step.TrainingStep.take = take  # type: ignore[method-assign]

    # Waiting for (or, inline, making) the plan
    for runway in (threaded_runway.ThreadedRunway, inline_runway.InlineRunway):
        runway.take = _timed_into("wait_ms", profile)(runway.take)  # type: ignore[method-assign]

    # Copy enqueue, assembly, the whole loss, the task copy
    for copies in (SideStepCopies, InlineStepCopies):
        copies.copied = _timed_into("copy_host_ms", profile)(copies.copied)  # type: ignore[method-assign]
    PlannedRunner.loss_of = _timed_into("loss_of_ms", profile)(PlannedRunner.loss_of)  # type: ignore[method-assign]
    PlannedAssembler.assembled = _timed_into("assemble_ms", profile)(  # type: ignore[method-assign]
        PlannedAssembler.assembled
    )
    for dojo_class in (ContrastiveDojo, MetricDojo):
        dojo_class.device_task = _timed_into("task_ms", profile)(dojo_class.device_task)  # type: ignore[method-assign]
        dojo_class.task_loss = _timed_into("task_loss_ms", profile)(dojo_class.task_loss)  # type: ignore[method-assign]

    # Backward, clipping and the optimizer step (resident_step reads each
    # by attribute at call time, so patching the attribute is enough)
    torch.Tensor.backward = _timed_into("backward_ms", profile)(torch.Tensor.backward)  # type: ignore[method-assign]
    torch.nn.utils.clip_grad_norm_ = _timed_into("clip_ms", profile)(torch.nn.utils.clip_grad_norm_)
    resident_step._step_unless_failed = _timed_into("optim_ms", profile)(resident_step._step_unless_failed)

    # The model's stages and the task staging ring's wait (added 2026-12-24
    # after s2_probe put the probe's whole sleep inside loss_of)
    from src.encoder_model.chunked import chunk_readers, context_stages, key_normalization
    from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
    from src.utils.task_staging import PinnedTaskStager

    ChunkedCardModel.forward = _timed_into("model_ms", profile)(ChunkedCardModel.forward)  # type: ignore[method-assign]
    key_normalization.KeyNormalization.forward = _timed_into("normalization_ms", profile)(  # type: ignore[method-assign]
        key_normalization.KeyNormalization.forward
    )
    for reader in (chunk_readers.MeanChunkReader, chunk_readers.QueryChunkReader):
        reader.forward = _timed_into("reader_ms", profile)(reader.forward)  # type: ignore[method-assign]
    for stage in (context_stages.NoContext, context_stages.GroupAttention):
        stage.forward = _timed_into("context_ms", profile)(stage.forward)  # type: ignore[method-assign]
    PinnedTaskStager._next_slot = _timed_into("stage_wait_ms", profile)(PinnedTaskStager._next_slot)  # type: ignore[method-assign]

    # The bay copy on whichever stream copies it
    original_copy_from = DeviceStep.copy_from

    @functools.wraps(original_copy_from)
    def copy_from(self: Any, bay: Any, non_blocking: bool) -> None:
        record = profile.current
        if record is None:
            return original_copy_from(self, bay, non_blocking)
        before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        before.record()
        original_copy_from(self, bay, non_blocking)
        after.record()
        record.copy_events.append((before, after))

    DeviceStep.copy_from = copy_from  # type: ignore[method-assign]

    # The planner thread's planning, per request
    original_outcome = threaded_runway.ThreadedRunway._outcome_of

    @functools.wraps(original_outcome)
    def outcome_of(self: Any, request: Any, bay: Any) -> Any:
        cpu_before = time.thread_time()
        started = time.perf_counter()
        try:
            return original_outcome(self, request, bay)
        finally:
            wall = (time.perf_counter() - started) * 1e3
            cpu = (time.thread_time() - cpu_before) * 1e3
            with profile.lock:
                profile.plans.append(
                    (request.phase_index, request.step, request.dojo, wall, cpu)
                )

    threaded_runway.ThreadedRunway._outcome_of = outcome_of  # type: ignore[method-assign]


def _write(profile: _Profile, out: Path) -> None:
    """Resolve the events and write steps.csv and plans.csv."""
    torch.cuda.synchronize()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "steps.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(_STEP_COLUMNS)
        for r in profile.steps:
            copy_gpu = sum(a.elapsed_time(b) for a, b in r.copy_events)
            slept = r.sleep_events[0].elapsed_time(r.sleep_events[1]) if r.sleep_events else 0.0
            writer.writerow([
                r.n, r.phase_step, r.dojo, f"{r.t_start_s:.6f}", f"{r.take_ms:.4f}",
                f"{r.wait_ms:.4f}", f"{r.copy_host_ms:.4f}", f"{r.loss_of_ms:.4f}",
                f"{r.assemble_ms:.4f}", f"{r.task_ms:.4f}", f"{r.cpu_ms:.4f}",
                int(r.probe), int(r.gpu_behind), f"{r.start.elapsed_time(r.end):.4f}",
                f"{copy_gpu:.4f}", f"{slept:.4f}", f"{r.task_loss_ms:.4f}",
                f"{r.backward_ms:.4f}", f"{r.clip_ms:.4f}", f"{r.optim_ms:.4f}",
                f"{r.model_ms:.4f}", f"{r.normalization_ms:.4f}", f"{r.reader_ms:.4f}",
                f"{max(r.model_ms - r.normalization_ms - r.reader_ms - r.context_ms, 0.0):.4f}",
                f"{r.context_ms:.4f}", f"{r.stage_wait_ms:.4f}",
            ])
    with open(out / "plans.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(_PLAN_COLUMNS)
        for phase, step, dojo, wall, cpu in profile.plans:
            writer.writerow([phase, step, dojo, f"{wall:.4f}", f"{cpu:.4f}"])


def _pin_task_copies() -> None:
    """to_device pins its tensor first, in every module that imported it."""
    import src.dojos.resident.contrastive.odd_one_out_style  # noqa: F401
    import src.dojos.resident.contrastive.pooled_units_style  # noqa: F401
    import src.dojos.resident.contrastive.single_card_style  # noqa: F401
    import src.dojos.resident.metric.metric_dojo  # noqa: F401
    import src.utils.device_copy as device_copy

    original = device_copy.to_device

    def to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        if device.type == "cuda" and tensor.device.type == "cpu" and not tensor.is_pinned():
            tensor = tensor.pin_memory()
        return original(tensor, device)

    patched = []
    for name, module in list(sys.modules.items()):
        if name.startswith("src.") and getattr(module, "to_device", None) is original:
            module.to_device = to_device  # type: ignore[attr-defined]
            patched.append(name)
    print(f"pin-tasks: to_device patched in {len(patched)} modules: {sorted(patched)}", flush=True)


def _print_sync_stacks() -> None:
    """Print each distinct synchronizing call's stack once (warnings hook)."""
    import traceback
    import warnings

    seen: set[str] = set()
    shown = warnings.showwarning

    def showwarning(message: Any, category: Any, filename: str, lineno: int,
                    file: Any = None, line: Any = None) -> None:
        if "synchroniz" not in str(message):
            shown(message, category, filename, lineno, file, line)
            return
        stack = "".join(
            f for f in traceback.format_stack()[:-2] if "TradingCardGameEmbeddings" in f
        )
        if stack not in seen:
            seen.add(stack)
            print(f"SYNC: {message}\n{stack}", flush=True)

    warnings.showwarning = showwarning
    warnings.simplefilter("always")


def main() -> int:
    """Parse this script's arguments, install the wrappers, run the trainer."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bare", action="store_true")
    parser.add_argument("--probe-every", type=int, default=50)
    parser.add_argument("--sleep-ms", type=float, default=30.0)
    parser.add_argument("--pin-tasks", action="store_true")
    parser.add_argument("--sync-debug", action="store_true")
    ours, rest = parser.parse_known_args()

    from scripts import run_resident_training

    profile = _Profile(ours.probe_every, ours.sleep_ms)
    if not ours.bare:
        _install(profile)
    if ours.pin_tasks:
        _pin_task_copies()
    if ours.sync_debug:
        profile.sync_debug = True
    sys.argv = ["scripts/run_resident_training.py", ours.config, *rest]
    try:
        return run_resident_training.main()
    finally:
        if not ours.bare:
            _write(profile, ours.out)


if __name__ == "__main__":
    raise SystemExit(main())
