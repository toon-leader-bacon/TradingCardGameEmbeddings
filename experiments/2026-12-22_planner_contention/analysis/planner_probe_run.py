"""Run the step path profile harness with step 3's probes (experiment
2026-12-22_planner_contention): the planner's GIL share and memory per plan.

Options, before the harness's own arguments:
    --planner-only  TrainingStep.take only takes the planned step and hands
                    its bay straight back (no copy, no forward, no
                    optimizer), so the planner thread plans flat out with
                    the training thread waiting, GIL released, in
                    Runway.take. Use with the threaded runway.
    --gil           runs analysis/gil_probe.GilSampler for the whole run
                    (after measuring its on-time share alone for 3 s first)
                    and writes <probe-out>/gil.csv (late_ms and woke_s,
                    time.perf_counter, per wake), <probe-out>/takes.csv
                    (each TrainingStep.take's start, time.perf_counter, so
                    the samples can be cut to steady steps) and a summary
                    line to console.log (whole run).
    --mem           tracemalloc on; per plan (ThreadedRunway._outcome_of),
                    <probe-out>/plan_mem.csv: phase, step, dojo, peak_bytes
                    (traced bytes at the plan's peak over its start),
                    kept_bytes (at its end over its start), bay_bytes (the
                    bay's buffers, written per plan) and draft_bytes (the
                    arrays in the plan's draft).
    --probe-out DIR where the probe files go.
Then runs the parent experiment's harness (experiments/2026-12-21_
step_path_profile/analysis/profile_run.py) with the remaining arguments.
Nothing in src/ changes.

Usage (from the project root, ROCm venv):
    PYTHONPATH=. python experiments/2026-12-22_planner_contention/analysis/planner_probe_run.py \
        --planner-only --gil --probe-out <dir> <profile_run.py arguments...>
"""

from __future__ import annotations

import argparse
import csv
import functools
import importlib.util
import sys
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HARNESS = Path("experiments/2026-12-21_step_path_profile/analysis/profile_run.py")
_GIL = Path("experiments/2026-12-22_planner_contention/analysis/gil_probe.py")
_MAX_DEPTH = 6


def _module(name: str, path: Path) -> Any:
    """Load a script as a module (registered, so dataclasses work)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _array_bytes(root: object) -> int:
    """Bytes of every numpy array and torch tensor reachable from root
    (dataclass fields, attributes, sequences, mappings; each object once;
    an explicit stack, at most _MAX_DEPTH deep)."""
    result = 0
    seen: set[int] = set()
    stack: list[tuple[object, int]] = [(root, 0)]
    while stack:
        obj, depth = stack.pop()
        if id(obj) in seen or depth > _MAX_DEPTH:
            continue
        seen.add(id(obj))
        if isinstance(obj, np.ndarray):
            result += obj.nbytes
        elif isinstance(obj, torch.Tensor):
            result += obj.numel() * obj.element_size()
        elif isinstance(obj, (list, tuple)):
            stack.extend((item, depth + 1) for item in obj)
        elif isinstance(obj, dict):
            stack.extend((item, depth + 1) for item in obj.values())
        elif hasattr(obj, "__dict__") and not isinstance(obj, type):
            stack.extend((item, depth + 1) for item in vars(obj).values())
        elif hasattr(obj, "__slots__"):
            for name in getattr(obj, "__slots__", ()):
                if hasattr(obj, name):
                    stack.append((getattr(obj, name), depth + 1))
    return result


def _planner_only() -> None:
    """TrainingStep.take: take the plan, release the bay at once."""
    from src.training.resident import resident_step

    def take(self: Any, dojo: Any, optimizers: Any, max_grad_norm: float,
             ledger: Any, step: int) -> int:
        taken = self._planned.runway.take(step)
        self._planned.runway.release(step, None)
        return int(taken.planned.fill.examples_kept)

    resident_step.TrainingStep.take = take  # type: ignore[method-assign]


def _time_takes(starts: list[float]) -> None:
    """TrainingStep.take (as it is now): note each call's start."""
    from src.training.resident import resident_step

    original = resident_step.TrainingStep.take

    @functools.wraps(original)
    def take(self: Any, *args: Any, **kwargs: Any) -> Any:
        starts.append(time.perf_counter())
        return original(self, *args, **kwargs)

    resident_step.TrainingStep.take = take  # type: ignore[method-assign]


def _trace_plans(rows: list[tuple[Any, ...]], lock: threading.Lock) -> None:
    """ThreadedRunway._outcome_of: traced memory and array bytes per plan."""
    from src.training.resident import threaded_runway

    original = threaded_runway.ThreadedRunway._outcome_of

    @functools.wraps(original)
    def outcome_of(self: Any, request: Any, bay: Any) -> Any:
        start, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        outcome = original(self, request, bay)
        end, peak = tracemalloc.get_traced_memory()
        planned = getattr(outcome, "planned", None)
        bay_bytes = _array_bytes(planned.step) if planned is not None else 0
        draft_bytes = _array_bytes(planned.draft) if planned is not None else 0
        with lock:
            rows.append((request.phase_index, request.step, request.dojo,
                         peak - start, end - start, bay_bytes, draft_bytes))
        return outcome

    threaded_runway.ThreadedRunway._outcome_of = outcome_of  # type: ignore[method-assign]


def main() -> int:
    """Install the probes asked for, run the harness, write the probe files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--planner-only", action="store_true")
    parser.add_argument("--gil", action="store_true")
    parser.add_argument("--mem", action="store_true")
    parser.add_argument("--probe-out", type=Path, required=True)
    ours, rest = parser.parse_known_args()
    ours.probe_out.mkdir(parents=True, exist_ok=True)

    # The probes (before the harness, so its wrappers wrap these)
    if ours.planner_only:
        _planner_only()
    mem_rows: list[tuple[Any, ...]] = []
    if ours.mem:
        tracemalloc.start()
        _trace_plans(mem_rows, threading.Lock())
    sampler, alone = None, float("nan")
    take_starts: list[float] = []
    if ours.gil:
        _time_takes(take_starts)
        gil = _module("gil_probe", _GIL)
        alone = gil.alone_on_time()
        sampler = gil.GilSampler()
        sampler.start()
    print(f"probes: planner_only={ours.planner_only} gil={ours.gil} mem={ours.mem}"
          f" alone_on_time={alone:.3f}", flush=True)

    harness = _module("profile_run", _HARNESS)
    sys.argv = [str(_HARNESS), *rest]
    started = time.perf_counter()
    try:
        return int(harness.main())
    finally:
        print(f"probe run {time.perf_counter() - started:.1f} s", flush=True)
        if sampler is not None:
            samples = sampler.stop()
            with (ours.probe_out / "gil.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["late_ms", "woke_s", "alone_on_time"])
                writer.writerows(
                    (round(s, 4), round(t, 6), round(alone, 4))
                    for s, t in zip(samples, sampler.woke_s)
                )
            with (ours.probe_out / "takes.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["start_s"])
                writer.writerows((round(t, 6),) for t in take_starts)
            print(gil.held_summary(samples, alone), flush=True)
        if ours.mem:
            with (ours.probe_out / "plan_mem.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["phase", "step", "dojo", "peak_bytes", "kept_bytes",
                                 "bay_bytes", "draft_bytes"])
                writer.writerows(mem_rows)


if __name__ == "__main__":
    sys.exit(main())
