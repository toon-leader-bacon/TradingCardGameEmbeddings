"""Run the step path profile harness beside a dummy second thread
(experiment 2026-12-22_planner_contention, step 2).

Starts analysis/dummy_load.DummyLoad (spin: GIL only; copy: memory
bandwidth, GIL released; sort: core time in cache, GIL released; trickle:
copy at ~1.2 GB/s; none: control), then runs the parent
experiment's harness (experiments/2026-12-21_step_path_profile/analysis/
profile_run.py) with the remaining arguments, then prints the dummy's
achieved duty cycle (console.log). Meant for the inline runway
(--set run.planner_runway=0), so the dummy is the only second thread.
Nothing in src/ changes.

Usage (from the project root, ROCm venv):
    PYTHONPATH=. python experiments/2026-12-22_planner_contention/analysis/dummy_run.py \
        --dummy spin --work-ms 4.4 --idle-ms 1.9 <profile_run.py arguments...>
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

_HARNESS = Path("experiments/2026-12-21_step_path_profile/analysis/profile_run.py")
_LOAD = Path("experiments/2026-12-22_planner_contention/analysis/dummy_load.py")


def _module(name: str, path: Path) -> object:
    """Load a script as a module (registered, so dataclasses work)."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    """Start the dummy, run the harness, report the dummy's duty."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    kinds = ("none", "spin", "copy", "sort", "trickle")
    parser.add_argument("--dummy", choices=kinds, required=True)
    parser.add_argument("--work-ms", type=float, default=4.4)
    parser.add_argument("--idle-ms", type=float, default=1.9)
    ours, rest = parser.parse_known_args()

    load = None
    if ours.dummy != "none":
        dummy_load = _module("dummy_load", _LOAD)
        load = dummy_load.DummyLoad(ours.dummy, ours.work_ms, ours.idle_ms)  # type: ignore
        load.start()
    print(f"dummy {ours.dummy} work {ours.work_ms} ms idle {ours.idle_ms} ms", flush=True)

    harness = _module("profile_run", _HARNESS)
    sys.argv = [str(_HARNESS), *rest]
    try:
        return int(harness.main())  # type: ignore[attr-defined]
    finally:
        if load is not None:
            print(load.stop().summary(), flush=True)


if __name__ == "__main__":
    sys.exit(main())
