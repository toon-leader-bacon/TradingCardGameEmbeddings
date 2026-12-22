"""Run the step path profile harness with the planner's switch interval set
(experiment 2026-12-22_planner_contention).

Sets src.training.resident.threaded_runway.PLANNER_SWITCH_INTERVAL_S, which
the threaded runway passes to sys.setswitchinterval when its planner thread
starts (and logs, so run.log records the interval that ran), then runs the
parent experiment's harness (experiments/2026-12-21_step_path_profile/
analysis/profile_run.py) with the remaining arguments. Nothing in src/
changes.

Usage (from the project root, ROCm venv):
    PYTHONPATH=. python experiments/2026-12-22_planner_contention/analysis/contention_run.py \
        --switch-interval-ms 0.5 <profile_run.py arguments...>
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

_HARNESS = Path("experiments/2026-12-21_step_path_profile/analysis/profile_run.py")


def main() -> int:
    """Set the interval, then hand the rest of argv to the harness."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--switch-interval-ms", type=float, required=True)
    ours, rest = parser.parse_known_args()

    from src.training.resident import threaded_runway

    threaded_runway.PLANNER_SWITCH_INTERVAL_S = ours.switch_interval_ms / 1e3
    print(f"switch interval set to {ours.switch_interval_ms} ms", flush=True)

    spec = importlib.util.spec_from_file_location("profile_run", _HARNESS)
    assert spec is not None and spec.loader is not None
    harness = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = harness  # dataclasses look their module up
    spec.loader.exec_module(harness)
    sys.argv = [str(_HARNESS), *rest]
    return int(harness.main())


if __name__ == "__main__":
    sys.exit(main())
