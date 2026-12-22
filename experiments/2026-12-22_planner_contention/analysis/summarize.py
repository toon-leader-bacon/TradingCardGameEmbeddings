"""Summarize 2026-12-22_planner_contention's runs into results/.

Reuses the parent experiment's summarizer (experiments/
2026-12-21_step_path_profile/analysis/summarize.py: the same medians over
steps 500+, probe windows excluded) on this experiment's runs, writing
arms.csv, kinds.csv, probes.csv, log_rates.csv and windows.csv, then adds:
    results/contention.csv  per arm x kind group (sync-free kinds, all):
                            switch interval, host_ms, wall_ms, plan_ms,
                            starved fraction, host gap to inline
    results/kind_gaps.csv   per arm x kind: host_ms and its gap to inline
    results/dummies.csv     step 2: per inline-runway arm (controls and
                            dummies), host_ms, wall_ms, its gap to the
                            mean of the two controls, and the dummy's
                            achieved duty from console.log
The sync-free group is one set for every arm: the kinds whose probes do
not grow in any step-1 arm. The inline arm's starved fraction is blank (it
counts every take by construction), and so is every step-2 arm's.

Usage (from the project root): python experiments/2026-12-22_planner_contention/analysis/summarize.py
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pandas as pd

E = Path("experiments/2026-12-22_planner_contention")
RUNS = Path("data/runs/2026-12-22_planner_contention")
RESULTS = E / "results"
STEP2 = ["inline_ctl", "dummy_spin", "dummy_copy", "inline_ctl2"]
ARMS = ["inline", "si0p5", "si0p5_rep", "si1", "si2", "si5", "si20", *STEP2]
_INLINE_RUNWAY = {"inline", *STEP2}
_INTERVAL = re.compile(r"switch interval ([\d.]+) s")
_DUTY = re.compile(
    r"dummy: (\d+) cycles, busy ([\d.]+) ms idle ([\d.]+) ms per cycle"
    r" \(duty ([\d.]+)\), copy ([\d.]+) GB/s"
)


def _parent() -> object:
    """The parent summarizer, pointed at this experiment."""
    path = Path("experiments/2026-12-21_step_path_profile/analysis/summarize.py")
    spec = importlib.util.spec_from_file_location("parent_summarize", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RUNS, module.RESULTS, module.ARMS = RUNS, RESULTS, ARMS
    return module


def _interval_ms(arm: str) -> float | None:
    """The switch interval the run logged (None: no planner thread)."""
    log = RUNS / arm / "run" / "run.log"
    if not log.exists():
        return None
    match = _INTERVAL.search(log.read_text(encoding="utf-8", errors="replace"))
    return float(match.group(1)) * 1e3 if match else None


def main() -> None:
    """Write the parent's tables, then contention.csv."""
    parent = _parent()
    parent.main()  # type: ignore[attr-defined]
    probes = pd.read_csv(RESULTS / "probes.csv")
    rates = pd.read_csv(RESULTS / "log_rates.csv")
    rows = []
    present = [arm for arm in ARMS if (RUNS / arm / "profile" / "steps.csv").exists()]
    step1 = probes[~probes.arm.isin(STEP2)]  # step 2 leaves step 1's kind set alone
    syncing = set(step1[step1.syncs].kind)
    free_kinds = set(probes.kind) - syncing
    for arm in present:
        s = parent._steps(arm)  # type: ignore[attr-defined]
        steady = s[s.steady]
        plans_path = RUNS / arm / "profile" / "plans.csv"
        plans = pd.read_csv(plans_path) if plans_path.exists() else None
        arm_rates = rates[rates.arm == arm]
        starved = (
            None if arm in _INLINE_RUNWAY
            else arm_rates.starved.sum() / max(arm_rates.taken.sum(), 1)
        )
        for group, part in (("sync_free", steady[steady.kind.isin(free_kinds)]),
                            ("all", steady)):
            rows.append({
                "arm": arm, "group": group, "interval_ms": _interval_ms(arm),
                "steps": len(part), "host_ms": part.host_ms.median(),
                "wall_ms": part.wall_ms.median(), "wait_ms": part.wait_ms.median(),
                "plan_ms": None if plans is None else plans.plan_ms.median(),
                "starved_frac": starved,
            })
    frame = pd.DataFrame(rows)
    inline = frame[frame.arm == "inline"].set_index("group").host_ms
    frame["host_gap_to_inline_ms"] = frame.host_ms - frame.group.map(inline)
    frame.round(3).to_csv(RESULTS / "contention.csv", index=False)
    kinds = pd.read_csv(RESULTS / "kinds.csv")[["arm", "kind", "host_ms", "steps"]]
    inline_kinds = kinds[kinds.arm == "inline"].set_index("kind").host_ms
    kinds["host_gap_to_inline_ms"] = kinds.host_ms - kinds.kind.map(inline_kinds)
    kinds.round(3).to_csv(RESULTS / "kind_gaps.csv", index=False)
    _write_dummies(frame[(frame.group == "all") & frame.arm.isin(STEP2)])


def _duty(arm: str) -> dict[str, float | None]:
    """The dummy's achieved duty cycle from its console.log (blank if none)."""
    log = RUNS / arm / "console.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    match = _DUTY.search(text)
    names = ("cycles", "busy_ms", "idle_ms", "duty", "copy_gbps")
    if match is None:
        return {name: None for name in names}
    return {name: float(value) for name, value in zip(names, match.groups())}


def _write_dummies(step2: pd.DataFrame) -> None:
    """results/dummies.csv: step-2 arms against the mean of the controls."""
    if step2.empty:
        return
    controls = step2[step2.arm.isin(["inline_ctl", "inline_ctl2"])].host_ms
    rows = [
        {
            "arm": row.arm, "host_ms": row.host_ms, "wall_ms": row.wall_ms,
            "host_gap_to_controls_ms": row.host_ms - controls.mean(),
            **_duty(row.arm),
        }
        for row in step2.itertuples()
    ]
    pd.DataFrame(rows).round(3).to_csv(RESULTS / "dummies.csv", index=False)


if __name__ == "__main__":
    main()
