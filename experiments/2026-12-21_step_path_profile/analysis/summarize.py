"""Summarize the step path profile's runs into results/.

Reads data/runs/2026-12-21_step_path_profile/<arm>/profile/{steps,plans}.csv
and <arm>/run/run.log for every arm present; writes:
    results/arms.csv      one row per arm: medians of the step's parts
    results/kinds.csv     one row per arm x dojo kind
    results/probes.csv    one row per arm x dojo kind: probe steps (clean
                          GPU time; sync detector: host growth vs sleep)
    results/log_rates.csv the trainer's own s/step and starved counts
    results/windows.csv   per arm: median ms/step of 500-step log windows

Usage (from the project root): python experiments/2026-12-21_step_path_profile/analysis/summarize.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

RUNS = Path("data/runs/2026-12-21_step_path_profile")
RESULTS = Path("experiments/2026-12-21_step_path_profile/results")
ARMS = [
    "base_b1024", "base_b1024_rep", "bare_b1024", "inline_b1024", "pinned_b1024",
    "pinned_inline_b1024", "pinned_b512", "pinned_b2048",
]
SKIP_STEPS = 500  # the lr warm-up and the allocator's first steps
AFTER_PROBE = 4  # the probe step and the three after it
_LOG_LINE = re.compile(
    r"^(\S+?T\S+?)\s.*\[resident\] (\d+) steps, ([\d.]+) s/step; planner starved (\d+) of (\d+), ([\d.]+) plans ready"
)


def _steps(arm: str) -> pd.DataFrame:
    """The arm's steps with derived parts; wall from consecutive starts."""
    s = pd.read_csv(RUNS / arm / "profile" / "steps.csv")
    s["kind"] = s.dojo.str.split(".").str[0]
    s["wall_ms"] = s.t_start_s.diff().shift(-1) * 1e3
    s["host_ms"] = s.take_ms - s.wait_ms
    s["fwd_loss_ms"] = s.loss_of_ms - s.assemble_ms - s.task_ms
    s["bwd_opt_ms"] = s.take_ms - s.wait_ms - s.copy_host_ms - s.loss_of_ms
    near_probe = s.probe.rolling(AFTER_PROBE, min_periods=1).max().astype(bool)
    s["steady"] = (s.n >= SKIP_STEPS) & ~near_probe
    # A probe is clean when the GPU was still behind (in the sleep or the
    # step) when the host finished the step: no idle inside its span
    s["clean_probe"] = (s.probe == 1) & (s.n >= SKIP_STEPS) & (s.gpu_behind == 1)
    return s


SYNC_GROWTH_MS = 1.0  # a kind whose probe steps' host time grows more syncs


_PARTS = ["wall_ms", "take_ms", "wait_ms", "host_ms", "copy_host_ms", "assemble_ms",
          "task_ms", "fwd_loss_ms", "bwd_opt_ms", "gpu_ms", "copy_gpu_ms"]


def _arm_row(arm: str, s: pd.DataFrame, plans: pd.DataFrame | None) -> dict:
    """One arm's medians (steady steps), probe GPU time and planner time."""
    steady = s[s.steady]
    probes = s[(s.probe == 1) & (s.n >= SKIP_STEPS)]
    clean = s[s.clean_probe]
    row: dict = {"arm": arm, "steps": len(steady)}
    for part in _PARTS:
        row[part] = steady[part].median()
    row["wall_mean_ms"] = steady.wall_ms.mean()
    row["host_p90_ms"] = steady.host_ms.quantile(0.9)
    row["gpu_behind_frac"] = s[s.n >= SKIP_STEPS].gpu_behind.mean()
    row["probes"] = len(probes)
    row["clean_probes"] = len(clean)
    row["gpu_clean_ms"] = clean.gpu_ms.median()
    row["sleep_ms"] = probes.sleep_gpu_ms.median()
    row["probe_host_growth_ms"] = probes.host_ms.median() - steady.host_ms.median()
    row["train_cpu_frac"] = steady.cpu_ms.sum() / steady.take_ms.sum()
    if plans is not None and len(plans):
        kept = plans[plans.step >= SKIP_STEPS]
        row["plan_ms"] = kept.plan_ms.median()
        row["plan_p90_ms"] = kept.plan_ms.quantile(0.9)
        row["plan_cpu_frac"] = kept.plan_cpu_ms.sum() / kept.plan_ms.sum()
    return row


def _log_rates(arm: str) -> list[dict]:
    """The trainer's per-window log lines of the arm's run."""
    log = RUNS / arm / "run" / "run.log"
    if not log.exists():
        return []
    rows = []
    previous = None
    for line in log.read_text(encoding="utf-8").splitlines():
        match = _LOG_LINE.search(line)
        if match:
            stamp, steps, rate, starved, taken, ready = match.groups()
            at = pd.Timestamp(stamp)
            # Seconds since the previous window line (NaN for the first and
            # for a window after a round boundary's validation)
            seconds = (at - previous).total_seconds() if previous is not None else float("nan")
            rows.append({"arm": arm, "window_steps": int(steps), "s_per_step": float(rate),
                         "window_seconds": seconds, "starved": int(starved),
                         "taken": int(taken), "plans_ready": float(ready)})
            previous = at
    return rows


def main() -> None:
    """Write the four results tables for every arm present."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    arms, kinds, probes, rates = [], [], [], []
    for arm in ARMS:
        rates.extend(_log_rates(arm))
        if not (RUNS / arm / "profile" / "steps.csv").exists():
            continue
        s = _steps(arm)
        plans_path = RUNS / arm / "profile" / "plans.csv"
        plans = pd.read_csv(plans_path) if plans_path.exists() else None
        arms.append(_arm_row(arm, s, plans))
        steady = s[s.steady]
        by_kind = steady.groupby("kind")[_PARTS].median()
        by_kind["steps"] = steady.groupby("kind").size()
        kinds.append(by_kind.reset_index().assign(arm=arm))
        probe = s[(s.probe == 1) & (s.n >= SKIP_STEPS)]
        clean = s[s.clean_probe].groupby("kind")
        p = probe.groupby("kind").agg(
            probes=("n", "size"),
            probe_host_ms=("host_ms", "median"), sleep_ms=("sleep_gpu_ms", "median"),
            probe_task_ms=("task_ms", "median"), probe_fwd_loss_ms=("fwd_loss_ms", "median"),
        )
        p["clean_probes"] = clean.size()
        p["gpu_clean_ms"] = clean.gpu_ms.median()
        p["steady_host_ms"] = by_kind.host_ms
        p["steady_wall_ms"] = by_kind.wall_ms
        p["host_growth_ms"] = p.probe_host_ms - p.steady_host_ms
        p["syncs"] = p.host_growth_ms > SYNC_GROWTH_MS
        probes.append(p.reset_index().assign(arm=arm))
    pd.DataFrame(arms).round(3).to_csv(RESULTS / "arms.csv", index=False)
    if kinds:
        pd.concat(kinds).round(3).to_csv(RESULTS / "kinds.csv", index=False)
        pd.concat(probes).round(3).to_csv(RESULTS / "probes.csv", index=False)
    rates_frame = pd.DataFrame(rates)
    rates_frame.to_csv(RESULTS / "log_rates.csv", index=False)
    # Per arm: median ms per step of full 500-step windows inside a round
    # (the probes' sleeps included for hooked arms: 1 in 20 steps)
    full = rates_frame[rates_frame.window_steps == 500].copy()
    full["ms_per_step"] = full.window_seconds / full.window_steps * 1e3
    windows = full.groupby("arm").agg(
        windows=("ms_per_step", "count"), window_ms_per_step=("ms_per_step", "median"),
        starved=("starved", "sum"), taken=("taken", "sum"))
    windows.round(3).to_csv(RESULTS / "windows.csv")


if __name__ == "__main__":
    main()
