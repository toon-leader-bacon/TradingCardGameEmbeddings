"""Summarize every finished shake-out run into results/.

    PYTHONPATH=. python experiments/2026-12-23_resident_v2_shakeout/analysis/summarize.py

Writes:
- results/runs.csv: one row a run (timing, starvation, slot use, VRAM,
  RAM, the W4 share).
- results/step_breakdown.csv: per run, the mean and median of each
  profiler column over steps past the warm-up skip.
- results/style_step_ms.csv: per run and dojo style, the mean step time.
- results/step_breakdown.png: per run, where a step's time goes.
- results/slot_budget_curve.png: s/step and cards per step against P.
"""

import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

EXPERIMENT = Path("experiments/2026-12-23_resident_v2_shakeout")
RUNS = Path("data/runs/2026-12-23_resident_v2_shakeout")
RESULTS = EXPERIMENT / "results"
ORDER = ["p0_smoke", "a1_p32k", "a2_p16k", "a3_p64k", "a4_inline",
         "a5_expand", "a6_tight", "a6b_rotate", "a7_p32k_rep", "a8_p8k", "a9_p24k",
         "a10_p16k_inline", "r1_main"]
SKIP_STEPS = 20  # warm-up steps left out of the step statistics
STEP_COLUMNS = ["take_ms", "wait_ms", "copy_host_ms", "loss_of_ms",
                "assemble_ms", "task_ms", "gpu_ms"]

_TIME = re.compile(r"^(\d\d:\d\d:\d\d) ")
_SPEED = re.compile(r"\[resident\] (\d+) steps, ([\d.]+) s/step; planner starved (\d+) of (\d+), ([\d.]+) plans ready")
_SLOTS = re.compile(r"slots ([\d.]+)% of P laid out \(([\d.]+)% real\), cards ([\d.]+)% of B; (\d+) expansions refused, (\d+) examples topped up")
_VRAM = re.compile(r"round (\d+) VRAM: peak ([\d.]+) GiB allocated, ([\d.]+) GiB reserved; planned ([\d.]+) GiB, resident ([\d.]+) GiB of the ([\d.]+) GiB budget")
_PROBE = re.compile(r"VRAM probe .*worst ([\d.]+) GiB")
_TRANSFER = re.compile(r"transfer \((\w+)\): ([\d.]+) GiB in ([\d.]+) ms, compute stalled ([\d.]+) ms")


def _seconds(clock: str) -> int:
    parsed = datetime.strptime(clock, "%H:%M:%S")
    return parsed.hour * 3600 + parsed.minute * 60 + parsed.second


def _log_row(run: str) -> dict[str, object]:
    """The numbers one run's console log carries."""
    text = (RUNS / "logs" / f"{run}.log").read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    clocks = [m.group(1) for line in lines if (m := _TIME.match(line))]
    window_line = next((line for line in lines if "window: training" in line), None)
    row: dict[str, object] = {"run": run}
    if clocks:
        start = _seconds(clocks[0])
        end = _seconds(clocks[-1])
        row["wall_s"] = (end - start) % 86400
        if window_line and (m := _TIME.match(window_line)):
            row["assembly_s"] = (_seconds(m.group(1)) - start) % 86400
    speeds = _SPEED.findall(text)
    if speeds:
        steps = sum(int(s[0]) for s in speeds)
        row["log_windows"] = len(speeds)
        row["steps"] = steps
        row["s_per_step"] = sum(int(s[0]) * float(s[1]) for s in speeds) / steps
        row["starved_share"] = sum(int(s[2]) for s in speeds) / sum(int(s[3]) for s in speeds)
        row["plans_ready"] = sum(float(s[4]) for s in speeds) / len(speeds)
    slots = _SLOTS.findall(text)
    if slots:
        row["slots_laid_out_pct"] = sum(float(s[0]) for s in slots) / len(slots)
        row["slots_real_pct"] = sum(float(s[1]) for s in slots) / len(slots)
        row["cards_pct"] = sum(float(s[2]) for s in slots) / len(slots)
        row["expansions_refused"] = sum(int(s[3]) for s in slots)
        row["topped_up"] = sum(int(s[4]) for s in slots)
    vram = _VRAM.findall(text)
    if vram:
        row["peak_reserved_gib"] = max(float(v[2]) for v in vram)
        row["planned_gib"] = max(float(v[3]) for v in vram)
        row["budget_gib"] = float(vram[-1][5])
    if probe := _PROBE.search(text):
        row["probe_worst_gib"] = float(probe.group(1))
    transfers = _TRANSFER.findall(text)
    row["transfers"] = len(transfers)
    row["transfer_gib"] = sum(float(t[1]) for t in transfers)
    row["transfer_stall_ms"] = sum(float(t[3]) for t in transfers)
    row["exit"] = _exit_of(run)
    return row


def _exit_of(run: str) -> str:
    queue = (RUNS / "logs" / "queue.log").read_text().splitlines()
    ends = [line for line in queue if f"end {run} " in line]
    return ends[-1].rsplit(" ", 1)[-1] if ends else "?"


def _ram_row(run: str) -> dict[str, object]:
    path = RUNS / "logs" / f"{run}.ram.csv"
    if not path.exists():
        return {}
    ram = pd.read_csv(path, comment="#")
    return {"min_free_ram_gb": ram.free_gb.min()}


def _w4_row(run: str) -> dict[str, object]:
    """W4: at the last round, the share of dojos with a baseline whose
    normalized validation loss is below 1.0."""
    path = RUNS / run / "run" / "rounds.csv"
    if not path.exists():
        return {}
    rounds = pd.read_csv(path)
    last = rounds[rounds.round_index == rounds.round_index.max()]
    scored = last.dropna(subset=["normalized_validation_loss"])
    return {
        "rounds": int(rounds.round_index.max()) + 1,
        "w4_share_below_1": float((scored.normalized_validation_loss < 1.0).mean()),
        "w4_dojos": len(scored),
        "median_normalized_loss": float(scored.normalized_validation_loss.median()),
    }


def _steps_of(run: str) -> pd.DataFrame | None:
    path = RUNS / run / "profile" / "steps.csv"
    if not path.exists():
        return None
    steps = pd.read_csv(path)
    return steps[steps.n >= SKIP_STEPS]


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    runs = [run for run in ORDER if (RUNS / "logs" / f"{run}.log").exists()]
    rows = []
    breakdown = []
    styles = []
    for run in runs:
        rows.append({**_log_row(run), **_ram_row(run), **_w4_row(run)})
        steps = _steps_of(run)
        if steps is None or steps.empty:
            continue
        for column in STEP_COLUMNS:
            breakdown.append({
                "run": run, "column": column,
                "mean": steps[column].mean(), "median": steps[column].median(),
                "p95": steps[column].quantile(0.95),
            })
        style = steps.dojo.str.split(".").str[0]
        for name, group in steps.groupby(style):
            styles.append({"run": run, "style": name, "steps": len(group),
                           "mean_take_ms": group.take_ms.mean(),
                           "mean_gpu_ms": group.gpu_ms.mean()})
    pd.DataFrame(rows).to_csv(RESULTS / "runs.csv", index=False, float_format="%.4g")
    pd.DataFrame(breakdown).to_csv(RESULTS / "step_breakdown.csv", index=False, float_format="%.4g")
    pd.DataFrame(styles).to_csv(RESULTS / "style_step_ms.csv", index=False, float_format="%.4g")
    _plot(pd.DataFrame(breakdown))
    _plot_slot_curve(pd.DataFrame(rows))


def _plot(breakdown: pd.DataFrame) -> None:
    """Per run, the median host-side parts of a step beside the GPU time."""
    if breakdown.empty:
        return
    table = breakdown.pivot(index="run", columns="column", values="median")
    table = table.reindex([run for run in ORDER if run in table.index])
    parts = ["loss_of_ms", "wait_ms", "copy_host_ms", "assemble_ms", "task_ms"]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bottom = pd.Series(0.0, index=table.index)
    for part, color in zip(parts, colors):
        ax.bar(table.index, table[part], bottom=bottom, label=part.removesuffix("_ms"), color=color, width=0.6)
        bottom += table[part]
    ax.plot(table.index, table["take_ms"], "k_", markersize=28, mew=2, label="whole step (take)")
    ax.plot(table.index, table["gpu_ms"], "o", color="#937860", label="GPU time")
    ax.set_ylabel("median ms per step (steps past 20)")
    ax.set_title("Where a training step's time goes, per run")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(RESULTS / "step_breakdown.png", dpi=130)


SLOT_ARMS = {"a8_p8k": 8192, "a2_p16k": 16384, "a9_p24k": 24576,
             "a1_p32k": 32768, "a7_p32k_rep": 32768, "a3_p64k": 65536}
INLINE_ARMS = {"a10_p16k_inline": 16384, "a4_inline": 32768}


def _plot_slot_curve(runs: pd.DataFrame) -> None:
    """ms per step (threaded and inline) and cards per step against P."""
    runs = runs.set_index("run")
    threaded = [(p, runs.at[r, "s_per_step"] * 1e3, runs.at[r, "cards_pct"])
                for r, p in SLOT_ARMS.items() if r in runs.index]
    inline = [(p, runs.at[r, "s_per_step"] * 1e3) for r, p in INLINE_ARMS.items() if r in runs.index]
    if not threaded:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    xs, ys, cards = zip(*sorted(threaded))
    left.plot(xs, ys, "o-", color="#4C72B0", label="planner runway (threaded)")
    if inline:
        ix, iy = zip(*sorted(inline))
        left.plot(ix, iy, "s--", color="#DD8452", label="inline planning")
    left.set_xscale("log", base=2)
    left.set_xticks([8192, 16384, 24576, 32768, 65536], ["8k", "16k", "24k", "32k", "64k"])
    left.set_xlabel("slot budget P")
    left.set_ylabel("ms per training step")
    left.set_title("Step time against P (same ~9,500 real slots)")
    left.legend(frameon=False, fontsize=8)
    right.plot(xs, cards, "o-", color="#55A868")
    right.set_xscale("log", base=2)
    right.set_xticks([8192, 16384, 24576, 32768, 65536], ["8k", "16k", "24k", "32k", "64k"])
    right.set_ylim(0, 105)
    right.set_xlabel("slot budget P")
    right.set_ylabel("cards per step, % of B = 1,024")
    right.set_title("Cards kept per step")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "slot_budget_curve.png", dpi=130)


if __name__ == "__main__":
    main()
