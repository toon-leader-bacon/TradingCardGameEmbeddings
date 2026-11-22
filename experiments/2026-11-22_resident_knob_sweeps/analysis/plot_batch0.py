"""Batch 0 figure: the base point's per-round TEST cold-start deck AUC
over its 5 seeds, beside the controls, in two panels (one scale each):
the ranking statistic (13 trained games, no Dominion) and Gundam
(TEST-tier held-out game). Reads results/probes.csv (collect_probes.py)
and the controls' scores.csv; writes results/batch0_seed_curves.png.

    PYTHONPATH=. python experiments/2026-11-22_resident_knob_sweeps/analysis/plot_batch0.py
"""

import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
CONTROLS = Path("data/evaluations/2026-11-22_resident_knob_sweeps_controls/scores.csv")

SERIES = "#2a78d6"  # one hue: the seeds are replicates, not categories
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e6e5e0", "#fcfcfb"


def control_values() -> dict[str, dict[str, float]]:
    """encoder -> {"rank": 13-game mean heldout_anchor, "gundam": deck_auc.all}."""
    rows = list(csv.DictReader(CONTROLS.open(newline="")))
    result: dict[str, dict[str, float]] = {}
    for encoder in sorted({r["encoder"] for r in rows}):
        mine = [r for r in rows if r["encoder"] == encoder]
        anchors = [
            float(r["value"])
            for r in mine
            if r["scalar"] == "deck_auc.heldout_anchor"
            and r["role"] == "trained"
            and r["game"] not in ("mean", "dominion")
        ]
        gundam = next(
            float(r["value"])
            for r in mine
            if r["game"] == "gundam" and r["scalar"] == "deck_auc.all"
        )
        result[encoder] = {"rank": statistics.fmean(anchors), "gundam": gundam}
    return result


def seed_curves(column: str) -> dict[str, list[tuple[int, float]]]:
    """batch-0 probe -> [(round, value)] for column."""
    result: dict[str, list[tuple[int, float]]] = {}
    for row in csv.DictReader((RESULTS / "probes.csv").open(newline="")):
        if row["batch"] == "batch0" and row.get(column):
            result.setdefault(row["probe"], []).append(
                (int(row["round_index"]), float(row[column]))
            )
    return result


def panel(axis, curves, controls, key: str, title: str) -> None:
    """One panel: thin seed lines, their mean, controls as labelled rules."""
    for points in curves.values():
        axis.plot(*zip(*points), color=SERIES, alpha=0.35, linewidth=1)
    rounds = sorted({r for points in curves.values() for r, _ in points})
    mean = [statistics.fmean(dict(p)[r] for p in curves.values()) for r in rounds]
    axis.plot(rounds, mean, color=SERIES, linewidth=2, label="mean of 5 seeds")
    axis.annotate(
        f"seed mean {mean[-1]:.3f}",
        (rounds[-1], mean[-1]),
        xytext=(4, 0),
        textcoords="offset points",
        color=INK,
        fontsize=8,
        va="center",
    )
    for name, label in (
        ("frozen_mean", "frozen mean"),
        ("untrained_s0", "untrained head"),
    ):
        value = controls[name][key]
        axis.axhline(value, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        axis.annotate(
            f"{label} {value:.3f}",
            (0, value),
            xytext=(2, 3),
            textcoords="offset points",
            color=MUTED,
            fontsize=8,
        )
    axis.set_title(title, color=INK, fontsize=10, loc="left")
    axis.set_xlabel("round (10,000 steps each)", color=MUTED, fontsize=8)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_facecolor(SURFACE)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelsize=8)
    axis.set_xlim(0, rounds[-1] + 2.2)


def main() -> None:
    controls = control_values()
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4), facecolor=SURFACE)
    panel(
        left,
        seed_curves("rank_stat"),
        controls,
        "rank",
        "Trained games: TEST cold-start deck AUC\n(13-game ranking statistic, no Dominion)",
    )
    panel(
        right,
        seed_curves("gundam.deck_auc.all"),
        controls,
        "gundam",
        "Gundam (TEST-tier held-out game): TEST deck AUC",
    )
    left.set_ylabel("deck AUC (0.5 = chance)", color=MUTED, fontsize=8)
    figure.suptitle(
        "Batch 0: base point, seeds 0-4 (thin lines), 100k steps",
        color=INK,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    figure.tight_layout()
    out = RESULTS / "batch0_seed_curves.png"
    figure.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
