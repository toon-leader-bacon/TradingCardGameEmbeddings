"""Batch 3 figures, from results/probe_summary.csv (collect_probes.py):

1. results/batch3_frontier.png: final ranking statistic (13 trained
   games) and final Gundam deck AUC against seconds of training, one line
   per head depth through 100k, 200k and 300k steps, and a dashed line
   through every depth at 100k. A point with several seeds is drawn at
   its mean, with its seeds as small dots.
2. results/batch3_seeds.png: the probes with several seeds, each seed a
   dot and its mean a tick, beside the base's band (3-seed mean ± 2 x
   batch 0's seed SD, the notebook's "no clear difference").

Prints the frontier's table.

    PYTHONPATH=. python experiments/2026-11-22_resident_knob_sweeps/analysis/plot_batch3.py
"""

import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"

BASE = ("lr0.003_t0.0175", "lr0.003_t0.0175_s1", "lr0.003_t0.0175_s2")
BAND = {"final_rank_stat": 2 * 0.0040, "gundam.deck_auc.all": 2 * 0.0156}
TITLES = {
    "final_rank_stat": "Final ranking statistic (13 trained games)",
    "gundam.deck_auc.all": "Final Gundam deck AUC (held-out game)",
}

INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
BAND_COLOUR = "#e4e3df"
DEPTH_COLOUR = {3: "#78a9e3", 6: "#2a6fc4", 12: "#123f7a"}

# depth -> steps -> the probes (seeds) at that point
FRONTIER: dict[int, dict[str, tuple[str, ...]]] = {
    3: {"100k": BASE, "200k": ("steps200k",), "300k": ("steps300k",)},
    6: {
        "100k": ("depth6", "depth6_s1", "depth6_s2"),
        "200k": ("depth6_steps200k",),
        "300k": ("depth6_steps300k",),
    },
    12: {
        "100k": ("depth12", "depth12_s1"),
        "200k": ("depth12_steps200k",),
        "300k": ("depth12_steps300k",),
    },
}
DEPTH_AT_100K = {
    1: ("depth1",),
    2: ("depth2",),
    3: BASE,
    6: ("depth6", "depth6_s1", "depth6_s2"),
    12: ("depth12", "depth12_s1"),
    24: ("depth24",),
}
SEEDED = (
    ("base (depth 3)", BASE),
    ("depth 6", ("depth6", "depth6_s1", "depth6_s2")),
    ("depth 12", ("depth12", "depth12_s1")),
    ("decks only", ("decks_only", "decks_only_s1", "decks_only_s2")),
    ("decks only, depth 12", ("decks_only_depth12", "decks_only_depth12_s1")),
    ("self pairs 2:1", ("self_2to1", "self_2to1_s1", "self_2to1_s2")),
)


@dataclass(frozen=True)
class Point:
    """One configuration's seeds: their training seconds and a column's values."""

    seconds: list[float]
    values: list[float]

    @property
    def mean_seconds(self) -> float:
        return statistics.fmean(self.seconds)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.values)


def read_summary() -> dict[str, dict[str, str]]:
    """probe -> its finished row of results/probe_summary.csv."""
    with (RESULTS / "probe_summary.csv").open(newline="") as handle:
        return {
            row["probe"]: row
            for row in csv.DictReader(handle)
            if row["status"] == "finished"
        }


def point(
    summary: dict[str, dict[str, str]], probes: tuple[str, ...], column: str
) -> Point:
    """The finished seeds among `probes`; a probe not yet run is left out."""
    done = [summary[p] for p in probes if p in summary]
    return Point(
        [float(r["train_seconds"]) for r in done], [float(r[column]) for r in done]
    )


def style(axis, title: str) -> None:
    """Recessive grid and axes, the title top left."""
    axis.set_facecolor(SURFACE)
    axis.grid(axis="y", color=GRID, lw=0.8)
    axis.tick_params(colors=MUTED, labelsize=8, length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title(title, loc="left", fontsize=9, color=INK)


def base_band(axis, summary: dict[str, dict[str, str]], column: str) -> float:
    """Shade the base's no-clear-difference band; returns the base mean."""
    mean = point(summary, BASE, column).mean
    axis.axhspan(mean - BAND[column], mean + BAND[column], color=BAND_COLOUR, lw=0)
    axis.axhline(mean, color=MUTED, lw=0.8, ls=":")
    return mean


def frontier_panel(axis, summary: dict[str, dict[str, str]], column: str) -> None:
    """One line per depth through its training lengths, plus every depth at 100k."""
    base_band(axis, summary, column)
    at_100k = [(d, point(summary, p, column)) for d, p in DEPTH_AT_100K.items()]
    at_100k = [(d, pt) for d, pt in at_100k if pt.values]
    axis.plot(
        [pt.mean_seconds for _, pt in at_100k],
        [pt.mean for _, pt in at_100k],
        color=MUTED,
        lw=1,
        ls="--",
        zorder=2,
    )
    for depth, pt in at_100k:
        if depth not in FRONTIER:
            axis.plot(pt.mean_seconds, pt.mean, "o", ms=5, color=MUTED, zorder=3)
            axis.annotate(
                f"depth {depth}",
                (pt.mean_seconds, pt.mean),
                textcoords="offset points",
                xytext=(5, -10),
                fontsize=7,
                color=MUTED,
            )
    for depth, by_steps in FRONTIER.items():
        points = [(steps, point(summary, p, column)) for steps, p in by_steps.items()]
        points = [(steps, pt) for steps, pt in points if pt.values]
        colour = DEPTH_COLOUR[depth]
        axis.plot(
            [pt.mean_seconds for _, pt in points],
            [pt.mean for _, pt in points],
            "-o",
            color=colour,
            lw=2,
            ms=6,
            mec=SURFACE,
            mew=1.5,
            zorder=4,
            label=f"depth {depth}",
        )
        for steps, pt in points:
            if len(pt.values) > 1:
                axis.plot(pt.seconds, pt.values, ".", ms=4, color=colour, zorder=3)
            axis.annotate(
                steps,
                (pt.mean_seconds, pt.mean),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7,
                color=MUTED,
            )
    axis.set_xscale("log")
    ticks = [250, 400, 600, 1000, 1500, 2000]
    axis.set_xticks(ticks, [f"{t:,}" for t in ticks])
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set_xlabel("seconds of training (log)", fontsize=8, color=MUTED)
    axis.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    style(axis, TITLES[column])


def seeds_panel(axis, summary: dict[str, dict[str, str]], column: str) -> None:
    """Each seeded probe's seeds as dots and its mean as a tick, on one row each."""
    base_band(axis, summary, column)
    labels = []
    for row, (label, probes) in enumerate(SEEDED):
        pt = point(summary, probes, column)
        labels.append(f"{label} ({len(pt.values)})")
        if not pt.values:
            continue
        axis.plot(
            [row] * len(pt.values), pt.values, "o", ms=5, color="#2a6fc4", alpha=0.7
        )
        axis.plot([row - 0.25, row + 0.25], [pt.mean] * 2, color=INK, lw=2)
    axis.set_xticks(range(len(SEEDED)), labels, rotation=20, ha="right")
    style(axis, TITLES[column])


def print_table(summary: dict[str, dict[str, str]]) -> None:
    """The frontier's points: depth, steps, seeds, training seconds, both scores."""
    print("depth | steps | seeds | training s | ranking statistic | Gundam")
    for depth, by_steps in FRONTIER.items():
        for steps, probes in by_steps.items():
            rank = point(summary, probes, "final_rank_stat")
            gundam = point(summary, probes, "gundam.deck_auc.all")
            if rank.values:
                print(
                    f"{depth} | {steps} | {len(rank.values)} | {rank.mean_seconds:.0f}"
                    f" | {rank.mean:.4f} | {gundam.mean:.3f}"
                )


def main() -> None:
    summary = read_summary()
    for name, panel in (("frontier", frontier_panel), ("seeds", seeds_panel)):
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE)
        for axis, column in zip(axes, ("final_rank_stat", "gundam.deck_auc.all")):
            panel(axis, summary, column)
        figure.suptitle(
            f"Batch 3: {name}, TEST. Band = base mean ± 2 × batch 0's seed SD"
            " (no clear difference)",
            x=0.01,
            ha="left",
            fontsize=10,
            color=INK,
        )
        figure.tight_layout()
        out = RESULTS / f"batch3_{name}.png"
        figure.savefig(out, dpi=150, facecolor=SURFACE)
        print(f"wrote {out}")
    print_table(summary)


if __name__ == "__main__":
    main()
