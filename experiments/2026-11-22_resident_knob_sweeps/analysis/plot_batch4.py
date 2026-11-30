"""Batch 4 figures, from results/probe_summary.csv (collect_probes.py):

1. results/batch4_width_depth.png: final ranking statistic (13 trained
   games) and final Gundam deck AUC against head parameters (log), one
   line per head depth through its widths (all at 100k steps). A point
   with several seeds is drawn at its mean, with its seeds as small dots.
   At equal parameters, a higher line is the better use of them.
2. results/batch4_self_pairs.png: self-pair ratio (DATA:self_pairs) at
   depth 3 and depth 12, each seed a dot and each mean a tick, both
   measures, beside the base's band.

Prints the width x depth grid and the self-pair table.

    PYTHONPATH=. python experiments/2026-11-22_resident_knob_sweeps/analysis/plot_batch4.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_batch3 import (  # noqa: E402
    BASE,
    INK,
    MUTED,
    RESULTS,
    SURFACE,
    TITLES,
    base_band,
    point,
    read_summary,
    style,
)

TITLE_OF = {"width_depth": "width × depth", "self_pairs": "self pairs"}
COLUMNS = ("final_rank_stat", "gundam.deck_auc.all")
DEPTH_COLOUR = {3: "#9ec5f0", 6: "#4f8fd9", 12: "#1f5aa6", 24: "#0b2f5e"}

# depth -> width -> the probes (seeds) at that point, all 100k steps
GRID: dict[int, dict[int, tuple[str, ...]]] = {
    3: {
        128: ("width128",),
        256: ("width256",),
        512: BASE,
        1024: ("width1024",),
        2048: ("width2048",),
        4096: ("width4096",),
    },
    6: {
        512: ("depth6", "depth6_s1", "depth6_s2"),
        1024: ("width1024_depth6",),
        2048: ("width2048_depth6",),
    },
    12: {
        512: ("depth12", "depth12_s1"),
        1024: ("width1024_depth12",),
        2048: ("width2048_depth12",),
    },
    24: {512: ("depth24",)},
}
SELF_PAIRS = (
    ("8:1 (base), depth 3", BASE),
    ("2:1, depth 3", ("self_2to1", "self_2to1_s1", "self_2to1_s2")),
    ("8:1, depth 12", ("depth12", "depth12_s1")),
    ("4:1, depth 12", ("self_4to1_depth12",)),
    ("2:1, depth 12", ("self_2to1_depth12", "self_2to1_depth12_s1")),
)


def parameters(summary: dict[str, dict[str, str]], probes: tuple[str, ...]) -> float:
    """The head's trainable parameter count, from the first finished seed."""
    done = [summary[p] for p in probes if p in summary]
    return float(done[0]["head_parameters"])


def width_depth_panel(axis, summary: dict[str, dict[str, str]], column: str) -> None:
    """One line per depth through its widths, against head parameters."""
    base_band(axis, summary, column)
    for depth, by_width in GRID.items():
        xs, ys = [], []
        for width, probes in by_width.items():
            pt = point(summary, probes, column)
            if not pt.values:
                continue
            x = parameters(summary, probes)
            xs.append(x)
            ys.append(pt.mean)
            if len(pt.values) > 1:
                axis.plot(
                    [x] * len(pt.values),
                    pt.values,
                    ".",
                    ms=4,
                    color=DEPTH_COLOUR[depth],
                    zorder=3,
                )
            axis.annotate(
                f"w{width}" if len(by_width) > 1 else f"depth {depth}",
                (x, pt.mean),
                textcoords="offset points",
                xytext=(4, 4) if len(by_width) > 1 else (4, -11),
                fontsize=7,
                color=MUTED,
            )
        axis.plot(
            xs,
            ys,
            "-o",
            color=DEPTH_COLOUR[depth],
            lw=2,
            ms=6,
            mec=SURFACE,
            mew=1.5,
            zorder=4,
            label=f"depth {depth}",
        )
    axis.set_xscale("log")
    axis.set_xlabel("head parameters (log)", fontsize=8, color=MUTED)
    axis.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    style(axis, TITLES[column])


def self_pairs_panel(axis, summary: dict[str, dict[str, str]], column: str) -> None:
    """Each self-pair setting's seeds as dots and its mean as a tick."""
    base_band(axis, summary, column)
    labels = []
    for row, (label, probes) in enumerate(SELF_PAIRS):
        pt = point(summary, probes, column)
        labels.append(f"{label} ({len(pt.values)})")
        if not pt.values:
            continue
        colour = DEPTH_COLOUR[12 if "depth 12" in label else 3]
        axis.plot([row] * len(pt.values), pt.values, "o", ms=5, color=colour, alpha=0.8)
        axis.plot([row - 0.25, row + 0.25], [pt.mean] * 2, color=INK, lw=2)
    axis.set_xticks(range(len(SELF_PAIRS)), labels, rotation=20, ha="right")
    style(axis, TITLES[column])


def print_tables(summary: dict[str, dict[str, str]]) -> None:
    """The width x depth grid and the self-pair table, means over seeds."""
    print("depth | width | seeds | head parameters | ranking statistic | Gundam")
    for depth, by_width in GRID.items():
        for width, probes in by_width.items():
            rank = point(summary, probes, "final_rank_stat")
            gundam = point(summary, probes, "gundam.deck_auc.all")
            if rank.values:
                print(
                    f"{depth} | {width} | {len(rank.values)} | "
                    f"{parameters(summary, probes) / 1e6:.1f}M | "
                    f"{rank.mean:.4f} | {gundam.mean:.3f}"
                )
    print()
    print("self pairs | seeds | ranking statistic | Gundam")
    for label, probes in SELF_PAIRS:
        rank = point(summary, probes, "final_rank_stat")
        gundam = point(summary, probes, "gundam.deck_auc.all")
        if rank.values:
            print(f"{label} | {len(rank.values)} | {rank.mean:.4f} | {gundam.mean:.3f}")


def main() -> None:
    summary = read_summary()
    for name, panel in (
        ("width_depth", width_depth_panel),
        ("self_pairs", self_pairs_panel),
    ):
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE)
        for axis, column in zip(axes, COLUMNS):
            panel(axis, summary, column)
        figure.suptitle(
            f"Batch 4: {TITLE_OF[name]}, TEST. Band = base mean ± 2 × "
            "batch 0's seed SD (no clear difference)",
            x=0.01,
            ha="left",
            fontsize=10,
            color=INK,
        )
        figure.tight_layout()
        out = RESULTS / f"batch4_{name}.png"
        figure.savefig(out, dpi=150, facecolor=SURFACE)
        print(f"wrote {out}")
    print_tables(summary)


if __name__ == "__main__":
    main()
