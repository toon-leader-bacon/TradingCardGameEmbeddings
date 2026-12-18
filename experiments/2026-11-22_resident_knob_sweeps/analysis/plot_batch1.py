"""Batch 1 figure: the learning rate x temperature grid, final round, TEST.
Two panels (one scale each): the ranking statistic (13 trained games, no
Dominion) and Gundam (TEST-tier held-out game) deck AUC. Each cell is
coloured by its difference from the base (batch 0's 5-seed mean, which
fills the base cell); blue is better, red worse, gray no change. Cells
past the 2 x SD bar are outlined. Reads results/probe_summary.csv
(collect_probes.py); writes results/batch1_lr_tau_grid.png.

    PYTHONPATH=. python experiments/2026-11-22_resident_knob_sweeps/analysis/plot_batch1.py
"""

import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"

LEARNING_RATES = ("3e-05", "0.0001", "0.0003", "0.001", "0.003")
TEMPERATURES = ("0.0175", "0.035", "0.07", "0.14", "0.28")
BASE_CELL = ("0.0003", "0.07")

# Diverging pair: red (worse) <- neutral gray -> blue (better)
WORSE, NEUTRAL, BETTER = "#e34948", "#f0efec", "#2a78d6"
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("worse_better", [WORSE, NEUTRAL, BETTER])


@dataclass(frozen=True)
class Measure:
    """One panel: the summary column, its base (seed mean, SD), title."""

    column: str
    title: str
    base_mean: float
    base_sd: float


def summary_rows() -> list[dict[str, str]]:
    """The finished probes' rows of results/probe_summary.csv."""
    with (RESULTS / "probe_summary.csv").open(newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["status"] == "finished"]


def base_measure(rows: list[dict[str, str]], column: str, title: str) -> Measure:
    """The batch-0 seed mean and SD of column."""
    values = [float(r[column]) for r in rows if r["batch"] == "batch0"]
    return Measure(column, title, statistics.fmean(values), statistics.stdev(values))


def grid(rows: list[dict[str, str]], measure: Measure) -> list[list[float]]:
    """[learning rate][temperature] -> final value; the base cell holds the
    batch-0 seed mean."""
    cells = {
        tuple(r["value"].split(" x ")): float(r[measure.column])
        for r in rows
        if r["batch"] == "batch1"
    }
    cells[BASE_CELL] = measure.base_mean
    return [[cells[(lr, tau)] for tau in TEMPERATURES] for lr in LEARNING_RATES]


def panel(axis, values: list[list[float]], measure: Measure) -> None:
    """One heatmap: colour = difference from the base, text = value and
    difference, outline = past the 2 x SD bar."""
    deltas = [[v - measure.base_mean for v in row] for row in values]
    span = max(abs(d) for row in deltas for d in row)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-span, vmax=span)
    axis.imshow(deltas, cmap=DIVERGING, norm=norm, aspect="auto")
    bar = 2 * measure.base_sd
    for i, lr in enumerate(LEARNING_RATES):
        for j, tau in enumerate(TEMPERATURES):
            delta = deltas[i][j]
            strong = abs(norm(delta) - 0.5) > 0.32  # saturated cell: light text
            colour = SURFACE if strong else INK
            is_base = (lr, tau) == BASE_CELL
            label = f"{values[i][j]:.3f}\n" + (
                "base (5 seeds)" if is_base else f"{delta:+.3f}"
            )
            axis.text(j, i, label, ha="center", va="center", fontsize=7.5, color=colour)
            if is_base or abs(delta) > bar:
                axis.add_patch(
                    Rectangle(  # inset, so neighbouring outlines stay apart
                        (j - 0.44, i - 0.44),
                        0.88,
                        0.88,
                        fill=False,
                        edgecolor=INK,
                        linewidth=1.6 if is_base else 1.0,
                        linestyle="-" if is_base else (0, (3, 2)),
                    )
                )
    axis.set_xticks(range(len(TEMPERATURES)), TEMPERATURES)
    axis.set_yticks(
        range(len(LEARNING_RATES)), [f"{float(x):g}" for x in LEARNING_RATES]
    )
    axis.set_xlabel("temperature τ", color=MUTED, fontsize=8)
    axis.set_title(
        f"{measure.title}\nbase {measure.base_mean:.4f} ± {measure.base_sd:.4f} SD;"
        f" dashed = beyond 2 SD ({bar:.3f})",
        color=INK,
        fontsize=9,
        loc="left",
    )
    axis.tick_params(colors=MUTED, labelsize=8, length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)


def main() -> None:
    rows = summary_rows()
    measures = (
        base_measure(
            rows, "final_rank_stat", "Trained games: ranking statistic (13 games)"
        ),
        base_measure(rows, "gundam.deck_auc.all", "Gundam (held-out game): deck AUC"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE)
    for axis, measure in zip(axes, measures):
        panel(axis, grid(rows, measure), measure)
    axes[0].set_ylabel("head learning rate", color=MUTED, fontsize=8)
    figure.suptitle(
        "Batch 1: learning rate × temperature, final round (100k steps), TEST,"
        " seed 0; colour = difference from the base (blue better, red worse)",
        color=INK,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    figure.tight_layout()
    out = RESULTS / "batch1_lr_tau_grid.png"
    figure.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
