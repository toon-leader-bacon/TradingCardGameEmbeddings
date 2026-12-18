"""Figures for the notebook, from results/encoder_summary_<name>.csv and
results/ladder_<name>.csv (ladder.py), into results/:

- ladder_heatmap_<name>.png: competitive-set Spearman rho of the chosen
  measures (rows) with each outcome (columns), one panel per rung;
  diverging blue (positive) / red (negative) around a gray zero, value in
  every cell (the table view is ladder_<name>.csv).
- transfer_scatter_<name>.png: the incumbent against the unseen-game
  retention (three TEST-tier games), checkpoints, E1 taps and E4 rows in
  the first three categorical slots, the frozen mean and untrained heads
  labelled directly.

Colours: the project's ChartTheme (the dataviz reference palette).

    python experiments/2026-11-26_transfer_metrics/analysis/figures.py --name test_pass
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.evaluation.charts.chart_theme import ChartTheme  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
THEME = ChartTheme()
# the reference diverging pair (palette.md): blue <-> red, gray midpoint
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#e34948", "#f0efec", "#2a78d6"]
)
HEATMAP_MEASURES = (
    "primary",
    "incumbent",
    "cards.test.deck_auc",
    "cards.test.completion",
    "cards.test.intruder",
    "cards.test.retention",
    "cards.test.retention_few_shot",
    "cards.test.inference",
    "cards.test.effective_rank",
    "cards.test.spectrum_alpha",
    "cards.test.cka_frozen",
    "cards.test.knn_overlap_frozen",
    "cards.test.uniformity",
    "cards.test.deck_mate_cosine",
    "cards.test.between_game_share",
    "cards.test.rarity_tier_neighbour",
    "cards.train.retention",
    "cards.train.inference",
    "cards.train.effective_rank",
    "cards.train.cka_frozen",
)
HEATMAP_OUTCOMES = (
    "cards.test.panel",
    "game.test.panel",
    "game.test.retention",
    "gundam.test.panel",
    "cards.validation.panel",
    "game.validation.panel",
)


def heatmap(ladder: pd.DataFrame, path: Path) -> None:
    """The competitive-set rho grid, measures by outcomes."""
    chosen = ladder[
        (ladder.population == "competitive") & ladder.outcome.isin(HEATMAP_OUTCOMES)
    ]
    grid = chosen.pivot_table(
        index="measure", columns="outcome", values="rho", aggfunc="first"
    )
    rows = [m for m in HEATMAP_MEASURES if m in grid.index]
    columns = [o for o in HEATMAP_OUTCOMES if o in grid.columns]
    grid = grid.loc[rows, columns]
    n = int(chosen.n.max())
    figure, axes = plt.subplots(figsize=(7.5, 0.32 * len(rows) + 1.6), dpi=THEME.dpi)
    figure.patch.set_facecolor(THEME.surface)
    image = axes.imshow(
        grid.to_numpy(float), cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto"
    )
    for (i, j), value in np.ndenumerate(grid.to_numpy(float)):
        if value == value:
            axes.text(
                j,
                i,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=THEME.text_primary,
            )
        else:
            axes.text(
                j,
                i,
                "part of outcome",
                ha="center",
                va="center",
                fontsize=6,
                color=THEME.muted,
            )
    axes.set_xticks(
        range(len(columns)),
        [c.replace(".panel", " panel") for c in columns],
        fontsize=7,
        color=THEME.text_secondary,
        rotation=20,
        ha="right",
    )
    axes.set_yticks(range(len(rows)), rows, fontsize=7, color=THEME.text_secondary)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(
        f"Spearman rho with each outcome, competitive checkpoints (n = {n})",
        fontsize=9,
        color=THEME.text_primary,
        loc="left",
    )
    bar = figure.colorbar(image, ax=axes, fraction=0.03, pad=0.02)
    bar.ax.tick_params(labelsize=7, colors=THEME.muted)
    bar.outline.set_visible(False)
    figure.tight_layout()
    figure.savefig(path, facecolor=THEME.surface)
    plt.close(figure)


def scatter(
    summary: pd.DataFrame,
    path: Path,
    y: str,
    y_label: str = "(unseen games, TEST)",
    title: str = "The selection statistic against unseen-game label recovery",
) -> None:
    """Incumbent against an unseen-game outcome."""
    figure, axes = plt.subplots(figsize=(6.5, 4.5), dpi=THEME.dpi)
    figure.patch.set_facecolor(THEME.surface)
    axes.set_facecolor(THEME.surface)
    kinds = (
        ("checkpoint", "knob-sweeps checkpoints"),
        ("e1_tap", "E1 layer taps"),
        ("e4_concat", "E4 frozen + head"),
    )
    for slot, (kind, label) in enumerate(kinds):
        part = summary[summary.kind == kind]
        axes.scatter(
            part["incumbent"],
            part[y],
            s=22,
            color=THEME.categorical[slot],
            edgecolor=THEME.surface,
            linewidth=1.0,
            label=label,
            zorder=3,
        )
    for kind in ("frozen", "untrained"):
        for name, row in summary[summary.kind == kind].iterrows():
            axes.scatter(
                row["incumbent"],
                row[y],
                s=36,
                marker="D",
                color=THEME.text_secondary,
                edgecolor=THEME.surface,
                linewidth=1.0,
                zorder=4,
            )
            offset = {
                "untrained_base": (6, 8),
                "untrained_depth12": (8, -14),
                "untrained_width1024_depth12": (8, -3),
            }.get(name, (6, 3))
            axes.annotate(
                name,
                (row["incumbent"], row[y]),
                xytext=offset,
                textcoords="offset points",
                fontsize=7,
                color=THEME.text_secondary,
            )
    axes.grid(color=THEME.gridline, linewidth=0.6)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(THEME.axis)
    axes.tick_params(labelsize=7, colors=THEME.muted)
    axes.set_xlabel(
        "incumbent: cold-start deck AUC, 13 trained games (TEST)",
        fontsize=8,
        color=THEME.text_secondary,
    )
    axes.set_ylabel(f"{y} {y_label}", fontsize=8, color=THEME.text_secondary)
    axes.legend(
        fontsize=7,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        labelcolor=THEME.text_secondary,
    )
    axes.set_title(
        title,
        fontsize=9,
        color=THEME.text_primary,
        loc="left",
    )
    figure.tight_layout()
    figure.savefig(path, facecolor=THEME.surface)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    summary = pd.read_csv(RESULTS / f"encoder_summary_{args.name}.csv", index_col=0)
    ladder = pd.read_csv(RESULTS / f"ladder_{args.name}.csv")
    heatmap(ladder, RESULTS / f"ladder_heatmap_{args.name}.png")
    scatter(
        summary, RESULTS / f"transfer_scatter_{args.name}.png", "game.test.retention"
    )
    if "gwent.validation.completion" in summary:
        scatter(
            summary,
            RESULTS / f"gwent_completion_scatter_{args.name}.png",
            "gwent.validation.completion",
            "(Gwent, VALIDATION)",
            "The selection statistic against Gwent deck completion",
        )


if __name__ == "__main__":
    main()
