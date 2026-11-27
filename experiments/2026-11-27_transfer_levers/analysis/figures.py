"""The transfer frontier (results/levers_frontier.png), from
results/levers_encoders.csv and levers_frontier_points.csv: retained
in-game gain (x) against U5 deck AUC and U5 completion (two panels, one
y-scale each). The pool control's blends (mean of 3 seeds) are a line
from the frozen mean (0) to the control heads (1); anchor arms and the
control seeds are points; the frozen mean is labelled. Game-count runs
are left out: their retained gain is measured mostly on games they did
not train on, so this axis does not apply to them.

    PYTHONPATH=. python experiments/2026-11-27_transfer_levers/analysis/figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation.charts.chart_theme import ChartTheme  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
THEME = ChartTheme()
PANELS = (("u5.deck_auc", "U5 deck AUC"), ("u5.completion", "U5 completion recall@10"))


def main() -> None:
    table = pd.read_csv(RESULTS / "levers_encoders.csv", index_col=0)
    frontier = pd.read_csv(RESULTS / "levers_frontier_points.csv").sort_values(
        "retained_gain"
    )
    groups = (
        ("relational anchor (β 0.3, 1, 3)", table.index.str.startswith("anchor_rel")),
        ("recon anchor (β 0.3, 1, 3)", table.index.str.startswith("anchor_recon")),
        ("pool control (3 seeds)", table.index.str.startswith("games10_d0")),
    )
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=THEME.dpi)
    figure.patch.set_facecolor(THEME.surface)
    for axis, (column, title) in zip(axes, PANELS):
        axis.set_facecolor(THEME.surface)
        axis.plot(
            frontier.retained_gain,
            frontier[column],
            color=THEME.text_secondary,
            linewidth=2,
            zorder=2,
            label="blend of frozen and control, 3-seed mean (arm W)",
        )
        for slot, (label, mask) in enumerate(groups):
            part = table[mask]
            axis.scatter(
                part.retained_gain,
                part[column],
                s=40,
                color=THEME.categorical[slot],
                edgecolor=THEME.surface,
                linewidth=1.5,
                zorder=3,
                label=label,
            )
        frozen = table.loc["frozen_mean"]
        axis.scatter(
            frozen.retained_gain,
            frozen[column],
            s=48,
            marker="D",
            color=THEME.text_primary,
            edgecolor=THEME.surface,
            zorder=4,
        )
        axis.annotate(
            "frozen mean",
            (frozen.retained_gain, frozen[column]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=7,
            color=THEME.text_secondary,
        )
        axis.grid(color=THEME.gridline, linewidth=0.6)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(THEME.axis)
        axis.tick_params(labelsize=7, colors=THEME.muted)
        axis.set_xlabel(
            "retained gain: share of the control's in-game completion gain over frozen",
            fontsize=7,
            color=THEME.text_secondary,
        )
        axis.set_title(title, fontsize=9, color=THEME.text_primary, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=7,
        frameon=False,
        labelcolor=THEME.text_secondary,
    )
    figure.suptitle(
        "Unseen-game deck tasks against in-game gain kept (TEST, 10-game pool)",
        fontsize=10,
        color=THEME.text_primary,
        x=0.01,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0.1, 1, 0.95))
    figure.savefig(RESULTS / "levers_frontier.png", facecolor=THEME.surface)
    plt.close(figure)


if __name__ == "__main__":
    main()
