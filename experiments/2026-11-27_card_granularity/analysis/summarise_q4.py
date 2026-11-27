"""Q4's tables from data/runs/2026-11-27_card_granularity/q4/ (scores.csv
and fits_<arm>.csv). NOTEBOOK.md, Aim Q4: the verdict compares
field_concat with card_mean on the held-out-anchor deck AUC (TEST decks),
macro over the 14 teacher games (>= 0.01 and >= 10 of 14 games) and with
card_mmm (>= 0.005).

Writes results/probe_by_granularity.csv (arm x game: R^2 out of fold,
lambda, width, deck AUC all / held-out anchor, completion, intruder),
results/probe_by_granularity_summary.csv (per arm: macro means, games
above card_mean, gaps) and results/probe_by_granularity.png.

    python experiments/2026-11-27_card_granularity/analysis/summarise_q4.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
Q4 = Path("data/runs/2026-11-27_card_granularity/q4")
COLUMNS = {
    ("deck_auc", "heldout_anchor", "auc"): "heldout_auc",
    ("deck_auc", "all", "auc"): "deck_auc",
    ("completion", "completion", "recall_at_10"): "completion",
    ("intruder", "intruder", "auc"): "intruder",
}
CONTROL = "card_mean"


def main() -> None:
    scores = pd.read_csv(Q4 / "scores.csv")
    scores = scores[scores.tier == "test"]
    keyed = scores.assign(metric=[COLUMNS.get((f, t, s)) for f, t, s in
                                  zip(scores.family, scores.task, scores.scalar)])
    keyed = keyed[keyed.metric.notna()]
    wide = keyed.pivot_table(index=["encoder", "game"], columns="metric", values="value").reset_index()
    fits = pd.concat([pd.read_csv(p) for p in sorted(Q4.glob("fits_*.csv"))])
    table = wide.merge(fits.rename(columns={"arm": "encoder"}), on=["encoder", "game"], how="left")
    table = table.rename(columns={"encoder": "arm"})
    table.to_csv(RESULTS / "probe_by_granularity.csv", index=False)

    control = table[table.arm == CONTROL].set_index("game")
    rows = []
    for arm, group in table.groupby("arm"):
        group = group.set_index("game")
        common = group.index.intersection(control.index)
        gap = group.loc[common, "heldout_auc"] - control.loc[common, "heldout_auc"]
        rows.append({
            "arm": arm, "games": len(group),
            **{f"macro.{m}": group[m].mean() for m in ("heldout_auc", "deck_auc", "completion", "intruder", "r2_out_of_fold")},
            "macro.heldout_auc_without_dominion": group.drop(index="dominion", errors="ignore")["heldout_auc"].mean(),
            "gap_heldout_vs_card_mean": gap.mean(),
            "games_above_card_mean": int((gap > 0).sum()),
            "mean_width": group["width"].mean(),
        })
    summary = pd.DataFrame(rows).set_index("arm")
    if "card_mmm" in summary.index:
        summary["gap_heldout_vs_card_mmm"] = summary["macro.heldout_auc"] - summary.loc["card_mmm", "macro.heldout_auc"]
    summary.to_csv(RESULTS / "probe_by_granularity_summary.csv")

    pivot = table.pivot_table(index="game", columns="arm", values="heldout_auc")
    order = [a for a in ("card_mean", "card_mmm", "field_mean", "field_tokmean", "field_concat", "value_concat") if a in pivot]
    figure, axis = plt.subplots(figsize=(11, 5))
    width = 0.8 / len(order)
    for i, arm in enumerate(order):
        axis.bar([x + i * width for x in range(len(pivot))], pivot[arm], width=width, label=arm)
    axis.set_xticks([x + 0.4 - width / 2 for x in range(len(pivot))], pivot.index, rotation=40, ha="right", fontsize=8)
    axis.set_ylim(max(0.4, pivot.min().min() - 0.05), 1.0)
    axis.set_ylabel("held-out-anchor deck AUC (unseen cards)")
    axis.set_title("Q4: ridge from frozen X to the TRAIN teacher, scored on TEST decks (0.5 = chance)")
    axis.legend(fontsize=7, ncol=3)
    figure.tight_layout()
    figure.savefig(RESULTS / "probe_by_granularity.png", dpi=150)


if __name__ == "__main__":
    main()
