"""Q6's tables and verdict inputs, from the same scores file as Q5
(data/runs/2026-11-27_card_granularity/q5/scores.csv). NOTEBOOK.md, Aim
(Q6) and Method (Q6); every rule here was written before any Q6 run:

- each Q6 arm against its control's 3 seeds: the multi-query arms
  (field_mq4, field_mq8) and field_mq4_tied against field_attn; the slot
  arms and field_xf2 against field_meanpool;
- SD = max(control 3-seed SD, 0.00354); one seed passes at a gap over
  2 SD sqrt(4/3), a 3-seed mean over 2 SD sqrt(2/3);
- two arm-against-arm tests on 3-seed means, at 2 SD sqrt(2/3) (SD of the
  arms' control): field_mq4 and field_mq8 against field_mq4_tied
  (capacity), field_slots_dense against field_slots_flat (density widths);
- Q6 follow-up (2026-11-29): field_slots_shuffled against field_meanpool,
  and field_slots_flat against field_slots_shuffled (cross-game alignment).

Writes results/q6_arms.csv, results/q6_tests.csv and results/q6_arms.png.

    python experiments/2026-11-27_card_granularity/analysis/summarise_q6.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from summarise_q5 import FLOORS, PRIMARY, RESULTS, SCORES, arm_table  # noqa: E402

CONTROL_OF = {
    "field_mq4": "field_attn",
    "field_mq8": "field_attn",
    "field_mq4_tied": "field_attn",
    "field_slots_dense": "field_meanpool",
    "field_slots_flat": "field_meanpool",
    "field_xf2": "field_meanpool",
    "field_slots_shuffled": "field_meanpool",  # Q6 follow-up
}
PAIRS = (("field_mq4", "field_mq4_tied"), ("field_mq8", "field_mq4_tied"),
         ("field_slots_dense", "field_slots_flat"),
         ("field_slots_flat", "field_slots_shuffled"))  # Q6 follow-up: cross-game alignment
SHOWN = ("card_mean", "field_meanpool", "field_attn", "valuekey_attn") + tuple(CONTROL_OF)
COLUMNS = ["pool.heldout_auc", "u5.deck_auc", "gundam.deck_auc", "u5.completion", "pool.completion"]


def seeds_of(table: pd.DataFrame, config: str) -> pd.DataFrame:
    return table[table.config == config]


def control_sd(table: pd.DataFrame, config: str) -> dict:
    control = seeds_of(table, config)
    return {m: max(float(control[m].std(ddof=1)), FLOORS[m]) for m in PRIMARY}


def test_row(label, arm, metric, value, reference, sd, factor, seeds, against) -> dict:
    threshold = 2 * sd * factor
    gap = value - reference
    return {"encoder": label, "arm": arm, "against": against, "metric": metric, "value": value,
            "reference": reference, "gap": gap, "sd": sd, "threshold": threshold,
            "gap_in_thresholds": gap / threshold, "passes": gap > threshold, "falls": gap < -threshold,
            "arm_seeds": seeds}


def tests(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm, control in CONTROL_OF.items():
        runs = seeds_of(table, arm)
        if runs.empty:
            continue
        sd = control_sd(table, control)
        reference = seeds_of(table, control)
        for metric in PRIMARY:
            for label in runs.index:
                rows.append(test_row(label, arm, metric, float(runs.loc[label, metric]),
                                     float(reference[metric].mean()), sd[metric], np.sqrt(4 / 3),
                                     len(runs), control))
            if len(runs) >= 3:
                rows.append(test_row(f"{arm} (3-seed mean)", arm, metric, float(runs[metric].mean()),
                                     float(reference[metric].mean()), sd[metric], np.sqrt(2 / 3),
                                     len(runs), control))
    for arm, other in PAIRS:
        runs, others = seeds_of(table, arm), seeds_of(table, other)
        if len(runs) >= 3 and len(others) >= 3:
            sd = control_sd(table, CONTROL_OF[arm])
            for metric in PRIMARY:
                rows.append(test_row(f"{arm} vs {other} (3-seed means)", arm, metric,
                                     float(runs[metric].mean()), float(others[metric].mean()),
                                     sd[metric], np.sqrt(2 / 3), len(runs), other))
    return pd.DataFrame(rows)


def arm_summary(table: pd.DataFrame) -> pd.DataFrame:
    part = table[table.config.isin(SHOWN)]
    grouped = part.groupby("config")[COLUMNS]
    summary = grouped.mean().add_suffix(".mean").join(grouped.std(ddof=1).add_suffix(".sd"))
    summary["seeds"] = part.groupby("config").size()
    frozen = table[table.kind == "frozen"]
    if not frozen.empty:
        summary.loc["frozen_mean", [f"{c}.mean" for c in COLUMNS]] = frozen[COLUMNS].iloc[0].values
    return summary.loc[[c for c in SHOWN + ("frozen_mean",) if c in summary.index]]


def plot(summary: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    names = [n for n in summary.index if n != "frozen_mean"]
    for axis, metric, title in ((axes[0], "pool.heldout_auc", "pool games, unseen cards"),
                                (axes[1], "u5.deck_auc", "U5 unseen games (deck AUC)"),
                                (axes[2], "gundam.deck_auc", "Gundam (clean unseen game)")):
        means = summary.loc[names, f"{metric}.mean"]
        errors = summary.loc[names, f"{metric}.sd"].fillna(0)
        colours = ["#888888" if n in ("card_mean", "field_meanpool", "field_attn", "valuekey_attn") else "#2a6fbb"
                   for n in names]
        axis.barh(range(len(names)), means, xerr=errors, color=colours)
        axis.set_yticks(range(len(names)), [f"{n} ({int(summary.loc[n, 'seeds'])})" for n in names], fontsize=8)
        axis.set_xlim(min(means) - 0.01, max(means) + 0.01)
        if metric != "pool.heldout_auc" and "frozen_mean" in summary.index:
            axis.axvline(summary.loc["frozen_mean", f"{metric}.mean"], color="#e8a33d", linestyle="--",
                         label="frozen mean")
            axis.legend(fontsize=7)
        axis.set_title(title, fontsize=9)
        axis.invert_yaxis()
    figure.suptitle("Q6: fields kept apart past the pool (grey: Q5 arms; bars = seed mean, whiskers = seed SD)")
    figure.tight_layout()
    figure.savefig(RESULTS / "q6_arms.png", dpi=150)


def main() -> None:
    table = arm_table(pd.read_csv(SCORES))
    summary = arm_summary(table)
    summary.to_csv(RESULTS / "q6_arms.csv")
    tests(table).to_csv(RESULTS / "q6_tests.csv", index=False)
    plot(summary)


if __name__ == "__main__":
    main()
