"""Q7's tables and verdict inputs (the field-set encoder's shape), from the
same scores file as Q5 and Q6 (data/runs/2026-11-27_card_granularity/q5/scores.csv).
NOTEBOOK.md, Aim (Q7) and Method (Q7); every rule here was written before
any Q7 run:

- each Q7 arm (field_sa_mean, field_sa_mq8, field_mq8_sa, and the
  capacity control field_saself_mq8) against field_mq8's 3 seeds (Q6):
  per seed at 2 SD sqrt(4/3) (the re-seed screen), and on 3-seed means at
  2 SD sqrt(2/3);
- SD = max(field_mq8's 3-seed SD, 0.00354);
- arm-against-arm tests on 3-seed means at 2 SD sqrt(2/3):
  field_sa_mq8 against field_saself_mq8 (H7a: message passing at equal
  parameters) and against field_sa_mean (H7b: the readout), both with
  field_mq8's SD; field_sa_mean against field_xf2 (the width, 768 against
  256; exploratory) with field_meanpool's SD, field_xf2's control.

Writes results/q7_arms.csv, results/q7_tests.csv, results/q7_secondary.csv and
results/q7_arms.png (bars against field_mq8's mean, shaded by the one-seed
threshold).

    PYTHONPATH="experiments/2026-11-27_card_granularity/analysis" \
        python experiments/2026-11-27_card_granularity/analysis/summarise_q7.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from q6_secondary import secondary_table
from summarise_q5 import RESULTS, SCORES, arm_table
from summarise_q6 import COLUMNS, control_sd, seeds_of, test_row

CONTROL = "field_mq8"
ARMS = ("field_sa_mean", "field_sa_mq8", "field_mq8_sa", "field_saself_mq8")
PAIRS = (("field_sa_mq8", "field_saself_mq8", CONTROL), ("field_sa_mq8", "field_sa_mean", CONTROL),
         ("field_sa_mean", "field_xf2", "field_meanpool"))
SHOWN = ("field_meanpool", "field_mq8", "field_xf2", "field_slots_dense") + ARMS
FACTOR = np.sqrt(2 / 3)
ONE_SEED = np.sqrt(4 / 3)


def tests(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    reference = seeds_of(table, CONTROL)
    sd = control_sd(table, CONTROL)
    for arm in ARMS:
        runs = seeds_of(table, arm)
        for metric in sd:
            for label in runs.index:
                rows.append(test_row(label, arm, metric, float(runs.loc[label, metric]),
                                     float(reference[metric].mean()), sd[metric], ONE_SEED, len(runs), CONTROL))
            if len(runs) < 3:
                continue
            rows.append(test_row(f"{arm} (3-seed mean)", arm, metric, float(runs[metric].mean()),
                                 float(reference[metric].mean()), sd[metric], FACTOR, len(runs), CONTROL))
    for arm, other, sd_of in PAIRS:
        runs, others = seeds_of(table, arm), seeds_of(table, other)
        if len(runs) >= 3 and len(others) >= 3:
            pair_sd = control_sd(table, sd_of)
            for metric in pair_sd:
                rows.append(test_row(f"{arm} vs {other} (3-seed means)", arm, metric, float(runs[metric].mean()),
                                     float(others[metric].mean()), pair_sd[metric], FACTOR, len(runs), other))
    return pd.DataFrame(rows)


def arm_summary(table: pd.DataFrame) -> pd.DataFrame:
    part = table[table.config.isin(SHOWN)]
    grouped = part.groupby("config")[COLUMNS]
    summary = grouped.mean().add_suffix(".mean").join(grouped.std(ddof=1).add_suffix(".sd"))
    summary["seeds"] = part.groupby("config").size()
    return summary.loc[[c for c in SHOWN if c in summary.index]]


def plot(summary: pd.DataFrame, table: pd.DataFrame) -> None:
    sd = control_sd(table, CONTROL)
    frozen = table[table.kind == "frozen"]
    names = list(summary.index)
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, metric, title in ((axes[0], "pool.heldout_auc", "pool games, unseen cards"),
                                (axes[1], "u5.deck_auc", "U5 unseen games (deck AUC)"),
                                (axes[2], "gundam.deck_auc", "Gundam (clean unseen game)")):
        means = summary.loc[names, f"{metric}.mean"]
        errors = summary.loc[names, f"{metric}.sd"].fillna(0)
        colours = ["#2a6fbb" if n in ARMS else "#888888" for n in names]
        axis.barh(range(len(names)), means, xerr=errors, color=colours)
        axis.set_yticks(range(len(names)), [f"{n} ({int(summary.loc[n, 'seeds'])})" for n in names], fontsize=8)
        reference = summary.loc[CONTROL, f"{metric}.mean"]
        axis.axvline(reference, color="#333333", linewidth=0.8)
        if metric in sd:
            half = 2 * sd[metric] * ONE_SEED
            axis.axvspan(reference - half, reference + half, color="#333333", alpha=0.08,
                         label="field_mq8 ± one-seed threshold")
        if metric != "pool.heldout_auc" and not frozen.empty:
            axis.axvline(float(frozen[metric].iloc[0]), color="#e8a33d", linestyle="--", label="frozen mean")
        axis.legend(fontsize=7)
        axis.set_xlim(min(means) - 0.02, max(means) + 0.02)
        axis.set_title(title, fontsize=9)
        axis.invert_yaxis()
    figure.suptitle("Q7: the field-set encoder's shape (blue: Q7 arms, 1 SA block; grey: Q6 arms; "
                    "bars = seed mean, whiskers = seed SD; (n) = seeds)")
    figure.tight_layout()
    figure.savefig(RESULTS / "q7_arms.png", dpi=150)


def main() -> None:
    scores = pd.read_csv(SCORES)
    table = arm_table(scores)
    summary = arm_summary(table)
    summary.to_csv(RESULTS / "q7_arms.csv")
    plot(summary, table)
    tests(table).to_csv(RESULTS / "q7_tests.csv", index=False)
    secondary_table(scores, SHOWN + ("frozen_mean",)).to_csv(RESULTS / "q7_secondary.csv", index=False)


if __name__ == "__main__":
    main()
