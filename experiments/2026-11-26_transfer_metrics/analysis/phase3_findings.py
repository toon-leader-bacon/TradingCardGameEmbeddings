"""Phase 3 (the one VALIDATION pass) checks the freeze named (NOTEBOOK.md
Log, 2026-11-26 23:25), from results/encoder_summary_test_pass_validation_pass.csv,
into results/phase3_*.csv:

- phase3_bar.csv: the primary measure and the incumbent against the Gwent
  panel and the trained games' VALIDATION panel, competitive and all,
  with bootstrap intervals and the paired difference.
- phase3_h1.csv: H1's refutation tests: TEST-tier T4 retention against
  the incumbent and against each label-free measure (paired intervals of
  label-free minus T4), on the unseen-game panel at TEST and the Gwent
  panel at VALIDATION; and on Gwent's deck-only panel (completion,
  intruder, deck AUC).
- phase3_families.csv: each candidate against each Gwent family.
- phase3_frozen_vs_trained.csv: the controls and checkpoints on Gwent
  and on the trained games' VALIDATION split.
- phase3_t1_finalists.csv: effective rank (TEST) against the Gwent panel
  with and without the parent's 8 Gwent finalists (the T1 lead came from
  their numbers; Known confounds).

    python experiments/2026-11-26_transfer_metrics/analysis/phase3_findings.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import (  # noqa: E402
    INCUMBENT,
    PRIMARY,
    bootstrap_rhos,
    populations,
    with_panels,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
SUMMARY = RESULTS / "encoder_summary_test_pass_validation_pass.csv"
T4 = "cards.test.retention"
LABEL_FREE = (
    "cards.test.cka_frozen",
    "cards.test.knn_overlap_frozen",
    "cards.test.effective_rank",
    "cards.test.spectrum_alpha",
    "cards.test.uniformity",
    "cards.test.between_game_share",
)
GWENT_DECK_ONLY = (
    "gwent.validation.completion",
    "gwent.validation.intruder",
    "gwent.validation.deck_auc",
)
CANDIDATES = (
    PRIMARY,
    INCUMBENT,
    "cards.train.retention",
    T4,
    "game.test.retention",
    "gundam.test.panel",
    "p5.test.retention_and_gundam_panel",
    *LABEL_FREE,
    "cards.train.cka_frozen",
    "cards.test.completion",
)
GWENT_FAMILIES = (
    "gwent.validation.completion",
    "gwent.validation.intruder",
    "gwent.validation.deck_auc",
    "gwent.validation.retention",
    "gwent.validation.inference",
)


def _rho(a: pd.Series, b: pd.Series) -> float:
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def paired_rows(table, measures, reference, outcome, label):
    """rho of each measure with outcome, and the paired bootstrap interval
    of (measure - reference), per population."""
    rng = np.random.default_rng(0)
    rows = []
    for name, population in populations(table).items():
        if name.endswith("no_outdim"):
            continue
        frame = population.copy()
        if outcome == "gwent.validation.deck_panel":
            frame[outcome] = frame[list(GWENT_DECK_ONLY)].rank().mean(axis=1)
        used = [m for m in measures if frame[m].notna().all()]
        draws = bootstrap_rhos(frame, used, outcome, rng)
        base = draws[:, used.index(reference)]
        for i, measure in enumerate(used):
            diff = draws[:, i] - base
            rows.append(
                {
                    "check": label,
                    "population": name,
                    "n": len(frame),
                    "outcome": outcome,
                    "measure": measure,
                    "reference": reference,
                    "rho": _rho(frame[measure], frame[outcome]),
                    "rho_lo": np.nanpercentile(draws[:, i], 2.5),
                    "rho_hi": np.nanpercentile(draws[:, i], 97.5),
                    "diff_lo": np.nanpercentile(diff, 2.5),
                    "diff_hi": np.nanpercentile(diff, 97.5),
                }
            )
    return rows


def family_rows(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, population in populations(table).items():
        if name.endswith("no_outdim"):
            continue
        for measure in CANDIDATES:
            row = {"population": name, "measure": measure}
            for family in GWENT_FAMILIES:
                row[family] = _rho(population[measure], population[family])
            rows.append(row)
    return pd.DataFrame(rows).round(4)


def frozen_rows(table: pd.DataFrame) -> pd.DataFrame:
    checkpoints = table[table.kind == "checkpoint"]
    columns = [
        *GWENT_FAMILIES,
        "cards.validation.deck_auc",
        "cards.validation.completion",
        "cards.validation.intruder",
        "cards.validation.retention",
        "cards.validation.inference",
        INCUMBENT,
    ]
    rows = []
    for column in columns:
        frozen = table.loc["frozen_mean", column]
        rows.append(
            {
                "family": column,
                "frozen_mean": frozen,
                "untrained_base": table.loc["untrained_base", column],
                "checkpoint_median": checkpoints[column].median(),
                "checkpoint_max": checkpoints[column].max(),
                "checkpoint_argmax": checkpoints[column].idxmax(),
                "checkpoints_above_frozen": int((checkpoints[column] > frozen).sum()),
                "base_seed_sd": table.loc[
                    table.index.str.match(r"^batch0/base_s\d$"), column
                ].std(),
                "e1_tap_max": table[table.kind == "e1_tap"][column].max(),
                "e1_taps_above_frozen": int(
                    (table[table.kind == "e1_tap"][column] > frozen).sum()
                ),
                "e4_concat_max": table[table.kind == "e4_concat"][column].max(),
                "e4_above_frozen": int(
                    (table[table.kind == "e4_concat"][column] > frozen).sum()
                ),
            }
        )
    return pd.DataFrame(rows).round(4)


# the parent's finalists (its eval_final.csv), as this population labels them
FINALISTS = (
    "batch0/base_s0",
    "batch2/depth12",
    "batch3/depth12_s1",
    "batch3/decks_only_depth12",
    "batch3/decks_only_depth12_s1",
    "batch4/self_2to1_depth12",
    "batch4/self_2to1_depth12_s1",
    "batch4/width1024_depth12",
)


def finalist_rows(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, population in populations(table).items():
        if name.endswith("no_outdim"):
            continue
        for without in (False, True):
            frame = population
            if without:
                frame = with_panels(
                    population.drop([f for f in FINALISTS if f in population.index])
                )
            rows.append(
                {
                    "population": name,
                    "finalists": "excluded" if without else "included",
                    "n": len(frame),
                    "rho": _rho(
                        frame["cards.test.effective_rank"],
                        frame["game.validation.panel"],
                    ),
                }
            )
    return pd.DataFrame(rows).round(4)


def main() -> None:
    table = pd.read_csv(SUMMARY, index_col=0)
    bar = []
    for outcome in ("game.validation.panel", "cards.validation.panel"):
        bar += paired_rows(table, [PRIMARY, INCUMBENT], INCUMBENT, outcome, "bar")
    pd.DataFrame(bar).round(4).to_csv(RESULTS / "phase3_bar.csv", index=False)
    h1 = []
    for outcome in ("game.test.panel", "game.validation.panel"):
        h1 += paired_rows(
            table, [T4, INCUMBENT, *LABEL_FREE], T4, outcome, "label-free minus T4"
        )
    h1 += paired_rows(
        table,
        [T4, INCUMBENT, *LABEL_FREE],
        INCUMBENT,
        "game.validation.panel",
        "minus incumbent",
    )
    h1 += paired_rows(
        table,
        [T4, INCUMBENT, PRIMARY, "cards.train.retention", *LABEL_FREE],
        INCUMBENT,
        "gwent.validation.deck_panel",
        "Gwent deck-only, minus incumbent",
    )
    pd.DataFrame(h1).round(4).to_csv(RESULTS / "phase3_h1.csv", index=False)
    family_rows(table).to_csv(RESULTS / "phase3_families.csv", index=False)
    frozen_rows(table).to_csv(RESULTS / "phase3_frozen_vs_trained.csv", index=False)
    finalist_rows(table).to_csv(RESULTS / "phase3_t1_finalists.csv", index=False)


if __name__ == "__main__":
    main()
