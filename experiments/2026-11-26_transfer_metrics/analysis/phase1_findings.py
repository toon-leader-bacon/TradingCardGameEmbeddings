"""Phase 1 (TEST pass) checks the design named, from
results/encoder_summary_test_pass.csv, into results/phase1_*.csv:

- phase1_deck_only.csv: H1's shared-method check. Rho of each candidate
  with Gundam's deck-only panel (completion, intruder, deck AUC, log deck
  count: no ridge-probed card fields), all and competitive, with the
  config bootstrap.
- phase1_spread.csv: P6. Each deck family's competitive spread (max - min)
  over its seed SD (the five batch-0 base seeds).
- phase1_frozen_vs_trained.csv: P7 and the controls. Frozen mean, the
  untrained heads and the best and median checkpoint on each family.
- phase1_combinations.csv: candidate combinations for the freeze (mean
  rank of two or three measures), against the TEST panels, all and
  competitive. TRAIN -> TEST and trained -> unseen only: allowed by the
  design (Phase 2); nothing here reads VALIDATION.
- phase1_spurs.csv: E1 (each tap against its own head's output) and E4
  (each concatenation against its head and the frozen mean).

    python experiments/2026-11-26_transfer_metrics/analysis/phase1_findings.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import INCUMBENT, bootstrap_rhos, populations  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
SUMMARY = RESULTS / "encoder_summary_test_pass.csv"
DECK_ONLY = (
    "gundam.test.completion",
    "gundam.test.intruder",
    "gundam.test.deck_auc",
    "gundam.test.inference",
)
CANDIDATES = (
    INCUMBENT,
    "cards.train.retention",
    "cards.test.retention",
    "cards.train.retention_few_shot",
    "cards.test.retention_few_shot",
    "cards.train.inference",
    "cards.test.inference",
    "cards.train.cka_frozen",
    "cards.test.cka_frozen",
    "cards.train.knn_overlap_frozen",
    "cards.test.knn_overlap_frozen",
    "cards.train.effective_rank",
    "cards.test.effective_rank",
    "cards.test.between_game_share",
    "cards.test.uniformity",
    "cards.test.completion",
    "cards.test.intruder",
    "cards.test.rarity_tier_neighbour",
)
FAMILY_COLUMNS = (
    "cards.test.deck_auc",
    "cards.test.completion",
    "cards.test.intruder",
    "cards.test.retention",
    "cards.test.inference",
    "game.test.deck_auc",
    "game.test.completion",
    "game.test.intruder",
    "game.test.retention",
    "game.test.inference",
    "cards.test.rarity_tier_neighbour",
)


def deck_only_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Candidates against Gundam's deck-only panel."""
    rng = np.random.default_rng(0)
    rows = []
    for name, population in populations(table).items():
        if name.endswith("no_outdim"):
            continue
        frame = population.copy()
        frame["gundam.test.deck_panel"] = frame[list(DECK_ONLY)].rank().mean(axis=1)
        measures = [m for m in CANDIDATES if frame[m].notna().all()]
        draws = bootstrap_rhos(frame, measures, "gundam.test.deck_panel", rng)
        target = rankdata(frame["gundam.test.deck_panel"])
        for i, measure in enumerate(measures):
            rho = float(np.corrcoef(rankdata(frame[measure]), target)[0, 1])
            diff = draws[:, i] - draws[:, measures.index(INCUMBENT)]
            rows.append(
                {
                    "population": name,
                    "n": len(frame),
                    "measure": measure,
                    "rho": rho,
                    "rho_lo": np.nanpercentile(draws[:, i], 2.5),
                    "rho_hi": np.nanpercentile(draws[:, i], 97.5),
                    "diff_lo": np.nanpercentile(diff, 2.5),
                    "diff_hi": np.nanpercentile(diff, 97.5),
                }
            )
    return pd.DataFrame(rows).round(4)


def spread_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Competitive spread over the base seeds' SD, per family."""
    competitive = populations(table)["competitive"]
    seeds = table[table.index.str.match(r"^batch0/base_s\d$")]
    rows = []
    for column in FAMILY_COLUMNS:
        sd = seeds[column].std()
        spread = competitive[column].max() - competitive[column].min()
        rows.append(
            {
                "family": column,
                "competitive_spread": spread,
                "base_seed_sd": sd,
                "spread_over_sd": spread / sd,
            }
        )
    return pd.DataFrame(rows).round(4)


def frozen_vs_trained_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Controls against the checkpoints, per family."""
    checkpoints = table[table.kind == "checkpoint"]
    rows = []
    for column in FAMILY_COLUMNS + (INCUMBENT,):
        row = {"family": column, "frozen_mean": table.loc["frozen_mean", column]}
        for label in (
            "untrained_base",
            "untrained_depth12",
            "untrained_width1024_depth12",
        ):
            row[label] = table.loc[label, column]
        row["checkpoint_median"] = checkpoints[column].median()
        row["checkpoint_max"] = checkpoints[column].max()
        row["checkpoint_argmax"] = checkpoints[column].idxmax()
        row["checkpoints_above_frozen"] = int(
            (checkpoints[column] > row["frozen_mean"]).sum()
        )
        rows.append(row)
    return pd.DataFrame(rows).round(4)


COMBINATIONS = {
    "incumbent + train.retention": (INCUMBENT, "cards.train.retention"),
    "incumbent + test.retention": (INCUMBENT, "cards.test.retention"),
    "incumbent + train.retention + test.cka_frozen": (
        INCUMBENT,
        "cards.train.retention",
        "cards.test.cka_frozen",
    ),
    "train.retention + test.cka_frozen": (
        "cards.train.retention",
        "cards.test.cka_frozen",
    ),
}
COMBINATION_OUTCOMES = (
    "cards.test.panel",
    "game.test.panel",
    "gundam.test.deck_panel",
    "game.test.retention",
)


def combination_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Single measures and mean-rank combinations against the TEST panels."""
    rows = []
    for name, population in populations(table).items():
        if name.endswith("no_outdim"):
            continue
        frame = population.copy()
        frame["gundam.test.deck_panel"] = frame[list(DECK_ONLY)].rank().mean(axis=1)
        candidates = {
            m: frame[m].rank()
            for m in (
                INCUMBENT,
                "cards.train.retention",
                "cards.test.retention",
                "cards.test.cka_frozen",
            )
        }
        for label, parts in COMBINATIONS.items():
            candidates[label] = frame[list(parts)].rank().mean(axis=1)
        for label, score in candidates.items():
            row = {"population": name, "n": len(frame), "candidate": label}
            for outcome in COMBINATION_OUTCOMES:
                row[outcome] = float(
                    np.corrcoef(rankdata(score), rankdata(frame[outcome]))[0, 1]
                )
            rows.append(row)
    return pd.DataFrame(rows).round(4)


def spur_rows(table: pd.DataFrame) -> pd.DataFrame:
    """E1 taps and E4 concatenations against their heads and the frozen mean."""
    columns = (
        INCUMBENT,
        "cards.test.retention",
        "game.test.retention",
        "game.test.deck_auc",
        "game.test.completion",
        "game.test.inference",
        "cards.test.inference",
    )
    rows = []
    for label in table.index[table.kind.isin(["e1_tap", "e4_concat"])]:
        run = label.split(":", 1)[1].split("@")[0]
        row = {"encoder": label, "head": run}
        for column in columns:
            row[column] = table.loc[label, column]
            row[f"{column} - head"] = table.loc[label, column] - table.loc[run, column]
            row[f"{column} - frozen"] = (
                table.loc[label, column] - table.loc["frozen_mean", column]
            )
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def main() -> None:
    table = pd.read_csv(SUMMARY, index_col=0)
    deck_only_rows(table).to_csv(RESULTS / "phase1_deck_only.csv", index=False)
    spread_rows(table).to_csv(RESULTS / "phase1_spread.csv", index=False)
    frozen_vs_trained_rows(table).to_csv(
        RESULTS / "phase1_frozen_vs_trained.csv", index=False
    )
    spur_rows(table).to_csv(RESULTS / "phase1_spurs.csv", index=False)
    combination_rows(table).to_csv(RESULTS / "phase1_combinations.csv", index=False)


if __name__ == "__main__":
    main()
