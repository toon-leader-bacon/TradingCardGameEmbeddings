"""What the knob sweeps' own per-round numbers already say about transfer,
before any new scoring: Spearman correlations across the final round of
every knob-sweeps run (results/probes.csv of 2026-11-22_resident_knob_sweeps),
into results/prior_correlations.csv and results/prior_capacity.csv.

- Each recorded per-round measure (trained-game macro means, Gundam's
  label-free scalars, TEST loss) against Gundam deck AUC, over all runs
  and over the competitive runs (the incumbent within 0.03 of the best). The incumbent is the parent's ranking statistic, `rank_stat`
  (cold-start deck AUC, 13 trained games without Dominion); the
  competitive set is defined on it (NOTEBOOK.md, Aim).
- Trained-game deck AUC against the cold-start view (held-out anchors).
- Gundam deck AUC's seed spread over the five base seeds (batch 0).
- The capacity runs (base seeds, width and depth probes): trained, cold-
  start and Gundam deck AUC side by side.

Uses only TEST-tier numbers already on file; Gwent is not read.

    python experiments/2026-11-26_transfer_metrics/analysis/prior_correlations.py
"""

from pathlib import Path

import pandas as pd

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
PROBES = (
    EXPERIMENT.parent / "2026-11-22_resident_knob_sweeps" / "results" / "probes.csv"
)
COMPETITIVE_MARGIN = 0.03
TARGET = "gundam.deck_auc.all"
INCUMBENT = "rank_stat"
MEASURES = (
    INCUMBENT,
    "mean.deck_auc.all",
    "mean.deck_auc.heldout_anchor",
    "mean.effective_rank",
    "mean.mean_cosine",
    "gundam.effective_rank",
    "gundam.mean_cosine",
    "test_loss_norm",
)


def final_rounds(probes: pd.DataFrame) -> pd.DataFrame:
    """Each (batch, probe)'s last recorded round."""
    ordered = probes.sort_values("round_index")
    return ordered.groupby(["batch", "probe"]).tail(1).reset_index(drop=True)


def correlation_rows(final: pd.DataFrame) -> list[dict[str, object]]:
    """Spearman of each measure with Gundam deck AUC, all and competitive,
    plus trained against cold-start deck AUC."""
    best = final[INCUMBENT].max()
    competitive = final[final[INCUMBENT] >= best - COMPETITIVE_MARGIN]
    rows: list[dict[str, object]] = []
    for name, frame in (("all", final), ("competitive", competitive)):
        for measure in MEASURES:
            rho = frame[measure].corr(frame[TARGET], method="spearman")
            rows.append(
                {
                    "population": name,
                    "n": len(frame),
                    "measure": measure,
                    "target": TARGET,
                    "spearman": round(rho, 3),
                }
            )
        rho = frame["mean.deck_auc.all"].corr(
            frame["mean.deck_auc.heldout_anchor"], method="spearman"
        )
        rows.append(
            {
                "population": name,
                "n": len(frame),
                "measure": "mean.deck_auc.all",
                "target": "mean.deck_auc.heldout_anchor",
                "spearman": round(rho, 3),
            }
        )
    base = final[final["batch"] == "batch0"][TARGET]
    rows.append(
        {
            "population": "batch0 base seeds",
            "n": len(base),
            "measure": f"{TARGET} sd",
            "target": "",
            "spearman": round(base.std(), 4),
        }
    )
    rows.append(
        {
            "population": "all",
            "n": len(final),
            "measure": f"{TARGET} min..max",
            "target": "",
            "spearman": f"{final[TARGET].min():.3f}..{final[TARGET].max():.3f}",
        }
    )
    rows.append(
        {
            "population": "competitive",
            "n": len(competitive),
            "measure": "mean.deck_auc.all min..max",
            "target": "",
            "spearman": (
                f"{competitive['mean.deck_auc.all'].min():.3f}.."
                f"{competitive['mean.deck_auc.all'].max():.3f}"
            ),
        }
    )
    rows.append(
        {
            "population": "competitive",
            "n": len(competitive),
            "measure": f"{INCUMBENT} min..max",
            "target": "",
            "spearman": (
                f"{competitive[INCUMBENT].min():.3f}..{competitive[INCUMBENT].max():.3f}"
            ),
        }
    )
    return rows


def capacity_table(final: pd.DataFrame) -> pd.DataFrame:
    """Base seeds and the width / depth probes, by trained deck AUC."""
    chosen = final[final["probe"].str.contains("base_s|depth|width")].copy()
    chosen["gap"] = chosen["mean.deck_auc.all"] - chosen["mean.deck_auc.heldout_anchor"]
    columns = [
        "batch",
        "probe",
        "mean.deck_auc.all",
        "mean.deck_auc.heldout_anchor",
        "gap",
        TARGET,
    ]
    return chosen[columns].sort_values("mean.deck_auc.all").round(4)


def main() -> None:
    final = final_rounds(pd.read_csv(PROBES))
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(correlation_rows(final)).to_csv(
        RESULTS / "prior_correlations.csv", index=False
    )
    capacity_table(final).to_csv(RESULTS / "prior_capacity.csv", index=False)
    print(pd.read_csv(RESULTS / "prior_correlations.csv").to_string())


if __name__ == "__main__":
    main()
