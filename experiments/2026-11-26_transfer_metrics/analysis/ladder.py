"""From a pass's scores.csv to one summary row per encoder and the
ladder's correlations (NOTEBOOK.md, "Rungs and analysis").

Summary (results/encoder_summary_<pass>.csv): per encoder, every
candidate measure and every outcome family, each a macro mean over the
games that have it (deck families without Dominion), plus each panel's
mean rank.

Ladder (results/ladder_<pass>.csv): Spearman rho of each measure with each
outcome, over all checkpoints, the competitive set, and both without the
output-dimension probes; a 95% bootstrap interval resampling configs; the
paired difference against the incumbent; and the noise ceiling from the
configs with two or more seeds.

    python experiments/2026-11-26_transfer_metrics/analysis/ladder.py --name pilot --pass test
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
RUNS = Path("data/runs/2026-11-26_transfer_metrics")
DECK_EXCLUDED = {"dominion"}
UNSEEN_TEST = {"gundam", "riftbound", "union_arena"}
TRAINED_EXCLUDED_FROM_MEANS = {"trained"}
COMPETITIVE_MARGIN = 0.03
OUT_DIM_PROBE = r"^batch2/out\d+$"
INCUMBENT = "incumbent"
DRAWS = 1000
SEED = 0
FAMILIES = ("completion", "intruder", "deck_auc", "retention", "inference")


def summary_table(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per encoder: measures and outcome families (wide).

    Inputs: scores (a pass's scores.csv).
    Output: DataFrame indexed by encoder, with config and kind columns.
    Side effects: none. Exceptions: KeyError for a malformed file.
    """
    scores = scores.assign(value=pd.to_numeric(scores["value"], errors="coerce"))
    trained = scores[~scores.game.isin(UNSEEN_TEST | {"gwent", "trained"})]
    unseen = scores[scores.game.isin(UNSEEN_TEST | {"gwent"})]
    parts = {
        **_deck_columns(trained, "cards", DECK_EXCLUDED),
        **_probe_columns(trained, "cards"),
        **_geometry_columns(trained, "cards"),
        **_deck_columns(unseen, "game", set()),
        **_probe_columns(unseen, "game"),
        **_geometry_columns(unseen, "game"),
        **_specialisation_columns(scores),
    }
    # each unseen game on its own (the TEST cell is mostly Gundam)
    for game in sorted(unseen.game.unique()):
        alone = unseen[unseen.game == game]
        parts.update({f"{game}.{k.split('.', 1)[1]}": v for k, v in _deck_columns(alone, "game", set()).items()})
        parts.update({f"{game}.{k.split('.', 1)[1]}": v for k, v in _probe_columns(alone, "game").items()})
    table = pd.DataFrame(parts)
    meta = scores.groupby("encoder")[["config", "kind"]].first()
    table = meta.join(table)
    for goal in ("cards", "game"):
        for tier in sorted(scores.tier.unique()):
            columns = [f"{goal}.{tier}.{f}" for f in FAMILIES if f"{goal}.{tier}.{f}" in table]
            if len(columns) >= 2:
                table[f"{goal}.{tier}.panel"] = table[columns].rank(ascending=True).mean(axis=1)
    if "cards.test.deck_auc_cold" in table:
        table[INCUMBENT] = table["cards.test.deck_auc_cold"]
    return table


def _macro(frame: pd.DataFrame, by: list[str]) -> pd.Series:
    """Mean over games of the per-game mean."""
    per_game = frame.groupby(["encoder", *by, "game"]).value.mean()
    return per_game.groupby(["encoder", *by]).mean()


def _deck_columns(frame: pd.DataFrame, goal: str, excluded: set[str]) -> dict[str, pd.Series]:
    """Deck families: deck AUC (all, cold start), completion recall@10 and
    MRR, intruder AUC, deck-mate cosine."""
    frame = frame[~frame.game.isin(excluded)]
    picks = {
        "deck_auc": ("deck_auc", "auc", "all"),
        "deck_auc_cold": ("deck_auc", "auc", "heldout_anchor"),
        "completion": ("completion", "recall_at_10", None),
        "completion_mrr": ("completion", "mrr", None),
        "intruder": ("intruder", "auc", None),
        "deck_mate_cosine": ("alignment", "deck_mate_cosine", None),
    }
    result: dict[str, pd.Series] = {}
    for name, (family, scalar, task) in picks.items():
        chosen = frame[(frame.family == family) & (frame.scalar == scalar)]
        if task is not None:
            chosen = chosen[chosen.task == task]
        for tier, part in chosen.groupby("tier"):
            result[f"{goal}.{tier}.{name}"] = _macro(part, [])
    return result


def _probe_columns(frame: pd.DataFrame, goal: str) -> dict[str, pd.Series]:
    """Retention and inference, full and few-shot, mean over targets
    within a game, then over games."""
    result: dict[str, pd.Series] = {}
    for family in ("retention", "inference"):
        for scalar, suffix in (("full", ""), ("few_shot", "_few_shot")):
            chosen = frame[(frame.family == family) & (frame.scalar == scalar)]
            for tier, part in chosen.groupby("tier"):
                result[f"{goal}.{tier}.{family}{suffix}"] = _macro(part, [])
    return result


def _geometry_columns(frame: pd.DataFrame, goal: str) -> dict[str, pd.Series]:
    """Label-free measures, macro mean over games."""
    result: dict[str, pd.Series] = {}
    chosen = frame[frame.family == "geometry"]
    for (tier, task), part in chosen.groupby(["tier", "task"]):
        result[f"{goal}.{tier}.{task}"] = _macro(part, [])
    return result


def _specialisation_columns(scores: pd.DataFrame) -> dict[str, pd.Series]:
    """The across-game measures (game "trained")."""
    chosen = scores[scores.game == "trained"]
    return {
        f"cards.{tier}.{task}": part.set_index("encoder").value
        for (tier, task), part in chosen.groupby(["tier", "task"])
    }


# ----- correlations -----


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho, NaN rows dropped (NaN with fewer than 5 pairs)."""
    keep = ~(np.isnan(a) | np.isnan(b))
    if keep.sum() < 5:
        return float("nan")
    ra = pd.Series(a[keep]).rank().to_numpy()
    rb = pd.Series(b[keep]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def config_bootstrap(
    table: pd.DataFrame, measure: str, outcome: str, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap draws of rho(measure) and rho(incumbent) with outcome,
    resampling configs with replacement (paired)."""
    configs = table.config.unique()
    groups = {c: table.index[table.config == c] for c in configs}
    rho, base = np.empty(DRAWS), np.empty(DRAWS)
    for i in range(DRAWS):
        drawn = rng.choice(configs, size=len(configs), replace=True)
        rows = table.loc[np.concatenate([groups[c] for c in drawn])]
        rho[i] = spearman(rows[measure].to_numpy(float), rows[outcome].to_numpy(float))
        base[i] = spearman(rows[INCUMBENT].to_numpy(float), rows[outcome].to_numpy(float))
    return rho, base


def reliability(table: pd.DataFrame, column: str) -> float:
    """1 - pooled within-config seed variance / variance over the table."""
    values = table[column].astype(float)
    total = values.var()
    seeded = table.groupby("config")[column].agg(["var", "count"])
    seeded = seeded[seeded["count"] >= 2]
    if seeded.empty or not total or np.isnan(total):
        return float("nan")
    within = float((seeded["var"] * (seeded["count"] - 1)).sum() / (seeded["count"] - 1).sum())
    return max(0.0, 1.0 - within / total)


def populations(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The four populations of every rho: checkpoints, competitive, and
    both without the output-dimension probes."""
    checkpoints = table[table.kind == "checkpoint"]
    best = checkpoints[INCUMBENT].max()
    competitive = checkpoints[checkpoints[INCUMBENT] >= best - COMPETITIVE_MARGIN]
    no_out = ~checkpoints.index.str.match(OUT_DIM_PROBE)
    return {
        "all": checkpoints,
        "competitive": competitive,
        "all_no_outdim": checkpoints[no_out],
        "competitive_no_outdim": competitive[~competitive.index.str.match(OUT_DIM_PROBE)],
    }


def ladder_rows(table: pd.DataFrame, measures: list[str], outcomes: list[str]) -> pd.DataFrame:
    """Every (population, measure, outcome) row of the ladder."""
    rng = np.random.default_rng(SEED)
    rows = []
    for name, population in populations(table).items():
        ceilings = {c: reliability(population, c) for c in measures + outcomes}
        for outcome in outcomes:
            for measure in measures:
                if measure == outcome:
                    continue
                rho = spearman(population[measure].to_numpy(float), population[outcome].to_numpy(float))
                draws, base = config_bootstrap(population, measure, outcome, rng)
                diff = draws - base
                rows.append(
                    {
                        "population": name,
                        "n": len(population),
                        "measure": measure,
                        "outcome": outcome,
                        "rho": rho,
                        "rho_lo": np.nanpercentile(draws, 2.5),
                        "rho_hi": np.nanpercentile(draws, 97.5),
                        "diff_vs_incumbent": rho - spearman(population[INCUMBENT].to_numpy(float), population[outcome].to_numpy(float)),
                        "diff_lo": np.nanpercentile(diff, 2.5),
                        "diff_hi": np.nanpercentile(diff, 97.5),
                        "ceiling": float(np.sqrt(ceilings[measure] * ceilings[outcome])),
                    }
                )
    return pd.DataFrame(rows).round(4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--pass", dest="scoring_pass", default="test")
    parser.add_argument("--no-bootstrap", action="store_true")
    args = parser.parse_args()
    scores = pd.read_csv(RUNS / args.name / "scores.csv")
    table = summary_table(scores)
    RESULTS.mkdir(exist_ok=True)
    table.round(5).to_csv(RESULTS / f"encoder_summary_{args.name}.csv")
    outcomes = [c for c in table.columns if c.endswith(".panel")] + [
        c for c in table.columns if c.startswith("game.") and c.split(".")[-1] in FAMILIES
    ]
    measures = [c for c in table.columns if c not in ("config", "kind") and c not in outcomes]
    if args.no_bootstrap:
        return
    ladder = ladder_rows(table, measures, outcomes)
    ladder.to_csv(RESULTS / f"ladder_{args.name}.csv", index=False)
    print(ladder[ladder.population == "competitive"].sort_values("rho", ascending=False).head(30).to_string())


if __name__ == "__main__":
    main()
