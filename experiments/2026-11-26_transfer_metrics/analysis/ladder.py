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
from scipy.stats import rankdata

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
        parts.update(
            {
                f"{game}.{k.split('.', 1)[1]}": v
                for k, v in _deck_columns(alone, "game", set()).items()
            }
        )
        parts.update(
            {
                f"{game}.{k.split('.', 1)[1]}": v
                for k, v in _probe_columns(alone, "game").items()
            }
        )
    table = pd.DataFrame(parts)
    meta = scores.groupby("encoder")[["config", "kind"]].first()
    table = meta.join(table)
    if "cards.test.deck_auc_cold" in table:
        table[INCUMBENT] = table["cards.test.deck_auc_cold"]
    return with_panels(table)


PANEL_PREFIXES = ("cards", "game", "gundam", "gwent")
# the Phase 2 freeze (NOTEBOOK.md Log, 2026-11-26 23:25): mean ranks,
# recomputed per population like the panels
PRIMARY = "primary"
P5_MEASURE = "p5.test.retention_and_gundam_panel"
FROZEN_COMBINATIONS = {
    PRIMARY: (INCUMBENT, "cards.train.retention"),
    P5_MEASURE: ("game.test.retention", "gundam.test.panel"),
}


def with_panels(table: pd.DataFrame) -> pd.DataFrame:
    """table with each <prefix>.<tier>.panel column: the mean, over the
    families present, of each family's rank within table's rows (higher is
    better). Recomputed per population, so a panel ranks only the encoders
    being compared."""
    table = table.copy()
    for prefix in PANEL_PREFIXES:
        for tier in ("train", "test", "validation"):
            columns = [
                f"{prefix}.{tier}.{f}"
                for f in FAMILIES
                if f"{prefix}.{tier}.{f}" in table
            ]
            if len(columns) >= 2:
                table[f"{prefix}.{tier}.panel"] = (
                    table[columns].rank(ascending=True).mean(axis=1)
                )
    for name, parts in FROZEN_COMBINATIONS.items():
        if all(p in table for p in parts):
            table[name] = table[list(parts)].rank(ascending=True).mean(axis=1)
    return table


def _macro(frame: pd.DataFrame, by: list[str]) -> pd.Series:
    """Mean over games of the per-game mean."""
    per_game = frame.groupby(["encoder", *by, "game"]).value.mean()
    return per_game.groupby(["encoder", *by]).mean()


def _deck_columns(
    frame: pd.DataFrame, goal: str, excluded: set[str]
) -> dict[str, pd.Series]:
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


def bootstrap_rhos(
    population: pd.DataFrame,
    measures: list[str],
    outcome: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bootstrap draws of every measure's Spearman rho with outcome,
    resampling configs with replacement: float [DRAWS, len(measures)].
    Rows missing the outcome are dropped; measures must be complete there."""
    frame = population[population[outcome].notna()]
    configs = frame.config.to_numpy()
    unique = np.unique(configs)
    members = [np.flatnonzero(configs == c) for c in unique]
    values = frame[measures].to_numpy(float)
    target = frame[outcome].to_numpy(float)
    result = np.full((DRAWS, len(measures)), np.nan)
    for draw in range(DRAWS):
        picked = rng.integers(0, len(unique), len(unique))
        rows = np.concatenate([members[i] for i in picked])
        if len(rows) < 5:
            continue
        ranked = rankdata(values[rows], axis=0)
        ranked_target = rankdata(target[rows])
        result[draw] = _column_correlations(ranked, ranked_target)
    return result


def _column_correlations(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Pearson correlation of each column of matrix with vector (NaN for a
    constant column)."""
    centred = matrix - matrix.mean(axis=0)
    target = vector - vector.mean()
    denominator = np.sqrt((centred**2).sum(axis=0) * (target**2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return (centred * target[:, None]).sum(axis=0) / denominator


def reliability(table: pd.DataFrame, column: str) -> float:
    """1 - pooled within-config seed variance / variance over the table."""
    values = table[column].astype(float)
    total = values.var()
    seeded = table.groupby("config")[column].agg(["var", "count"])
    seeded = seeded[seeded["count"] >= 2]
    if seeded.empty or not total or np.isnan(total):
        return float("nan")
    within = float(
        (seeded["var"] * (seeded["count"] - 1)).sum() / (seeded["count"] - 1).sum()
    )
    return max(0.0, 1.0 - within / total)


def populations(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The four populations of every rho: checkpoints, competitive, and
    both without the output-dimension probes."""
    checkpoints = table[table.kind == "checkpoint"]
    best = checkpoints[INCUMBENT].max()
    competitive = checkpoints[checkpoints[INCUMBENT] >= best - COMPETITIVE_MARGIN]
    no_out = ~checkpoints.index.str.match(OUT_DIM_PROBE)
    chosen = {
        "all": checkpoints,
        "competitive": competitive,
        "all_no_outdim": checkpoints[no_out],
        "competitive_no_outdim": competitive[
            ~competitive.index.str.match(OUT_DIM_PROBE)
        ],
    }
    return {name: with_panels(frame) for name, frame in chosen.items()}


def ladder_rows(
    table: pd.DataFrame, measures: list[str], outcomes: list[str]
) -> pd.DataFrame:
    """Every (population, measure, outcome) row of the ladder. Measures
    with a missing value in a population are left out of it."""
    rng = np.random.default_rng(SEED)
    rows = []
    for name, population in populations(table).items():
        for outcome in outcomes:
            frame = population[population[outcome].notna()]
            usable = [m for m in measures if m != outcome and frame[m].notna().all()]
            if INCUMBENT not in usable or len(frame) < 5:
                continue
            draws = bootstrap_rhos(frame, usable, outcome, rng)
            incumbent_draws = draws[:, usable.index(INCUMBENT)]
            observed = _column_correlations(
                rankdata(frame[usable].to_numpy(float), axis=0),
                rankdata(frame[outcome].to_numpy(float)),
            )
            base = observed[usable.index(INCUMBENT)]
            ceiling_outcome = reliability(frame, outcome)
            for i, measure in enumerate(usable):
                diff = draws[:, i] - incumbent_draws
                rows.append(
                    {
                        "population": name,
                        "n": len(frame),
                        "measure": measure,
                        "outcome": outcome,
                        "rho": observed[i],
                        "rho_lo": np.nanpercentile(draws[:, i], 2.5),
                        "rho_hi": np.nanpercentile(draws[:, i], 97.5),
                        "diff_vs_incumbent": observed[i] - base,
                        "diff_lo": np.nanpercentile(diff, 2.5),
                        "diff_hi": np.nanpercentile(diff, 97.5),
                        "reliability_measure": reliability(frame, measure),
                        "reliability_outcome": ceiling_outcome,
                    }
                )
    result = pd.DataFrame(rows)
    result["ceiling"] = np.sqrt(result.reliability_measure * result.reliability_outcome)
    return result.round(4)


def rung_columns(table: pd.DataFrame) -> dict[str, tuple[list[str], list[str]]]:
    """Each rung's (measures, outcomes) present in table. A measure is
    never scored against an outcome built from its own tier and goal."""
    columns = [c for c in table.columns if c not in ("config", "kind")]
    train = [
        c for c in columns if c.startswith("cards.train.") and not c.endswith(".panel")
    ]
    test_trained = [INCUMBENT, PRIMARY] + [
        c for c in columns if c.startswith("cards.test.") and not c.endswith(".panel")
    ]
    test_unseen = [
        c
        for c in columns
        if c.startswith(
            ("game.test.", "gundam.test.", "riftbound.test.", "union_arena.test.")
        )
    ] + [P5_MEASURE]
    unseen_outcomes = [
        c for c in test_unseen if c.endswith(".panel") or c.split(".")[-1] in FAMILIES
    ]
    validation = [c for c in columns if ".validation." in c]
    validation_outcomes = [
        c for c in validation if c.endswith(".panel") or c.split(".")[-1] in FAMILIES
    ]
    rungs = {
        "train->test": ([INCUMBENT] + train, ["cards.test.panel", *unseen_outcomes]),
        "test(trained)->test(unseen)": (test_trained, unseen_outcomes),
    }
    if validation_outcomes:
        rungs["train->validation"] = ([INCUMBENT] + train, validation_outcomes)
        rungs["test->validation"] = (test_trained + test_unseen, validation_outcomes)
    return {
        name: ([m for m in measures if m in table], [o for o in outcomes if o in table])
        for name, (measures, outcomes) in rungs.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="pass folder(s), comma-separated")
    parser.add_argument("--no-bootstrap", action="store_true")
    args = parser.parse_args()
    names = args.name.split(",")
    scores = pd.concat([pd.read_csv(RUNS / name / "scores.csv") for name in names])
    tag = "_".join(names)
    table = summary_table(scores)
    RESULTS.mkdir(exist_ok=True)
    table.round(5).to_csv(RESULTS / f"encoder_summary_{tag}.csv")
    if args.no_bootstrap:
        return
    parts = []
    for rung, (measures, outcomes) in rung_columns(table).items():
        part = ladder_rows(table, measures, outcomes)
        part.insert(0, "rung", rung)
        parts.append(part)
    ladder = pd.concat(parts, ignore_index=True)
    ladder.to_csv(RESULTS / f"ladder_{tag}.csv", index=False)
    focus = ladder[
        (ladder.population == "competitive") & ladder.outcome.str.endswith(".panel")
    ]
    print(focus.sort_values("rho", ascending=False).head(40).to_string())


if __name__ == "__main__":
    main()
