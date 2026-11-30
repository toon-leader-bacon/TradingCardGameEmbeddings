"""From data/runs/2026-11-27_transfer_levers/scores/scores.csv to the
notebook's tables and verdict inputs (NOTEBOOK.md, "Definitions"), into
results/:

- levers_encoders.csv: one row per encoder: U5 deck metrics (macro and
  per game), unseen retention, own-game deck metrics, retained gain.
- levers_noise.csv: the SD used for each U5 metric (the larger of the
  pool control's 3 seeds and the knob-sweeps base's 5 seeds).
- levers_anchor_tests.csv: HA: each anchor arm against the control, the
  frozen mean and the arm-W frontier at matched retained gain.
- levers_game_count.csv: HG: each game-count run, k, diet weight, U5
  metrics; and the summary row (rho, k = 10 minus k = 1 in SDs).
- levers_blends.csv: W: every blend's retained gain and U5 completion.

Definitions are fixed here before any run (design review, 2026-11-27):
U5 = Gundam, Hearthstone, Flesh and Blood, One Piece, Lorcana; deck AUC is
the `all` view on TEST decks; "own games" are the sources of the run the
head came from (Dominion out of the deck families, as in the parent);
retained gain = (encoder - frozen) / (pool control mean - frozen) on the
pool games' completion.

    python experiments/2026-11-27_transfer_levers/analysis/summarise_levers.py
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
SCORES = Path("data/runs/2026-11-27_transfer_levers/scores/scores.csv")
RUNS = Path("data/runs/2026-11-27_transfer_levers")
SWEEPS = Path("data/runs/2026-11-22_resident_knob_sweeps")
U5 = ("gundam", "hearthstone", "flesh_and_blood", "one_piece", "lorcana")
UNSEEN_RETENTION = (
    "gundam",
    "riftbound",
    "union_arena",
    "hearthstone",
    "flesh_and_blood",
)
DECK_EXCLUDED = {"dominion"}
CONTROL = ("games10_d0", "games10_d0_s1", "games10_d0_s2")
BASE_SEEDS = tuple(f"batch0/base_s{s}" for s in range(5))
METRICS = {
    "deck_auc": ("deck_auc", "all", "auc"),
    "completion": ("completion", "completion", "recall_at_10"),
    "intruder": ("intruder", "intruder", "auc"),
}
VERDICT_METRICS = ("deck_auc", "completion")
SD_MULTIPLE = 2.0


def deck_metric(scores: pd.DataFrame, games, metric: str) -> pd.Series:
    """Per-encoder macro mean of one deck metric over games (TEST tier)."""
    family, task, scalar = METRICS[metric]
    part = scores[
        (scores.tier == "test")
        & scores.game.isin(games)
        & (scores.family == family)
        & (scores.task == task)
        & (scores.scalar == scalar)
    ]
    return part.groupby(["encoder", "game"]).value.mean().groupby("encoder").mean()


def own_games(label: str) -> list[str]:
    """The source games of the run a head came from (blends: their head)."""
    run = label.split(":", 1)[1] if label.startswith("blend") else label
    for root in (RUNS, SWEEPS):
        config = root / run / "resident_config.yaml"
        if config.exists():
            sources = yaml.safe_load(config.read_text())["sources"]
            return sorted({s["game"] for s in sources} - DECK_EXCLUDED)
    raise FileNotFoundError(f"no resident_config.yaml for {run}")


def encoder_table(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per encoder."""
    meta = scores.groupby("encoder")[["config", "kind"]].first()
    table = meta.copy()
    for metric in METRICS:
        table[f"u5.{metric}"] = deck_metric(scores, U5, metric)
        for game in U5:
            table[f"{game}.{metric}"] = deck_metric(scores, [game], metric)
    retention = scores[
        (scores.tier == "test")
        & scores.game.isin(UNSEEN_RETENTION)
        & (scores.family == "retention")
        & (scores.scalar == "full")
    ]
    table["unseen.retention"] = (
        retention.groupby(["encoder", "game"]).value.mean().groupby("encoder").mean()
    )
    pool = own_games(CONTROL[0])
    for metric in METRICS:
        table[f"pool.{metric}"] = deck_metric(scores, pool, metric)
    own = {}
    for label in table.index:
        if table.loc[label, "kind"] == "frozen":
            continue
        games = own_games(label)
        own[label] = {
            f"own.{m}": deck_metric(scores[scores.encoder == label], games, m).iloc[0]
            for m in METRICS
        }
    table = table.join(pd.DataFrame(own).T)
    frozen = table.loc["frozen_mean", "pool.completion"]
    control = table.loc[list(CONTROL), "pool.completion"].mean()
    table["retained_gain"] = (table["pool.completion"] - frozen) / (control - frozen)
    return table


def noise_table(table: pd.DataFrame) -> pd.DataFrame:
    """Each U5 metric's SD: the larger of the two seed sets'."""
    rows = []
    columns = [f"u5.{m}" for m in METRICS] + [f"gundam.{m}" for m in METRICS]
    for column in columns:
        control = table.loc[list(CONTROL), column].std()
        base = table.loc[list(BASE_SEEDS), column].std()
        rows.append(
            {
                "metric": column,
                "control_sd_3_seeds": control,
                "base_sd_5_seeds": base,
                "sd": max(control, base),
            }
        )
    return pd.DataFrame(rows).set_index("metric")


FRONTIER_WEIGHTS = (0.05, 0.1, 0.25, 0.4, 0.5, 0.75)


def frontier_points(table: pd.DataFrame) -> pd.DataFrame:
    """The arm-W frontier (conclusion review, 2026-11-27: the 3-seed mean):
    at each frozen weight a, the mean over the three control seeds' blends
    of retained gain and every U5 metric; a = 1 is the frozen mean, a = 0
    the control heads' mean."""
    columns = ["retained_gain", *[f"u5.{m}" for m in METRICS]]
    rows = {
        1.0: table.loc["frozen_mean", columns],
        0.0: table.loc[list(CONTROL), columns].mean(),
    }
    for weight in FRONTIER_WEIGHTS:
        labels = [f"blend{weight:g}:{seed}" for seed in CONTROL]
        rows[weight] = table.loc[
            [x for x in labels if x in table.index], columns
        ].mean()
    points = pd.DataFrame(rows).T
    points.index.name = "frozen_weight"
    return points.sort_values("retained_gain")


def frontier_value(points: pd.DataFrame, column: str, retained: float) -> float:
    """The frontier at a retained gain, by linear interpolation."""
    return float(np.interp(retained, points.retained_gain, points[column]))


def anchor_rows(table: pd.DataFrame, noise: pd.DataFrame) -> pd.DataFrame:
    """HA's comparisons, one row per anchor arm and metric. sds_* divide by
    the Definitions' SD; diff_sds_above_frontier divide by the SD of a
    one-seed minus three-seed-mean difference, SD * sqrt(1 + 1/3)."""
    points = frontier_points(table)
    rows = []
    for label in table.index[table.kind == "anchor"]:
        for metric in VERDICT_METRICS:
            column = f"u5.{metric}"
            sd = noise.loc[column, "sd"]
            value = table.loc[label, column]
            control = table.loc[list(CONTROL), column].mean()
            frozen = table.loc["frozen_mean", column]
            retained = table.loc[label, "retained_gain"]
            frontier = frontier_value(points, column, retained)
            rows.append(
                {
                    "encoder": label,
                    "metric": column,
                    "value": value,
                    "control_mean": control,
                    "frozen": frozen,
                    "sds_above_control": (value - control) / sd,
                    "above_max_frozen_control": value > max(frozen, control),
                    "retained_gain": retained,
                    "frontier_at_retained": frontier,
                    "sds_above_frontier": (value - frontier) / sd,
                    "diff_sds_above_frontier": (value - frontier)
                    / (sd * np.sqrt(4 / 3)),
                }
            )
    return pd.DataFrame(rows)


def game_count_rows(table: pd.DataFrame, noise: pd.DataFrame) -> pd.DataFrame:
    """HG: per run, then a summary row per metric."""
    weights = {
        s["game"]: s["weight"]
        for s in yaml.safe_load(
            (RUNS / CONTROL[0] / "resident_config.yaml").read_text()
        )["sources"]
        if s["positives"] == "decks"
    }
    runs = table[table.kind == "games"].copy()
    runs["k"] = runs.index.str.extract(r"^games(\d+)_", expand=False).astype(int)
    runs["deck_weight"] = [sum(weights[g] for g in own_games(r)) for r in runs.index]
    counts = pd.DataFrame([training_counts(r) for r in runs.index], index=runs.index)
    runs = runs.join(counts)
    rows = runs[
        [
            "k",
            "deck_weight",
            "train_decks",
            "cards",
            "own.completion",
            *[f"u5.{m}" for m in METRICS],
        ]
    ].reset_index()
    random_k1 = runs[(runs.k == 1) & (runs.index != "games1_mtg")]
    for metric in VERDICT_METRICS:
        column = f"u5.{metric}"
        rho, _ = spearmanr(runs.k, runs[column])
        rho_weight, _ = spearmanr(runs.deck_weight, runs[column])
        gap = runs.loc[runs.k == 10, column].mean() - random_k1[column].mean()
        rows = pd.concat(
            [
                rows,
                pd.DataFrame(
                    [
                        {
                            "encoder": f"summary:{column}",
                            "rho_k": rho,
                            "rho_deck_weight": rho_weight,
                            "k10_minus_random_k1_sds": gap / noise.loc[column, "sd"],
                            "mtg_k1_minus_k10_sds": (
                                (
                                    runs.loc["games1_mtg", column]
                                    - runs.loc[runs.k == 10, column].mean()
                                )
                                / noise.loc[column, "sd"]
                                if "games1_mtg" in runs.index
                                else np.nan
                            ),
                        }
                    ]
                ),
            ]
        )
    return rows


def training_counts(run: str) -> dict[str, int]:
    """TRAIN decks kept and cards (all tiers) over the run's source games,
    from its run.log's structure and X lines."""
    log = (RUNS / run / "run.log").read_text(encoding="utf-8")
    games = set(own_games(run)) | {"dominion"}
    decks = sum(
        int(m.group(2))
        for m in re.finditer(r"(\w+)\.decks train: (\d+) kept", log)
        if m.group(1) in games
    )
    cards = sum(
        int(m.group(2))
        for m in re.finditer(r"(\w+) X slot 0 \(canonical\): \d+/(\d+) texts", log)
        if m.group(1) in games
    )
    return {"train_decks": decks, "cards": cards}


def per_game_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Each U5 game's deck AUC and completion, per encoder."""
    columns = [f"{g}.{m}" for g in U5 for m in VERDICT_METRICS]
    return table[["kind", *columns]]


def anchor_terms() -> pd.DataFrame:
    """Each anchor run's last logged TRAIN anchor term and teacher KL from
    uniform (anchor_log.csv)."""
    rows = []
    for path in sorted(RUNS.glob("anchor_*/anchor_log.csv")):
        log = pd.read_csv(path)
        last = log[log.split == "train"].iloc[-1]
        rows.append(
            {
                "run": path.parent.name,
                "train_calls": int(last.train_calls),
                "anchor": last.anchor,
                "teacher_kl_from_uniform": last.teacher_kl_from_uniform,
                "source": str(path),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    scores = pd.read_csv(SCORES)
    scores["value"] = pd.to_numeric(scores["value"], errors="coerce")
    table = encoder_table(scores)
    noise = noise_table(table)
    RESULTS.mkdir(exist_ok=True)
    table.round(5).to_csv(RESULTS / "levers_encoders.csv")
    noise.round(5).to_csv(RESULTS / "levers_noise.csv")
    anchor_rows(table, noise).round(4).to_csv(
        RESULTS / "levers_anchor_tests.csv", index=False
    )
    game_count_rows(table, noise).round(4).to_csv(
        RESULTS / "levers_game_count.csv", index=False
    )
    blends = table[table.kind == "blend"][
        ["retained_gain", "u5.completion", "u5.deck_auc", "gundam.completion"]
    ]
    blends.round(4).to_csv(RESULTS / "levers_blends.csv")
    frontier_points(table).round(5).to_csv(RESULTS / "levers_frontier_points.csv")
    per_game_rows(table).round(4).to_csv(RESULTS / "levers_per_game.csv")
    anchor_terms().round(4).to_csv(RESULTS / "levers_anchor_terms.csv", index=False)


if __name__ == "__main__":
    main()
