"""Q5's tables and verdict inputs from
data/runs/2026-11-27_card_granularity/q5/scores.csv. NOTEBOOK.md, Aim
(Q5, noise rule) and the Log entry "Q5 definitions pinned"; every rule
here was written before any Q5 result:

- pool metric: heldout_anchor deck AUC on TEST decks, macro over the
  run's own source games minus Dominion (9 games; 7 for token8 runs);
- U5 deck AUC: the `all` view, macro over Gundam, Hearthstone, Flesh and
  Blood, One Piece, Lorcana;
- SD = max(control 3-seed SD, floor); floors 0.00354 for both primary
  metrics (U5's from transfer_levers; the pool's assumed equal);
- one seed against the 3-seed control mean passes at a gap over
  2 SD sqrt(4/3); a 3-seed arm mean against it over 2 SD sqrt(2/3);
  token8_attn against token8_card_mean (one seed each) over 2 SD sqrt(2),
  with the 10-game control's SD.

Writes results/q5_arms.csv (one row per encoder), results/q5_tests.csv
(each arm against its control on the two primary metrics),
results/q5_per_game.csv and results/q5_arms.png.

    python experiments/2026-11-27_card_granularity/analysis/summarise_q5.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
RUNS = Path("data/runs/2026-11-27_card_granularity")
SCORES = RUNS / "q5" / "scores.csv"
U5 = ("gundam", "hearthstone", "flesh_and_blood", "one_piece", "lorcana")
DECK_EXCLUDED = {"dominion"}
CONTROL = ("card_mean", "card_mean_s1", "card_mean_s2")
FLOORS = {"pool.heldout_auc": 0.00354, "u5.deck_auc": 0.00354}
PRIMARY = tuple(FLOORS)
METRICS = {
    "heldout_auc": ("deck_auc", "heldout_anchor", "auc"),
    "deck_auc": ("deck_auc", "all", "auc"),
    "completion": ("completion", "completion", "recall_at_10"),
    "intruder": ("intruder", "intruder", "auc"),
}


def deck_metric(scores: pd.DataFrame, games, metric: str) -> pd.Series:
    family, task, scalar = METRICS[metric]
    part = scores[(scores.tier == "test") & scores.game.isin(games) & (scores.family == family)
                  & (scores.task == task) & (scores.scalar == scalar)]
    return part.groupby(["encoder", "game"]).value.mean().groupby("encoder").mean()


def own_games(run: str) -> list[str]:
    sources = yaml.safe_load((RUNS / run / "resident_config.yaml").read_text())["sources"]
    return sorted({s["game"] for s in sources} - DECK_EXCLUDED)


def arm_table(scores: pd.DataFrame) -> pd.DataFrame:
    meta = scores.groupby("encoder")[["config", "kind"]].first()
    table = meta.copy()
    pool10 = own_games(CONTROL[0])
    for metric in METRICS:
        table[f"u5.{metric}"] = deck_metric(scores, U5, metric)
        table[f"gundam.{metric}"] = deck_metric(scores, ["gundam"], metric)
        table[f"pool10.{metric}"] = deck_metric(scores, pool10, metric)
    own = {}
    for label in table.index:
        if table.loc[label, "kind"] == "frozen":
            continue
        games = own_games(label)
        own[label] = {f"pool.{m}": deck_metric(scores[scores.encoder == label], games, m).iloc[0]
                      for m in METRICS}
        own[label]["pool_games"] = len(games)
    table = table.join(pd.DataFrame(own).T)
    return table


def tests(table: pd.DataFrame) -> pd.DataFrame:
    control = table.loc[[c for c in CONTROL if c in table.index]]
    rows = []
    sd = {m: max(float(control[m].std(ddof=1)) if len(control) > 1 else 0.0, FLOORS[m]) for m in PRIMARY}
    for label in table.index:
        config = table.loc[label, "config"]
        if label in CONTROL or table.loc[label, "kind"] == "frozen" or config == "token8_card_mean":
            continue
        token8 = config.startswith("token8")
        seeds = [e for e in table.index if table.loc[e, "config"] == config]
        for metric in PRIMARY:
            if token8:
                reference = float(table.loc["token8_card_mean", metric]) if "token8_card_mean" in table.index else np.nan
                factor = np.sqrt(2)
            else:
                reference = float(control[metric].mean())
                factor = np.sqrt(4 / 3)
            value = float(table.loc[label, metric])
            threshold = 2 * sd[metric] * factor
            rows.append({"encoder": label, "arm": config, "metric": metric, "value": value,
                         "control": reference, "gap": value - reference, "sd": sd[metric],
                         "threshold": threshold, "gap_in_thresholds": (value - reference) / threshold,
                         "passes": value - reference > threshold,
                         "falls": value - reference < -threshold,
                         "control_seeds": 1 if token8 else len(control), "arm_seeds": len(seeds)})
    result = pd.DataFrame(rows)
    # 3-seed arm means, once re-seeded
    for arm, group in result.groupby("arm"):
        if group.arm_seeds.iloc[0] >= 3 and not arm.startswith("token8"):
            for metric in PRIMARY:
                labels = [e for e in table.index if table.loc[e, "config"] == arm]
                value = float(table.loc[labels, metric].mean())
                reference = float(control[metric].mean())
                threshold = 2 * sd[metric] * np.sqrt(2 / 3)
                result = pd.concat([result, pd.DataFrame([{
                    "encoder": f"{arm} (3-seed mean)", "arm": arm, "metric": metric, "value": value,
                    "control": reference, "gap": value - reference, "sd": sd[metric],
                    "threshold": threshold, "gap_in_thresholds": (value - reference) / threshold,
                    "passes": value - reference > threshold, "falls": value - reference < -threshold,
                    "control_seeds": len(control), "arm_seeds": len(labels)}])])
    return result


def per_game(scores: pd.DataFrame) -> pd.DataFrame:
    part = scores[(scores.tier == "test") & (scores.family == "deck_auc")]
    return part.pivot_table(index=["game", "task"], columns="encoder", values="value", aggfunc="mean")


def plot(table: pd.DataFrame) -> None:
    order = [e for e in table.index if table.loc[e, "kind"] != "frozen"]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, metric, title in ((axes[0], "pool.heldout_auc", "pool games, unseen cards (held-out-anchor deck AUC)"),
                                (axes[1], "u5.deck_auc", "U5 unseen games (deck AUC)")):
        values = [table.loc[e, metric] for e in order]
        colours = ["#888888" if table.loc[e, "config"].endswith("card_mean") else "#2a6fbb" for e in order]
        axis.barh(range(len(order)), values, color=colours)
        axis.set_yticks(range(len(order)), order, fontsize=7)
        lo = min(values) - 0.01
        axis.set_xlim(lo, max(values) + 0.005)
        if "frozen_mean" in table.index and not np.isnan(table.loc["frozen_mean", metric.replace("pool.", "pool10.")]):
            axis.axvline(table.loc["frozen_mean", metric.replace("pool.", "pool10.")], color="#e8a33d",
                         linestyle="--", label="frozen mean (10-game pool)")
            axis.legend(fontsize=7)
        axis.set_title(title, fontsize=9)
        axis.invert_yaxis()
    figure.suptitle("Q5: heads by input granularity (grey: card-level controls)")
    figure.tight_layout()
    figure.savefig(RESULTS / "q5_arms.png", dpi=150)


def main() -> None:
    scores = pd.read_csv(SCORES)
    table = arm_table(scores)
    table.to_csv(RESULTS / "q5_arms.csv")
    tests(table).to_csv(RESULTS / "q5_tests.csv", index=False)
    per_game(scores).to_csv(RESULTS / "q5_per_game.csv")
    plot(table)


if __name__ == "__main__":
    main()
