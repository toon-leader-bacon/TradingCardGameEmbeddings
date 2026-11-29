"""Q6's secondary read-outs (not pre-registered tests), from the same
scores file as Q5 and Q6 (data/runs/2026-11-27_card_granularity/q5/scores.csv),
TEST tier. Per arm, over its seeds (mean, SD, count):
- per U5 game deck AUC (all view), and the mean over U5 less One Piece
  and Lorcana, the two games where the field arms gain most (Gundam,
  Hearthstone, Flesh and Blood: "u5_less_op_lorcana"; post hoc). Only
  Gundam is outside the whitening fit and the teacher build;
- Gundam's other panels: intruder AUC, completion recall@10, effective
  rank, CKA to the frozen space, and field retention (full probe) for
  cost, level, rarity, type and colour;
- field retention (full probe) for cost, type and rarity, averaged over
  the TEST games that have the key.

Writes results/q6_secondary.csv (long: arm, scope, metric, mean, sd, seeds).

    PYTHONPATH="experiments/2026-11-27_card_granularity/analysis" \
        python experiments/2026-11-27_card_granularity/analysis/q6_secondary.py
"""

import pandas as pd

from summarise_q5 import RESULTS, SCORES

ARMS = ("field_meanpool", "field_attn", "valuekey_attn", "field_mq4", "field_mq8", "field_mq4_tied",
        "field_slots_dense", "field_slots_flat", "field_slots_shuffled", "field_xf2", "frozen_mean")
U5 = ("gundam", "hearthstone", "flesh_and_blood", "one_piece", "lorcana")
LESS_OP_LORCANA = ("gundam", "hearthstone", "flesh_and_blood")
GUNDAM_PANELS = (("intruder", "intruder", "auc"), ("completion", "completion", "recall_at_10"),
                 ("geometry", "effective_rank", "value"), ("geometry", "cka_frozen", "value"),
                 ("retention", "cost", "full"), ("retention", "level", "full"), ("retention", "rarity", "full"),
                 ("retention", "type", "full"), ("retention", "color", "full"))
ALL_GAME_RETENTION = ("cost", "type", "rarity")


def with_arm(scores: pd.DataFrame, arms: tuple[str, ...]) -> pd.DataFrame:
    part = scores[scores.tier == "test"].copy()
    part["arm"] = part.encoder.str.replace(r"_s[12]$", "", regex=True)
    return part[part.arm.isin(arms)]


def summarised(per_seed: pd.Series, scope: str, metric: str) -> list[dict]:
    """per_seed: one value per encoder (seed), indexed by (arm, encoder)."""
    grouped = per_seed.groupby(level="arm")
    return [{"arm": arm, "scope": scope, "metric": metric, "mean": values.mean(),
             "sd": values.std(ddof=1) if len(values) > 1 else float("nan"), "seeds": len(values)}
            for arm, values in grouped]


def deck_rows(part: pd.DataFrame) -> list[dict]:
    deck = part[(part.family == "deck_auc") & (part.task == "all") & part.game.isin(U5)]
    by_seed = deck.pivot_table(index=["arm", "encoder"], columns="game", values="value")
    rows = []
    for game in U5:
        rows += summarised(by_seed[game], game, "deck_auc")
    rows += summarised(by_seed[list(LESS_OP_LORCANA)].mean(axis=1), "u5_less_op_lorcana", "deck_auc")
    return rows


def gundam_rows(part: pd.DataFrame) -> list[dict]:
    rows = []
    gundam = part[part.game == "gundam"]
    for family, task, scalar in GUNDAM_PANELS:
        chosen = gundam[(gundam.family == family) & (gundam.task == task) & (gundam.scalar == scalar)]
        name = f"{family}.{task}.{scalar}"
        rows += summarised(chosen.set_index(["arm", "encoder"]).value, "gundam", name)
    return rows


def retention_rows(part: pd.DataFrame) -> list[dict]:
    rows = []
    kept = part[(part.family == "retention") & (part.scalar == "full")]
    for key in ALL_GAME_RETENTION:
        per_seed = kept[kept.task == key].groupby(["arm", "encoder"]).value.mean()
        rows += summarised(per_seed, "test_games_mean", f"retention.{key}.full")
    return rows


def secondary_table(scores: pd.DataFrame, arms: tuple[str, ...]) -> pd.DataFrame:
    """The long table above for these arms (also used by summarise_q7)."""
    part = with_arm(scores, arms)
    table = pd.DataFrame(deck_rows(part) + gundam_rows(part) + retention_rows(part))
    order = {arm: i for i, arm in enumerate(arms)}
    return table.sort_values(["scope", "metric", "arm"], key=lambda c: c.map(order) if c.name == "arm" else c)


def main() -> None:
    secondary_table(pd.read_csv(SCORES), ARMS).to_csv(RESULTS / "q6_secondary.csv", index=False)


if __name__ == "__main__":
    main()
