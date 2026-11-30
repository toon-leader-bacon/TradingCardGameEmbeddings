"""Q5 follow-up: what the trained attention heads attend to. NOTEBOOK.md,
Log, "attention readout".

For every trained attention head (field_attn, valuekey_attn,
sentence_attn; 3 seeds each), over every card of the pool and U5 games:
the head's softmax weights over the card's units (its one learned query
against the frozen unit vectors, exactly as SetHead pools them). Per
(run, game, key):
- share: the key's summed weight on a card, averaged over the cards that
  have the key;
- uniform: the share an equal weighting gives it (its units / the card's
  units), averaged the same way;
- relative = share / uniform (1 = what field_meanpool gives it).
Per (run, game): the mean effective number of units, exp(entropy), as a
fraction of the card's units (1 = uniform; 1/U = one unit only).

Writes results/attention_by_key.csv, results/attention_spread.csv,
results/attention_seed_agreement.csv and results/attention_top_keys.png.

    PYTHONPATH=".;experiments/2026-11-27_card_granularity/analysis" \
        python experiments/2026-11-27_card_granularity/analysis/attention_readout.py
"""

import logging
import time
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from granular_arms import UnitBuilder, Units
from granular_training import TABLES_FOR
from granular_units import EXPERIMENT, RUNS, WIDTH, TokenCounter, binder_cards, field_units, saved_table, sentence_units
from score_granular import load_head

_logger = logging.getLogger("attention_readout")
RESULTS = EXPERIMENT / "results"
DEVICE = torch.device("cuda")
BLOCK = 4096
POOL = ("mtg", "yugioh", "pokemon", "digimon", "slay_the_spire_2", "star_wars_unlimited",
        "dragon_ball_masters", "dragon_ball_fusion_world", "battle_spirits_saga", "dominion")
U5 = ("gundam", "hearthstone", "flesh_and_blood", "one_piece", "lorcana")
ARMS = ("field_attn", "valuekey_attn", "sentence_attn")
SEEDS = ("", "_s1", "_s2")


def unit_keys(raw: dict, units: Units, counter: TokenCounter) -> tuple[str, ...]:
    """The key each of the card's units belongs to, in the builder's order."""
    if units == Units.SENTENCE:
        return sentence_units(raw, counter).keys
    return field_units(raw, counter).keys if units == Units.FIELD else tuple(raw)


@torch.no_grad()
def card_weights(head, packed: torch.Tensor) -> torch.Tensor:
    """[B, U] softmax weights of the head's query over each card's units
    (0 at padding), as AttentionPooling computes them."""
    x, mask = packed[..., :WIDTH], packed[..., WIDTH] > 0
    query = head.attention.queries.float()
    scores = (x @ query.T).squeeze(-1) / WIDTH ** 0.5
    return torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=1)


def read_run(run, cards: dict[str, list[dict]], counter: TokenCounter) -> tuple[list[dict], list[dict]]:
    head, arm = load_head(run)
    tables = {name: saved_table(name) for name in TABLES_FOR[arm.units]}
    by_key, spread = [], []
    for game, raws in cards.items():
        builder = UnitBuilder(arm, tables, None, counter, DEVICE)
        store = builder.build_many([raws])[0]
        share, uniform, holders = defaultdict(float), defaultdict(float), defaultdict(int)
        effective = []
        for start in range(0, len(raws), BLOCK):
            rows = torch.arange(start, min(start + BLOCK, len(raws)), device=DEVICE)
            weights = card_weights(head, store.packed(rows).float()).cpu().numpy()
            for i, raw in zip(range(len(rows)), raws[start : start + BLOCK]):
                keys = unit_keys(raw, arm.units, counter)
                w = weights[i, : len(keys)]
                n = len(keys)
                nonzero = w[w > 0]
                effective.append(float(np.exp(-(nonzero * np.log(nonzero)).sum())) / n)
                summed = defaultdict(float)
                count = defaultdict(int)
                for key, weight in zip(keys, w):
                    summed[key] += float(weight)
                    count[key] += 1
                for key in summed:
                    share[key] += summed[key]
                    uniform[key] += count[key] / n
                    holders[key] += 1
        for key in share:
            by_key.append({"run": run.name, "arm": arm.name, "game": game, "key": key,
                           "cards": holders[key], "card_fraction": holders[key] / len(raws),
                           "share": share[key] / holders[key], "uniform": uniform[key] / holders[key],
                           "relative": share[key] / uniform[key]})
        spread.append({"run": run.name, "arm": arm.name, "game": game, "cards": len(raws),
                       "effective_fraction": float(np.mean(effective))})
        del store, builder
    del head
    torch.cuda.empty_cache()
    return by_key, spread


def seed_agreement(by_key: pd.DataFrame) -> pd.DataFrame:
    """Spearman rho of the per-(game, key) relative weight between each
    pair of an arm's seeds (keys on >= 10% of a game's cards)."""
    rows = []
    common = by_key[by_key.card_fraction >= 0.1]
    for arm, group in common.groupby("arm"):
        wide = group.pivot_table(index=["game", "key"], columns="run", values="relative")
        runs = list(wide.columns)
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                pair = wide[[runs[i], runs[j]]].dropna()
                rows.append({"arm": arm, "a": runs[i], "b": runs[j], "keys": len(pair),
                             "spearman": pair[runs[i]].rank().corr(pair[runs[j]].rank())})
    return pd.DataFrame(rows)


def plot(by_key: pd.DataFrame) -> None:
    """field_attn, 3-seed mean relative weight: each game's keys on >= 10%
    of its cards, on a log axis (1 = equal weighting)."""
    data = by_key[(by_key.arm == "field_attn") & (by_key.card_fraction >= 0.1)]
    mean = data.groupby(["game", "key"]).relative.mean().reset_index()
    games = [g for g in POOL + U5 if g in set(mean.game)]
    fig, axes = plt.subplots(3, 5, figsize=(22, 13))
    for ax, game in zip(axes.flat, games):
        part = mean[mean.game == game].sort_values("relative")
        colour = ["#2b6cb0" if r >= 1 else "#a0aec0" for r in part.relative]
        ax.barh(part.key, part.relative, color=colour)
        ax.axvline(1, color="#dd6b20", lw=1)
        ax.set_xscale("log")
        ax.set_title(game + (" (U5)" if game in U5 else ""), fontsize=10)
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle("field_attn: attention share per key relative to an equal share (3-seed mean; 1 = field_meanpool)")
    fig.tight_layout()
    fig.savefig(RESULTS / "attention_top_keys.png", dpi=110)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    started = time.perf_counter()
    cards = binder_cards(POOL + U5)
    counter = TokenCounter()
    by_key, spread = [], []
    for arm in ARMS:
        for seed in SEEDS:
            run = RUNS / f"{arm}{seed}"
            k, s = read_run(run, cards, counter)
            by_key += k
            spread += s
            _logger.info("%s read (%.0f s)", run.name, time.perf_counter() - started)
    by_key, spread = pd.DataFrame(by_key), pd.DataFrame(spread)
    by_key.to_csv(RESULTS / "attention_by_key.csv", index=False)
    spread.to_csv(RESULTS / "attention_spread.csv", index=False)
    seed_agreement(by_key).to_csv(RESULTS / "attention_seed_agreement.csv", index=False)
    plot(by_key)
    _logger.info("done in %.0f s", time.perf_counter() - started)


if __name__ == "__main__":
    main()
