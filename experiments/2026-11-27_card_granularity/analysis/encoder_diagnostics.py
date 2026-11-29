"""Q7's two pre-registered diagnostics of a trained field-set encoder
(NOTEBOOK.md, Method, Q7), on up to SAMPLE cards per pool and U5 game:

- smoothing (heads with self-attention blocks over the fields: field_xf2,
  field_sa_mean, field_sa_mq8; field_saself_mq8 as the no-mixing check): per card with 2 or more fields, the mean
  pairwise cosine between its field vectors, at the input (raw unit
  vectors) and after the blocks (before the final LayerNorm). Higher after
  = the blocks pull a card's fields together (oversmoothing);
- query specialisation (heads with learned queries: field_mq8,
  field_sa_mq8, field_saself_mq8, field_mq8_sa): per card with 2 or more fields, the K queries' softmax weight maps
  over its fields; overlap of a pair of queries = sum over fields of
  min(w_k, w_l) (1 = the same map, 0 = disjoint), averaged over pairs;
  the effective fraction exp(entropy) / fields, averaged over queries; and
  the mean pairwise cosine between the K pooled views (field_mq8_sa: also
  after its blocks).

Writes results/q7_diagnostics.csv (run, arm, game, metric, value, cards).

    PYTHONPATH=".;experiments/2026-11-27_card_granularity/analysis" \
        python experiments/2026-11-27_card_granularity/analysis/encoder_diagnostics.py [run ...]
"""

import itertools
import logging
import random
import sys

import pandas as pd
import torch

from granular_arms import Pool, UnitBuilder
from granular_training import TABLES_FOR
from granular_units import EXPERIMENT, RUNS, WIDTH, TokenCounter, binder_cards, saved_table
from score_granular import load_head

_logger = logging.getLogger("encoder_diagnostics")
RESULTS = EXPERIMENT / "results"
DEVICE = torch.device("cuda")
SAMPLE = 2000
GAMES = ("mtg", "yugioh", "pokemon", "digimon", "slay_the_spire_2", "star_wars_unlimited",
         "dragon_ball_masters", "dragon_ball_fusion_world", "battle_spirits_saga", "dominion",
         "gundam", "hearthstone", "flesh_and_blood", "one_piece", "lorcana")
DEFAULT_RUNS = tuple(f"{arm}{seed}" for arm in ("field_mq8", "field_xf2", "field_sa_mean", "field_sa_mq8",
                                                "field_saself_mq8", "field_mq8_sa") for seed in ("", "_s1", "_s2"))


def pairwise_cosine(vectors: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """[B, U, d], [B, U] bool -> [B]: mean cosine over pairs of real units
    (NaN for a card with fewer than 2)."""
    unit = torch.nn.functional.normalize(vectors.float(), dim=-1) * real.unsqueeze(-1)
    gram = unit @ unit.transpose(1, 2)
    n = real.sum(1).float()
    off_diagonal = gram.sum((1, 2)) - n
    return off_diagonal / (n * (n - 1)).where(n > 1, torch.tensor(float("nan"), device=n.device))


def query_maps(queries: torch.Tensor, vectors: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """[K, d], [B, U, d], [B, U] -> [B, K, U]: each query's softmax over
    the real units, as AttentionPooling computes it."""
    scores = vectors.float() @ queries.float().T / queries.shape[1] ** 0.5
    weights = torch.softmax(scores.masked_fill(~real.unsqueeze(-1), -torch.inf), dim=1)
    return weights.transpose(1, 2)


def map_overlap(maps: torch.Tensor) -> torch.Tensor:
    """[B, K, U] -> [B]: mean over query pairs of sum_u min(w_k, w_l)."""
    pairs = list(itertools.combinations(range(maps.shape[1]), 2))
    return torch.stack([torch.minimum(maps[:, k], maps[:, j]).sum(-1) for k, j in pairs], dim=1).mean(1)


def effective_fraction(maps: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """[B, K, U] -> [B]: mean over queries of exp(entropy) / units."""
    entropy = -(maps * torch.log(maps.clamp(min=1e-12))).sum(-1)
    return (entropy.exp() / real.sum(1, keepdim=True).float()).mean(1)


@torch.no_grad()
def card_metrics(head, arm, packed: torch.Tensor) -> dict[str, torch.Tensor]:
    x, weight = packed[..., :WIDTH], packed[..., WIDTH]
    real = weight > 0
    out: dict[str, torch.Tensor] = {}
    if arm.pool in (Pool.TRANSFORMER, Pool.TRANSFORMER_QUERIES):
        out["cosine_fields_input"] = pairwise_cosine(x, real)
        # field_xf2 projects to 256 first: its "before the blocks" is there
        out["cosine_fields_before_blocks"] = pairwise_cosine(head.transformer.projection(x), real)
        out["cosine_fields_after_blocks"] = pairwise_cosine(head.transformer.blocks_output(x, weight), real)
    if arm.pool == Pool.ATTENTION:
        queries, keyed = head.attention.queries, x
    elif arm.pool == Pool.TRANSFORMER_QUERIES:
        queries = head.transformer.readout.queries
        keyed = head.transformer.norm(head.transformer.blocks_output(x, weight))
    elif arm.pool == Pool.QUERIES_TRANSFORMER:
        queries, keyed = head.transformer.attention.queries, x
    else:
        return out
    maps = query_maps(queries, keyed, real)
    several = real.sum(1) > 1  # a one-field card scores a trivial 1 on both
    nan = torch.tensor(float("nan"), device=x.device)
    out["query_overlap"] = map_overlap(maps).where(several, nan)
    out["query_effective_fraction"] = effective_fraction(maps, real).where(several, nan)
    views = torch.einsum("bku,bud->bkd", maps, keyed.float())
    every = torch.ones(views.shape[:2], dtype=torch.bool, device=views.device)
    out["cosine_views"] = pairwise_cosine(views, every)
    if arm.pool == Pool.QUERIES_TRANSFORMER:
        after = head.transformer.layers(head.transformer.views(x, weight))
        out["cosine_views_after_blocks"] = pairwise_cosine(after, every)
    return out


def read_run(name: str, cards: dict[str, list[dict]], counter: TokenCounter) -> list[dict]:
    head, arm = load_head(RUNS / name)
    tables = {t: saved_table(t) for t in TABLES_FOR[arm.units]}
    rows = []
    for game, raws in cards.items():
        store = UnitBuilder(arm, tables, None, counter, DEVICE).build_many([raws], games=[game])[0]
        index = torch.arange(len(raws), device=DEVICE)
        metrics = card_metrics(head, arm, store.packed(index).float())
        for metric, values in metrics.items():
            kept = values[~values.isnan()]
            rows.append({"run": name, "arm": arm.name, "game": game, "metric": metric,
                         "value": float(kept.mean()), "cards": int(kept.numel())})
        del store
    del head
    torch.cuda.empty_cache()
    return rows


def main(names: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rng = random.Random(0)
    cards = {g: (rng.sample(r, SAMPLE) if len(r) > SAMPLE else r) for g, r in binder_cards(GAMES).items()}
    counter = TokenCounter()
    rows = []
    for name in names:
        if not (RUNS / name / "latest" / "encoder.pt").exists():
            _logger.info("%s: no checkpoint, skipped", name)
            continue
        rows += read_run(name, cards, counter)
        _logger.info("%s read", name)
    pd.DataFrame(rows).to_csv(RESULTS / "q7_diagnostics.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or list(DEFAULT_RUNS))
