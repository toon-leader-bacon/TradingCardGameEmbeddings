"""The deck-side panel tasks (NOTEBOOK.md, "The outcome panel"), over a
device_scoring ScoringDecks and unit-length embeddings:

- completion ("add a card"): drop each member, query with the unit mean
  of the others, rank the candidate pool (the other members excluded);
  recall@10 and MRR per deck, then the mean over decks;
- intruder ("remove a card"): one seeded random pool card added to each
  deck; each card's typicality is its cosine to the mean of the others;
  AUC = P(a member is more typical than the intruder), ties 1/2;
- alignment: mean cosine between deck-mates (E2).

    from deck_tasks import deck_task_scores, intruder_rows
    intruders = intruder_rows(decks, pool_mask, seed=0)
    scores = deck_task_scores(unit, decks, pool_mask, intruders)
"""

from dataclasses import dataclass

import torch

from src.evaluation.device_scoring.scoring_sets import ScoringDecks

RECALL_K = 10
# member queries ranked per chunk (bounds a [chunk, pool] score matrix)
_QUERY_CHUNK = 2048


@dataclass(frozen=True)
class DeckTaskScores:
    """One game's deck-task scalars for one encoder."""

    recall_at_10: float
    mrr: float
    intruder_auc: float
    intruder_top1: float
    deck_mate_cosine: float

    def as_dict(self) -> dict[str, float]:
        """The scalars by name. Inputs: none. Output: dict.
        Side effects: none. Exceptions: none."""
        return {
            "completion.recall_at_10": self.recall_at_10,
            "completion.mrr": self.mrr,
            "intruder.auc": self.intruder_auc,
            "intruder.top1": self.intruder_top1,
            "alignment.deck_mate_cosine": self.deck_mate_cosine,
        }


def intruder_rows(
    decks: ScoringDecks, pool_mask: torch.Tensor, seed: int
) -> torch.Tensor:
    """One pool row per deck that is not one of its members, seeded, so
    every encoder is scored on the same intruders.

    Inputs: decks, pool_mask (bool [n], decks' device), seed.
    Output: int64 [g] on decks' device.
    Side effects: none. Exceptions: ValueError for an empty pool.

    Example:
        >>> intruder_rows(decks, pool, seed=0).shape
        torch.Size([512])
    """
    pool = torch.nonzero(pool_mask).flatten().cpu()
    if pool.numel() == 0:
        raise ValueError("no pool rows to draw intruders from")
    generator = torch.Generator().manual_seed(seed)
    padded = decks.padded.cpu()
    result = torch.empty(decks.deck_count, dtype=torch.int64)
    for deck in range(decks.deck_count):
        members = set(padded[deck][padded[deck] >= 0].tolist())
        while True:
            pick = int(pool[torch.randint(pool.numel(), (1,), generator=generator)])
            if pick not in members:
                result[deck] = pick
                break
    return result.to(decks.padded.device)


def deck_task_scores(
    unit: torch.Tensor,
    decks: ScoringDecks,
    pool_mask: torch.Tensor,
    intruders: torch.Tensor,
) -> DeckTaskScores:
    """Every deck task for one game and encoder.

    Inputs: unit (float [n, D], unit rows), decks, pool_mask (bool [n]),
        intruders (intruder_rows'). All on one device.
    Output: DeckTaskScores. Side effects: none. Exceptions: none.

    Example:
        >>> deck_task_scores(unit, decks, pool, intruders).recall_at_10
        0.21
    """
    recall, reciprocal = _completion(unit, decks, pool_mask)
    auc, top1 = _intruder(unit, decks, intruders)
    return DeckTaskScores(recall, reciprocal, auc, top1, _deck_mate_cosine(unit, decks))


def _deck_sums(unit: torch.Tensor, decks: ScoringDecks) -> torch.Tensor:
    """Private helper - consumers are _completion and _deck_mate_cosine.
    Each deck's sum of member vectors, float [g, D]."""
    sums = torch.zeros(
        decks.deck_count, unit.shape[1], device=unit.device, dtype=unit.dtype
    )
    return sums.index_add_(0, decks.member_decks, unit[decks.members])


def _completion(
    unit: torch.Tensor, decks: ScoringDecks, pool_mask: torch.Tensor
) -> tuple[float, float]:
    """Private helper - single consumer is deck_task_scores. Mean over
    decks of each deck's mean recall@10 and reciprocal rank."""
    sums = _deck_sums(unit, decks)
    sizes = (decks.offsets[1:] - decks.offsets[:-1]).to(unit.dtype)
    member_vectors = unit[decks.members]
    queries = sums[decks.member_decks] - member_vectors
    queries = torch.nn.functional.normalize(queries, dim=1)
    pool_unit = unit.clone()
    pool_unit[~pool_mask] = 0.0
    hits = torch.empty(decks.member_count, device=unit.device, dtype=unit.dtype)
    reciprocal = torch.empty_like(hits)
    for start in range(0, decks.member_count, _QUERY_CHUNK):
        stop = min(start + _QUERY_CHUNK, decks.member_count)
        rank = _member_ranks(
            queries[start:stop], pool_unit, pool_mask, decks, start, stop
        )
        hits[start:stop] = (rank < RECALL_K).to(unit.dtype)
        reciprocal[start:stop] = 1.0 / (rank.to(unit.dtype) + 1.0)
    per_deck_hits = (
        torch.zeros_like(sizes).index_add_(0, decks.member_decks, hits) / sizes
    )
    per_deck_rr = (
        torch.zeros_like(sizes).index_add_(0, decks.member_decks, reciprocal) / sizes
    )
    return float(per_deck_hits.mean()), float(per_deck_rr.mean())


def _member_ranks(
    queries: torch.Tensor,
    pool_unit: torch.Tensor,
    pool_mask: torch.Tensor,
    decks: ScoringDecks,
    start: int,
    stop: int,
) -> torch.Tensor:
    """Private helper - single consumer is _completion. 0-based rank of
    each member among the pool for its query, the deck's other members
    excluded (they are set below every score)."""
    scores = queries @ pool_unit.T
    scores[:, ~pool_mask] = -torch.inf
    entries = torch.arange(start, stop, device=queries.device)
    own = decks.members[entries]
    deck_of = decks.member_decks[entries]
    others = decks.padded[deck_of]
    valid = others >= 0
    local = (
        torch.arange(stop - start, device=queries.device).unsqueeze(1).expand_as(others)
    )
    target_score = scores[
        torch.arange(stop - start, device=queries.device), own
    ].clone()
    scores[local[valid], others[valid]] = -torch.inf
    return (scores > target_score.unsqueeze(1)).sum(dim=1)


def _intruder(
    unit: torch.Tensor, decks: ScoringDecks, intruders: torch.Tensor
) -> tuple[float, float]:
    """Private helper - single consumer is deck_task_scores. Intruder AUC
    and top-1 rate, means over decks."""
    padded = decks.padded
    valid = padded >= 0
    members = unit[padded.clamp(min=0)] * valid.unsqueeze(2)
    intruder = unit[intruders]
    total = members.sum(dim=1) + intruder
    counts = valid.sum(dim=1).to(unit.dtype)
    member_others = torch.nn.functional.normalize(total.unsqueeze(1) - members, dim=2)
    member_typicality = (members * member_others).sum(dim=2)
    intruder_others = torch.nn.functional.normalize(total - intruder, dim=1)
    intruder_typicality = (intruder * intruder_others).sum(dim=1, keepdim=True)
    wins = (member_typicality > intruder_typicality).to(unit.dtype)
    ties = (member_typicality == intruder_typicality).to(unit.dtype)
    auc = ((wins + 0.5 * ties) * valid).sum(dim=1) / counts
    top1 = (
        ((member_typicality > intruder_typicality) | ~valid).all(dim=1).to(unit.dtype)
    )
    return float(auc.mean()), float(top1.mean())


def _deck_mate_cosine(unit: torch.Tensor, decks: ScoringDecks) -> float:
    """Private helper - single consumer is deck_task_scores. Mean over
    decks of the mean cosine between distinct members."""
    sums = _deck_sums(unit, decks)
    sizes = (decks.offsets[1:] - decks.offsets[:-1]).to(unit.dtype)
    squares = torch.zeros_like(sizes).index_add_(
        0, decks.member_decks, (unit[decks.members] ** 2).sum(dim=1)
    )
    pair_sum = (sums**2).sum(dim=1) - squares
    return float((pair_sum / (sizes * (sizes - 1))).mean())
