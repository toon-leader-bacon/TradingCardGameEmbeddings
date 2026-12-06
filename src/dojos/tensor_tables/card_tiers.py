"""Card tier ranks: each card snapshot row's tier as its index in
TIER_ORDER (TRAIN, VALIDATION, TEST), the Unknown sentinel after every
tier. Deck tables order entries by rank; the metric tables split and
filter examples by it."""

import numpy as np

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.schema.holdout import TIER_ORDER, HoldoutSpec

# The Unknown sentinel's rank: after every tier
UNKNOWN_RANK = len(TIER_ORDER)


def tier_ranks(card_snapshot: CardSnapshot, holdout: HoldoutSpec) -> np.ndarray:
    """Each card row's tier rank: its tier's index in TIER_ORDER, the
    Unknown sentinel UNKNOWN_RANK.

    Inputs: card_snapshot, holdout. Output: uint8 [card rows].
    Side effects: none (one tier_mask per tier). Exceptions: none.

    Example:
        >>> tier_ranks(snapshot, holdout)[:4]
        array([0, 2, 0, 1], dtype=uint8)
    """
    result = np.full(card_snapshot.card_count, UNKNOWN_RANK, dtype=np.uint8)
    for rank, tier in enumerate(TIER_ORDER):
        result[card_snapshot.tier_mask(holdout, frozenset({tier}))] = rank
    return result
