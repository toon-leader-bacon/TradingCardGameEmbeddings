"""DeckScore: one deck's same-deck retrieval AUC per anchor card. Private
to DeckRetrievalAuc (single consumer); the per-anchor statistic is
device_scoring.deck_auc.anchor_aucs."""

from dataclasses import dataclass
from uuid import UUID

import numpy as np

from src.schema.game_id import GameId


# eq=False: numpy fields have no single-bool equality
@dataclass(frozen=True, eq=False)
class DeckScore:
    """One scored deck.

    anchor_aucs: float64 (n_cards,), anchor i's Mann-Whitney AUC.
    anchor_is_train: bool (n_cards,), anchor i's holdout tier is TRAIN.
    n_cards: the deck's cards found in the table (>= 2).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError unless anchor_aucs and anchor_is_train are 1-D,
        of equal length, with at least 2 anchors.
    """

    deck_uuid: UUID
    source_game: GameId
    anchor_aucs: np.ndarray
    anchor_is_train: np.ndarray

    def __post_init__(self) -> None:
        shapes = (self.anchor_aucs.shape, self.anchor_is_train.shape)
        if self.anchor_aucs.ndim != 1 or shapes[0] != shapes[1]:
            raise ValueError(f"anchor arrays must be 1-D and aligned, got {shapes}")
        if len(self.anchor_aucs) < 2:
            raise ValueError(f"a deck needs >= 2 anchors, got {len(self.anchor_aucs)}")

    @property
    def n_cards(self) -> int:
        """Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return len(self.anchor_aucs)

    @property
    def n_train_anchors(self) -> int:
        """Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return int(np.count_nonzero(self.anchor_is_train))

    @property
    def n_heldout_anchors(self) -> int:
        """Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return self.n_cards - self.n_train_anchors

    @property
    def auc(self) -> float:
        """Mean anchor AUC.

        Inputs: none. Output: float in [0, 1]. Side effects: none.
        Exceptions: none.

        Example:
            >>> score.auc
            0.81
        """
        return float(self.anchor_aucs.mean())

    def tier_auc(self, train: bool) -> float | None:
        """Mean AUC of the TRAIN anchors (train=True) or the non-TRAIN
        anchors (train=False); None when the deck has no anchor of that tier.

        Inputs: train (bool). Output: float or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> score.tier_auc(train=False)
            0.77
        """
        chosen = self.anchor_aucs[self.anchor_is_train == train]
        return float(chosen.mean()) if len(chosen) else None
