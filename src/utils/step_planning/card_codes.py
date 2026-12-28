"""Card codes: a card named by its game and snapshot row as one int64,
(game_index_of(game) << 32) | row. Independent of the run's forest (no
run-wide card numbering), so host tables index cards by them
(StepCards.codes, a feed's card -> examples index, contrastive multiset
keys).
"""

import numpy as np

from src.schema.game_id import GameId, game_index_of

ABSENT_CODE = -1


def card_codes(game: GameId, rows: np.ndarray) -> np.ndarray:
    """rows of game as card codes.

    Inputs: game, rows (int [n], each >= 0).
    Output: int64 [n]. Side effects: none.
    Exceptions: ValueError for a negative row.

    Example:
        >>> codes = card_codes(GameId.MTG, np.array([5]))
        >>> int(codes[0]) & 0xFFFFFFFF
        5
    """
    if len(rows) and int(rows.min()) < 0:
        raise ValueError(f"card codes need rows >= 0, got {int(rows.min())}")
    result = (np.int64(game_index_of(game)) << np.int64(32)) | rows.astype(np.int64)
    return result
