"""Small deck snapshots over two_games' MTG cards, their deck splits, and
a fake shelf, for the deck table and contrastive dojo tests."""

from pathlib import Path
from typing import Any

import numpy as np

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.deck_snapshot import DeckSnapshot
from src.data_refinement.snapshots.stamps import (
    DECK_SNAPSHOT_FORMAT_VERSION,
    DeckSnapshotStamp,
)
from src.dojos.file_managers.deck_split_index import DeckSplitIndex
from src.schema.game_id import GameId
from src.schema.holdout import TIER_ORDER, HoldoutSpec
from src.schema.splits import Split

# Seed 10 puts four of the twelve MTG cards in each tier: TRAIN
# {3, 9, 10, 11}, VALIDATION {2, 7, 8, 12}, TEST {0, 1, 4, 6}
HOLDOUT = HoldoutSpec(10, (1, 1, 1), frozenset())

# Decks as card indices (the snapshot keeps them ascending); row 5 is
# MTG's Unknown sentinel; deck 2 is empty
DECKS = [[0, 1, 2, 3, 8, 9], [4, 5], [], [6, 7, 10, 11]]
DECK_SPLITS = [Split.TRAIN, Split.VALIDATION, Split.TRAIN, Split.TEST]
SPLIT_CODES = {Split.TRAIN: 0, Split.VALIDATION: 1, Split.TEST: 2}


def tier_ranks(cards: CardSnapshot, holdout: HoldoutSpec = HOLDOUT) -> list[int]:
    """Each row's tier rank under holdout, the sentinel ranking last."""
    return [
        (
            len(TIER_ORDER)
            if row == cards.unknown_index
            else TIER_ORDER.index(holdout.tier_of(uuid, GameId.MTG))
        )
        for row, uuid in enumerate(cards.card_uuids)
    ]


def deck_snapshot(cards: CardSnapshot, decks: list[list[int]] = DECKS) -> DeckSnapshot:
    """decks as a deck snapshot over cards (one copy of each entry; deck
    uuids from deck_uuid_bytes)."""
    lengths = [len(deck) for deck in decks]
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    indices = np.array([i for deck in decks for i in deck], dtype=np.uint16)
    stamp = DeckSnapshotStamp(cards.stamp, "box v1", DECK_SNAPSHOT_FORMAT_VERSION)
    uuids = deck_uuid_bytes(len(decks))
    counts = np.ones(len(indices), dtype=np.uint8)
    table: Any = None
    return DeckSnapshot(stamp, cards, uuids, offsets, indices, counts, table)


def deck_uuid_bytes(count: int) -> np.ndarray:
    """count ascending deck uuids: deck d's last byte is d + 1."""
    result = np.zeros((count, 16), dtype=np.uint8)
    result[:, -1] = np.arange(1, count + 1)
    return result


def deck_splits(
    snapshot: DeckSnapshot, splits: list[Split] = DECK_SPLITS
) -> DeckSplitIndex:
    """A deck split of snapshot putting deck d in splits[d]."""
    codes = np.array([SPLIT_CODES[split] for split in splits], dtype=np.uint8)
    return DeckSplitIndex("key", snapshot.stamp, codes)


class FakeShelf:
    """Hands out one deck snapshot (whatever the game) and its decks'
    splits; counts its calls."""

    def __init__(
        self, snapshot: DeckSnapshot, splits: list[Split] = DECK_SPLITS
    ) -> None:
        self._snapshot = snapshot
        self._splits = splits
        self.calls = 0

    def deck_snapshot(
        self, game: GameId, path: Path, box: str = "main"
    ) -> DeckSnapshot:
        self.calls += 1
        return self._snapshot

    def deck_split_index(
        self, snapshot: DeckSnapshot, holdout: HoldoutSpec
    ) -> DeckSplitIndex:
        return deck_splits(snapshot, self._splits)
