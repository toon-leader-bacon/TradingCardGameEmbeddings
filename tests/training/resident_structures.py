"""Hand-built deck snapshots, split indexes, teachers and inputs over a
resident_fixtures row space, for the positive-structure, sampling and
loss tests. Nothing is read from disk."""

from uuid import UUID, uuid5

import numpy as np
import torch

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.deck_snapshot import DeckSnapshot
from src.data_refinement.snapshots.stamps import DeckSnapshotStamp
from src.dojos.file_managers.deck_split_index import DeckSplitIndex
from src.schema.game_id import GameId
from src.schema.holdout import HeldOutGames, HoldoutSpec
from src.schema.splits import Split
from src.teacher.neighbour_rules import TopKNeighbours
from src.teacher.teacher_cache import Teacher
from src.teacher.teacher_neighbours import TeacherNeighbours
from src.teacher.teacher_table import TeacherStamp, TeacherTable
from src.training.resident_training.card_inputs import CardInputs
from src.training.resident_training.card_rows import CardRows, card_rows_of
from src.training.resident_training.positive_groups import (
    CsrRows,
    DeckGroups,
    NeighbourLists,
)
from src.training.resident_training.variants.variant_factory import (
    VariantRecipe,
    VariantSpec,
    VariantTally,
)
from src.training.resident_training.variants.variant_steps import MaskRandomKeys
from tests.training.resident_fixtures import STAMP, mtg_cards, snapshot_of

# Every card TRAIN tier, every deck TRAIN split: visibility is "not the
# sentinel", so tests control everything else by hand
ALL_TRAIN = HoldoutSpec(
    seed=0,
    tier_ratios=(1, 0, 0),
    held_out_games=HeldOutGames(),
    deck_split_ratios=(1, 0, 0),
)
# Mixed tiers, for the visibility and anchor-tier rules
MIXED = HoldoutSpec(
    seed=0,
    tier_ratios=(2, 1, 1),
    held_out_games=HeldOutGames(),
    deck_split_ratios=(8, 1, 1),
)
DECK_STAMP = DeckSnapshotStamp(STAMP, "box-v1", 1)
_DECK_NAMESPACE = UUID("2b0f8c3e-6d1a-4f5b-9e7c-0a3d5f8b1c42")
WIDTH = 4


def card_snapshot(card_count: int, sentinel_row: int = 0) -> CardSnapshot:
    """A CardSnapshot of card_count MTG cards, sentinel at sentinel_row."""
    return snapshot_of(mtg_cards(card_count), sentinel_row=sentinel_row)


def rows_of(
    card_count: int, holdout: HoldoutSpec = ALL_TRAIN, sentinel_row: int = 0
) -> CardRows:
    """The row space of card_snapshot(card_count) under holdout."""
    return card_rows_of(card_snapshot(card_count, sentinel_row), holdout)


def deck_snapshot_of(
    snapshot: CardSnapshot,
    decks: list[list[int]],
    stamp: DeckSnapshotStamp = DECK_STAMP,
) -> DeckSnapshot:
    """A DeckSnapshot whose deck d holds the card rows decks[d] (a real
    snapshot lists each distinct card once, ascending)."""
    lengths = [len(deck) for deck in decks]
    offsets = np.zeros(len(decks) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(lengths)
    indices = np.array([row for deck in decks for row in deck], dtype=np.uint16)
    uuids = np.stack(
        [
            np.frombuffer(uuid5(_DECK_NAMESPACE, str(d)).bytes, dtype=np.uint8)
            for d in range(len(decks))
        ]
    )
    counts = np.ones(len(indices), dtype=np.uint8)
    return DeckSnapshot(stamp, snapshot, uuids, offsets, indices, counts, None)


def split_index_of(
    decks: DeckSnapshot, holdout: HoldoutSpec, splits: list[Split]
) -> DeckSplitIndex:
    """A DeckSplitIndex putting deck d in splits[d]."""
    codes = {Split.TRAIN: 0, Split.TEST: 1, Split.VALIDATION: 2}
    return DeckSplitIndex(
        holdout.deck_split_key(decks.source_game),
        decks.stamp,
        np.array([codes[split] for split in splits], dtype=np.uint8),
    )


def teacher_of(
    rows: CardRows,
    card_rows: list[int],
    vectors: list[list[float]],
    neighbours: list[list[tuple[int, float]]],
    confident: list[bool] | None = None,
    stamp: TeacherStamp | None = None,
) -> Teacher:
    """A Teacher over card_rows (teacher row r is card row card_rows[r]),
    with neighbours[r] its (teacher row, cosine) list, cosine-descending;
    stamp defaults to one no holdout matches (matching_stamp gives one
    that passes require_teacher_matches)."""
    if stamp is None:
        stamp = TeacherStamp(DECK_STAMP, "split-key", "tier-key", "digest")
    table = TeacherTable(
        source_game=rows.game,
        card_uuids=tuple(rows.card_uuids[row] for row in card_rows),
        vectors=np.array(vectors, dtype=np.float32),
        deck_counts=np.ones(len(card_rows), dtype=np.int64),
        confident=np.array(
            confident if confident is not None else [True] * len(card_rows)
        ),
        stamp=stamp,
    )
    offsets = np.zeros(len(neighbours) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(row) for row in neighbours])
    return Teacher(
        table,
        TeacherNeighbours(
            stamp,
            TopKNeighbours(k=max(1, max(len(row) for row in neighbours))),
            offsets,
            np.array([n for row in neighbours for n, _ in row], dtype=np.int32),
            np.array([c for row in neighbours for _, c in row], dtype=np.float32),
        ),
    )


def matching_stamp(holdout: HoldoutSpec) -> TeacherStamp:
    """A stamp require_teacher_matches accepts for an MTG teacher of
    DECK_STAMP's decks under holdout."""
    return TeacherStamp(
        DECK_STAMP,
        holdout.deck_split_key(GameId.MTG),
        holdout.card_tier_key(),
        "digest",
    )


def csr_of(
    groups: list[list[int]], weights: list[list[float]] | None = None
) -> CsrRows:
    """A CsrRows over the given groups of card rows."""
    offsets = np.zeros(len(groups) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(group) for group in groups])
    flat_weights = (
        None
        if weights is None
        else torch.tensor([w for row in weights for w in row], dtype=torch.float32)
    )
    return CsrRows(
        torch.from_numpy(offsets),
        torch.tensor([m for group in groups for m in group], dtype=torch.int32),
        flat_weights,
    )


def deck_groups(rows: CardRows, split: Split, groups: list[list[int]]) -> DeckGroups:
    """DeckGroups straight from card-row groups."""
    return DeckGroups(rows, split, csr_of(groups), 0)


def neighbour_lists(
    rows: CardRows,
    split: Split,
    anchors: list[int],
    neighbours: list[list[int]],
    weights: list[list[float]] | None = None,
) -> NeighbourLists:
    """NeighbourLists straight from anchors and their neighbour rows."""
    weights = weights or [[1.0] * len(row) for row in neighbours]
    return NeighbourLists(
        rows,
        split,
        torch.tensor(anchors, dtype=torch.int32),
        csr_of(neighbours, weights),
        False,
        0,
    )


def inputs_of(
    rows: CardRows, variant_weights: tuple[float, ...] = (1.0,)
) -> CardInputs:
    """A CardInputs over rows: row r's features are r in every column, so a
    gathered batch shows which rows it holds."""
    spec = VariantSpec(
        tuple(
            VariantRecipe(f"slot{i}", () if i == 0 else (MaskRandomKeys(i),), weight)
            for i, weight in enumerate(variant_weights)
        )
    )
    count = len(variant_weights)
    features = (
        torch.arange(rows.count, dtype=torch.float16)
        .reshape(-1, 1, 1)
        .expand(rows.count, count, WIDTH)
        .contiguous()
    )
    cards = rows.count - 1
    tally = VariantTally(cards, 0, (cards,) + (0,) * (count - 1), (0,) * count)
    return CardInputs(
        rows,
        spec,
        features,
        torch.tensor(spec.weights(), dtype=torch.float32),
        tally,
    )
