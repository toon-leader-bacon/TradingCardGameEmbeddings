"""Small hand-built scoring sets for the device_scoring tests."""

from uuid import UUID, uuid5

import torch

from src.data_refinement.snapshots.stamps import CardSnapshotStamp
from src.evaluation.device_scoring.scoring_sets import (
    GameScoringSet,
    LabelColumn,
    RowSpaceKey,
    ScoringDecks,
    ScoringRows,
)
from src.schema.game_id import GameId
from src.schema.holdout import HeldOutGames, HoldoutSpec

STAMP = CardSnapshotStamp("binder-v1", 1)
HOLDOUT = HoldoutSpec(seed=0, tier_ratios=(8, 1, 1), held_out_games=HeldOutGames())
_NAMESPACE = UUID("6a1f0c2e-3b4d-4e5f-8a9b-0c1d2e3f4a5b")


def key(count: int, game: GameId = GameId.MTG) -> RowSpaceKey:
    """A row space of count rows."""
    return RowSpaceKey(game, STAMP, HOLDOUT, count)


def mask(count: int, rows: list[int] | None = None) -> torch.Tensor:
    """bool [count]: True at rows (every row when rows is None)."""
    if rows is None:
        return torch.ones(count, dtype=torch.bool)
    result = torch.zeros(count, dtype=torch.bool)
    result[rows] = True
    return result


def scoring_rows(
    count: int,
    pool: list[int] | None = None,
    train_tier: list[int] | None = None,
    played: list[int] | None = None,
) -> ScoringRows:
    """Row roles over count rows; None = every row."""
    return ScoringRows(
        key(count), mask(count, pool), mask(count, train_tier), mask(count, played)
    )


def scoring_decks(decks: list[list[int]]) -> ScoringDecks:
    """decks as a ScoringDecks CSR with made-up uuids."""
    sizes = torch.tensor([len(deck) for deck in decks], dtype=torch.int64)
    offsets = torch.zeros(len(decks) + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(sizes, dim=0)
    members = torch.tensor([row for deck in decks for row in deck], dtype=torch.int64)
    uuids = tuple(uuid5(_NAMESPACE, str(d)) for d in range(len(decks)))
    return ScoringDecks(offsets, members, uuids)


def label_column(codes: list[int], grouping: str = "class") -> LabelColumn:
    """A label column with names "l0", "l1", ... up to the largest code."""
    names = tuple(f"l{code}" for code in range(max(max(codes), 0) + 1))
    return LabelColumn(grouping, torch.tensor(codes, dtype=torch.int64), names)


def scoring_set(
    count: int,
    decks: list[list[int]] | None = None,
    labels: tuple[LabelColumn, ...] = (),
    population: list[int] | None = None,
    rows: ScoringRows | None = None,
) -> GameScoringSet:
    """A whole set over count rows."""
    return GameScoringSet(
        rows if rows is not None else scoring_rows(count),
        None if decks is None else scoring_decks(decks),
        labels,
        mask(count, population),
    )
