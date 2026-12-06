"""Small teachers over two_games' MTG cards, and a fake TeacherShelf, for
the teacher neighbour tests.

The teacher holds every MTG card but the Unknown sentinel (row 5), in
card row order, with seeded random vectors; each card's neighbours are
all the others, most similar first (TopKNeighbours(11)). Under HOLDOUT
the tiers are contrastive_fakes.OWN_TIER_ROWS.
"""

from typing import Mapping

import numpy as np

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.stamps import DeckSnapshotStamp
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.teacher.neighbour_rules import TopKNeighbours
from src.teacher.teacher_cache import Teacher
from src.teacher.teacher_neighbours import find_neighbours
from src.teacher.teacher_table import TeacherStamp, TeacherTable

# The sentinel's row in two_games' MTG snapshot
SENTINEL_ROW = 5


def teacher_of(
    cards: CardSnapshot,
    zero_rows: tuple[int, ...] = (),
    fit_digest: str = "digest",
    neighbours: int = 11,
) -> Teacher:
    """A teacher over cards' MTG rows (sentinel dropped). zero_rows (card
    rows) get an all-zero vector: confident but not covered."""
    rows = [row for row in range(cards.card_count) if row != SENTINEL_ROW]
    vectors = np.random.default_rng(0).normal(size=(len(rows), 4)).astype(np.float32)
    for row in zero_rows:
        vectors[rows.index(row)] = 0.0
    stamp = TeacherStamp(
        DeckSnapshotStamp(cards.stamp, "box v1", 1), "split", "tier", fit_digest
    )
    table = TeacherTable(
        source_game=GameId.MTG,
        card_uuids=tuple(cards.card_uuids[row] for row in rows),
        vectors=vectors,
        deck_counts=np.full(len(rows), 10, dtype=np.int64),
        confident=np.ones(len(rows), dtype=bool),
        stamp=stamp,
    )
    return Teacher(table, find_neighbours(table, TopKNeighbours(neighbours)))


def views_of(teacher: Teacher, test: bool = False) -> dict[Split, Teacher]:
    """teacher as the TRAIN and VALIDATION views (and TEST when asked)."""
    splits = list(Split) if test else [Split.TRAIN, Split.VALIDATION]
    return {split: teacher for split in splits}


class FakeTeacherShelf:
    """Satisfies TeacherShelf: named views, counting requests."""

    def __init__(self, teachers: Mapping[str, Mapping[Split, Teacher]]) -> None:
        self._teachers = teachers
        self.requests = 0

    def teachers_of(self, name: str, game: GameId) -> Mapping[Split, Teacher]:
        self.requests += 1
        if name not in self._teachers:
            raise ValueError(f"teacher {name!r} is not in the config's teachers")
        return self._teachers[name]
