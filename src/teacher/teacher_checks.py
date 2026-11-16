"""Checks a student makes of the teachers it is given: the TRAIN and TEST
teachers are both there, and each was built for this game, from this card
snapshot, under this run's holdout. The object trainer's NeighbourDealer
and the resident trainer's assembly both call them."""

from typing import Mapping

from src.data_refinement.snapshots.stamps import CardSnapshotStamp
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.teacher.teacher_cache import Teacher

# A student trains on TRAIN and scores TEST every round
_REQUIRED_SPLITS = (Split.TRAIN, Split.TEST)


def require_teacher_matches(
    teacher: Teacher,
    game: GameId,
    card_snapshot: CardSnapshotStamp,
    holdout: HoldoutSpec,
) -> None:
    """Raise unless teacher is game's, was built from card_snapshot, and
    its stamp was made under holdout: deck_split_key ==
    holdout.deck_split_key(game) and card_tier_key ==
    holdout.card_tier_key() (a student picks anchors by holdout.tier_of).

    Inputs: teacher, game, card_snapshot (the stamp the student's cards
        come from), holdout (the run's).
    Output: none. Side effects: none.
    Exceptions: ValueError naming the first disagreement.

    Example:
        >>> require_teacher_matches(teacher, GameId.MTG, card_snapshot, holdout)
    """
    stamp = teacher.table.stamp
    if teacher.table.source_game != game:
        problem = f"is a {teacher.table.source_game.value} teacher, not {game.value}"
    elif stamp.deck_snapshot.card_snapshot != card_snapshot:
        problem = "was built from another card snapshot"
    elif stamp.deck_split_key != holdout.deck_split_key(game):
        problem = "splits decks under another holdout"
    elif stamp.card_tier_key != holdout.card_tier_key():
        problem = "tiers cards under another holdout"
    else:
        return
    raise ValueError(f"the teacher {problem}")


def require_split_teachers(teachers: Mapping[Split, Teacher]) -> None:
    """Raise unless teachers has both a TRAIN and a TEST teacher.

    Inputs: teachers (one game's, by split). Output: none.
    Side effects: none.
    Exceptions: ValueError naming the missing splits.

    Example:
        >>> require_split_teachers({Split.TRAIN: train, Split.TEST: test})
    """
    missing = [split.value for split in _REQUIRED_SPLITS if split not in teachers]
    if missing:
        raise ValueError(f"needs teachers for {missing}")
