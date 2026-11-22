from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from src.data_refinement.snapshots.stamps import CardSnapshotStamp
from src.schema.game_id import GameId
from src.schema.holdout import HeldOutGames, HoldoutSpec
from src.schema.splits import Split
from src.teacher.teacher_checks import require_split_teachers, require_teacher_matches
from tests.teacher.teacher_fixtures import stamp, table_of

_HOLDOUT = HoldoutSpec(
    seed=0,
    tier_ratios=(8, 1, 1),
    held_out_games=HeldOutGames(),
    deck_split_ratios=(8, 1, 1),
)
_CARD_SNAPSHOT = CardSnapshotStamp("binder-v1", 1)


def _teacher(game: GameId = GameId.MTG, **stamp_changes: Any) -> Any:
    """A stand-in Teacher: the checks read only its table."""
    teacher_stamp = replace(
        stamp(),
        deck_split_key=_HOLDOUT.deck_split_key(game),
        card_tier_key=_HOLDOUT.card_tier_key(),
    )
    teacher_stamp = replace(teacher_stamp, **stamp_changes)
    table = replace(table_of([[1.0, 0.0]]), source_game=game, stamp=teacher_stamp)
    return SimpleNamespace(table=table)


class TestRequireTeacherMatches:
    def test_a_matching_teacher_passes(self) -> None:
        require_teacher_matches(_teacher(), GameId.MTG, _CARD_SNAPSHOT, _HOLDOUT)

    def test_another_game_is_refused(self) -> None:
        teacher = _teacher(GameId.FLESH_AND_BLOOD)
        with pytest.raises(ValueError, match="flesh_and_blood teacher, not mtg"):
            require_teacher_matches(teacher, GameId.MTG, _CARD_SNAPSHOT, _HOLDOUT)

    def test_another_card_snapshot_is_refused(self) -> None:
        other = CardSnapshotStamp("binder-v2", 1)
        with pytest.raises(ValueError, match="another card snapshot"):
            require_teacher_matches(_teacher(), GameId.MTG, other, _HOLDOUT)

    def test_another_deck_split_is_refused(self) -> None:
        teacher = _teacher(deck_split_key="other")
        with pytest.raises(ValueError, match="splits decks under another holdout"):
            require_teacher_matches(teacher, GameId.MTG, _CARD_SNAPSHOT, _HOLDOUT)

    def test_another_card_tiering_is_refused(self) -> None:
        teacher = _teacher(card_tier_key="other")
        with pytest.raises(ValueError, match="tiers cards under another holdout"):
            require_teacher_matches(teacher, GameId.MTG, _CARD_SNAPSHOT, _HOLDOUT)


class TestRequireSplitTeachers:
    def test_train_and_test_pass(self) -> None:
        require_split_teachers({Split.TRAIN: _teacher(), Split.TEST: _teacher()})

    def test_a_missing_split_is_named(self) -> None:
        with pytest.raises(ValueError, match=r"\['test'\]"):
            require_split_teachers({Split.TRAIN: _teacher()})
        with pytest.raises(ValueError, match=r"\['train', 'test'\]"):
            require_split_teachers({Split.VALIDATION: _teacher()})
