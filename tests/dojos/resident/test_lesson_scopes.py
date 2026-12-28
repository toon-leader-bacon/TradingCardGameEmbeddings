"""Lesson scopes: keys, their numbering, and a contrastive dojo's key."""

import pytest

from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    ContrastiveStyleKind,
    DeckPositivesSpec,
    NeighbourLoss,
    PositiveSourceSpec,
    TeacherNeighbourPositivesSpec,
)
from src.dojos.resident.head_reset_policy import NeverReset
from src.dojos.resident.lesson_scopes import (
    STEP_KEY,
    STEP_SCOPE,
    LessonScope,
    ScopeKey,
    ScopeKind,
    ScopeNumbering,
)
from src.schema.game_id import GameId


def _spec(
    positives: PositiveSourceSpec = DeckPositivesSpec(),
    scope: LessonScope | None = None,
) -> ContrastiveDojoSpec:
    return ContrastiveDojoSpec(
        "decks.mtg", GameId.MTG, None, NeverReset(), positives, scope=scope
    )


class TestNumbering:
    def test_the_step_is_step_scope_and_others_number_on_first_sight(self) -> None:
        scopes = ScopeNumbering()
        game = ScopeKey.of(LessonScope.GAME, dojo="a", game=GameId.MTG)

        assert scopes.id_of(STEP_KEY) == STEP_SCOPE
        assert scopes.id_of(game) == 1
        assert (
            scopes.id_of(ScopeKey.of(LessonScope.DOJO, dojo="a", game=GameId.MTG)) == 2
        )
        assert (
            scopes.id_of(ScopeKey.of(LessonScope.GAME, dojo="b", game=GameId.MTG)) == 1
        )

    def test_a_configured_step_scope_is_the_step_key(self) -> None:
        assert ScopeKey.of(LessonScope.STEP, dojo="a", game=GameId.MTG) == STEP_KEY


class TestContrastiveScope:
    def test_unset_is_the_step(self) -> None:
        assert _spec().scope_key() == STEP_KEY

    def test_a_dojo_scope_is_its_own(self) -> None:
        assert _spec(scope=LessonScope.DOJO).scope_key() == ScopeKey(
            ScopeKind.DOJO, "decks.mtg"
        )

    def test_teacher_kl_is_forced_to_its_teacher(self) -> None:
        kl = TeacherNeighbourPositivesSpec("ppmi", NeighbourLoss.KL)

        assert _spec(kl).scope_key() == ScopeKey.of_teacher("ppmi", GameId.MTG)

    def test_teacher_kl_takes_no_scope(self) -> None:
        kl = TeacherNeighbourPositivesSpec("ppmi", NeighbourLoss.KL)

        with pytest.raises(ValueError, match="takes no scope"):
            _spec(kl, LessonScope.GAME)

    def test_teacher_info_nce_follows_its_setting(self) -> None:
        nce = TeacherNeighbourPositivesSpec("ppmi")

        assert _spec(nce, LessonScope.GAME).scope_key().kind is ScopeKind.GAME

    def test_odd_one_out_takes_no_scope(self) -> None:
        with pytest.raises(ValueError, match="odd-one-out"):
            ContrastiveDojoSpec(
                "ooo.mtg",
                GameId.MTG,
                None,
                NeverReset(),
                DeckPositivesSpec(),
                per_group=3,
                style=ContrastiveStyleKind.ODD_ONE_OUT,
                scope=LessonScope.DOJO,
            )
