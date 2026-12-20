"""Tests for game_index_of and game_at."""

import pytest

from src.schema.game_id import GameId, game_at, game_index_of


def test_every_game_round_trips() -> None:
    for game in GameId:
        assert game_at(game_index_of(game)) is game


def test_the_indices_are_declaration_order() -> None:
    assert [game_index_of(game) for game in GameId] == list(range(len(GameId)))


@pytest.mark.parametrize("index", [len(GameId), -1])
def test_an_index_outside_the_enum_is_refused(index: int) -> None:
    with pytest.raises(IndexError):
        game_at(index)
