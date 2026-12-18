"""Tests for the deck box catalog: box names per game, their paths and
the name check; and the deck snapshot directory per box."""

from pathlib import Path

import pytest

from src.data_refinement.deck_box.deck_box import DeckBox
from src.data_refinement.deck_box.deck_box_catalog import (
    ISOTROPIC_BOX,
    ISOTROPIC_DECK_BOX_PATH,
    MAIN_BOX,
    boxes_of,
    deck_box_path,
    require_box_of,
)
from src.data_refinement.metrics.isotropic import deck_box_path as isotropic_paths
from src.data_refinement.snapshots.deck_snapshot import DeckSnapshot
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId


def test_every_game_has_its_main_box_first() -> None:
    assert boxes_of(GameId.MTG)[0] == MAIN_BOX
    assert boxes_of(GameId.DOMINION) == (MAIN_BOX, ISOTROPIC_BOX)
    assert boxes_of(GameId.GWENT) == (MAIN_BOX,)


def test_paths_of_the_main_and_a_custom_box() -> None:
    assert deck_box_path(GameId.MTG, MAIN_BOX) == DeckBox.default_output_path(
        GameId.MTG
    )
    assert deck_box_path(GameId.DOMINION, ISOTROPIC_BOX) == ISOTROPIC_DECK_BOX_PATH
    assert isotropic_paths.ISOTROPIC_DECK_BOX_PATH == ISOTROPIC_DECK_BOX_PATH


def test_a_custom_box_of_another_game_is_refused() -> None:
    with pytest.raises(KeyError, match="holds no mtg decks"):
        deck_box_path(GameId.MTG, ISOTROPIC_BOX)


def test_an_unknown_name_is_refused() -> None:
    with pytest.raises(KeyError, match="catalog"):
        deck_box_path(GameId.MTG, "kingdoms")
    with pytest.raises(ValueError, match="catalog"):
        require_box_of(GameId.MTG, "kingdoms")
    with pytest.raises(ValueError, match="holds no mtg decks"):
        require_box_of(GameId.MTG, ISOTROPIC_BOX)


def test_snapshot_directories_nest_custom_boxes() -> None:
    main = DeckSnapshot.default_directory(GameId.DOMINION)
    custom = DeckSourceId(GameId.DOMINION, ISOTROPIC_BOX).snapshot_directory()
    assert custom == main / ISOTROPIC_BOX
    assert DeckSourceId.main(GameId.MTG).snapshot_directory() == Path(
        DeckSnapshot.default_directory(GameId.MTG)
    )
