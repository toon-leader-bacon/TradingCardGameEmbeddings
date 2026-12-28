"""VisibleCards: which cards a step's lessons may read."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.step_planning.visible_cards import VisibleCards


def _shapes() -> Any:
    """A forest stand-in: MTG's 3 cards, then Gundam's 2."""
    return SimpleNamespace(
        card_counts={GameId.MTG: 3, GameId.GUNDAM: 2},
        card_starts={GameId.MTG: 0, GameId.GUNDAM: 3},
        card_total=5,
    )


class TestVisibleCards:
    def test_game_masks_join_in_run_order(self) -> None:
        masks = {
            GameId.MTG: np.array([True, False, True]),
            GameId.GUNDAM: np.array([False, True]),
        }

        visible = VisibleCards.of_games(Split.TRAIN, masks, _shapes())

        assert visible.mask.tolist() == [True, False, True, False, True]

    def test_hidden_is_present_and_masked(self) -> None:
        visible = VisibleCards(Split.TRAIN, np.array([True, False]))

        assert visible.hidden(np.array([-1, 0, 1])).tolist() == [False, False, True]

    def test_a_missing_game_is_refused(self) -> None:
        with pytest.raises(ValueError, match="games"):
            VisibleCards.of_games(
                Split.TRAIN, {GameId.MTG: np.ones(3, dtype=bool)}, _shapes()
            )

    def test_a_mask_of_another_length_is_refused(self) -> None:
        masks = {GameId.MTG: np.ones(2, bool), GameId.GUNDAM: np.ones(2, bool)}
        with pytest.raises(ValueError, match="mtg"):
            VisibleCards.of_games(Split.TRAIN, masks, _shapes())

    def test_every_card_hides_none(self) -> None:
        visible = VisibleCards.every_card(Split.TEST, _shapes())

        assert visible.mask.all() and len(visible.mask) == 5

    def test_a_mask_is_bool(self) -> None:
        with pytest.raises(ValueError, match="bool"):
            VisibleCards(Split.TRAIN, np.ones(2, dtype=np.int8))
