"""Card codes: (game index << 32) | row."""

import numpy as np
import pytest

from src.schema.game_id import GameId, game_index_of
from src.utils.step_planning.card_codes import card_codes


class TestCardCodes:
    def test_a_code_holds_the_game_and_the_row(self) -> None:
        codes = card_codes(GameId.GUNDAM, np.array([0, 9]))

        assert (codes >> 32).tolist() == [game_index_of(GameId.GUNDAM)] * 2
        assert (codes & 0xFFFFFFFF).tolist() == [0, 9]

    def test_games_differ(self) -> None:
        row = np.array([4])
        assert card_codes(GameId.MTG, row)[0] != card_codes(GameId.GUNDAM, row)[0]

    def test_a_negative_row_is_refused(self) -> None:
        with pytest.raises(ValueError, match="rows >= 0"):
            card_codes(GameId.MTG, np.array([-1]))
