"""parse_holdout's held_out_games forms, and ConfigSection.holds_mapping."""

from typing import Any

import pytest

from src.schema.game_id import GameId
from src.schema.holdout import HeldOutGames, HeldOutTier
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.common.config_parsing.holdout_parsing import parse_holdout


def _parse(held_out_games: Any = None):
    document: dict[str, Any] = {"seed": 0, "tier_ratios": [8, 1, 1]}
    if held_out_games is not None:
        document["held_out_games"] = held_out_games
    return parse_holdout(ConfigSection(document, "holdout"))


class TestHeldOutGamesForms:
    def test_absent_holds_nothing_out(self) -> None:
        assert _parse().held_out_games == HeldOutGames()

    def test_a_plain_list_is_validation_tier(self) -> None:
        held_out = _parse(["gwent"]).held_out_games
        assert held_out == HeldOutGames.of_tiers(validation={GameId.GWENT})

    def test_the_mapping_form_sets_each_tier(self) -> None:
        held_out = _parse({"test": ["gundam"], "validation": ["gwent"]}).held_out_games
        assert held_out[GameId.GUNDAM] is HeldOutTier.TEST
        assert held_out[GameId.GWENT] is HeldOutTier.VALIDATION

    def test_either_tier_may_be_left_out(self) -> None:
        held_out = _parse({"test": ["gundam"]}).held_out_games
        assert held_out == HeldOutGames.of_tiers(test={GameId.GUNDAM})

    def test_a_game_under_both_tiers_is_refused(self) -> None:
        with pytest.raises(ValueError, match="holdout.held_out_games.*gwent"):
            _parse({"test": ["gwent"], "validation": ["gwent"]})

    def test_an_unknown_tier_key_is_refused(self) -> None:
        with pytest.raises(ValueError, match="train"):
            _parse({"train": ["mtg"]})

    def test_a_scalar_names_both_forms(self) -> None:
        with pytest.raises(ValueError, match=r"test: \[games\]"):
            _parse("gwent")

    def test_an_unknown_game_is_refused(self) -> None:
        with pytest.raises(ValueError, match="chess"):
            _parse({"test": ["chess"]})


class TestHoldsMapping:
    def test_a_mapping_a_list_and_an_absent_key(self) -> None:
        section = ConfigSection({"m": {"a": 1}, "l": [1]}, "x")
        assert section.holds_mapping("m")
        assert not section.holds_mapping("l") and not section.holds_mapping("z")

    def test_it_does_not_count_as_reading(self) -> None:
        section = ConfigSection({"m": {}}, "x")
        section.holds_mapping("m")
        with pytest.raises(ValueError, match="m"):
            section.reject_unread_keys()
