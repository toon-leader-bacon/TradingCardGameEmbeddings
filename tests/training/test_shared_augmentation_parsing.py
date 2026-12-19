"""Tests for the shared_augmentations: section parser."""

from typing import Any

import pytest

from src.schema.game_id import GameId
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.shared_augmentation_parsing import (
    DEFAULT_SHARED_AUGMENTATIONS,
    NamedSuite,
    NoSuite,
    SharedAugmentations,
    parse_shared_augmentations,
)


def _parsed(raw: Any) -> SharedAugmentations:
    return parse_shared_augmentations(ConfigSection(raw, "shared_augmentations"))


class TestParse:
    def test_the_documented_example(self) -> None:
        shared = _parsed(
            {
                "every_card": "light_drop",
                "games": {"mtg": "mtg_heavy", "gundam": "none"},
            }
        )

        assert shared.every_card == NamedSuite("light_drop")
        assert shared.games == {
            GameId.MTG: NamedSuite("mtg_heavy"),
            GameId.GUNDAM: NoSuite(),
        }
        assert shared.chain_names == frozenset({"light_drop", "mtg_heavy"})

    def test_an_empty_section_is_the_default(self) -> None:
        shared = _parsed({})

        assert shared == DEFAULT_SHARED_AUGMENTATIONS
        assert shared.chain_names == frozenset()

    def test_every_card_none_is_no_suite(self) -> None:
        assert _parsed({"every_card": "none"}).every_card == NoSuite()


class TestRefuses:
    @pytest.mark.parametrize(
        "raw, match",
        [
            ({"games": {"chess": "x"}}, "chess"),
            ({"every_card": 3}, "every_card"),
            ({"games": {"mtg": ["x"]}}, "mtg"),
            ({"surprise": "x"}, "surprise"),
        ],
    )
    def test_a_bad_section(self, raw: Any, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            _parsed(raw)
