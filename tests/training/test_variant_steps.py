import random

import pytest

from src.dojos.augmentation_defaults import deck_defining_fields
from src.dojos.mods.card_field_mods import (
    FieldMask,
    ShuffleKeysMod,
    shuffle_top_level_keys,
)
from src.dojos.mods.mod import MASK_TOKEN
from src.schema.game_id import GameId
from src.training.resident_training.variants.variant_steps import (
    MaskDeckFields,
    MaskRandomKeys,
    ShuffleKeys,
)
from tests.training.resident_fixtures import card_of, mtg_cards

_MTG_FIELDS = deck_defining_fields(GameId.MTG)


def _masked_keys(card_content: dict) -> set[str]:
    return {key for key, value in card_content.items() if value == MASK_TOKEN}


class TestDeckDefiningFields:
    def test_mtg_masks_set_and_legalities(self) -> None:
        assert _MTG_FIELDS == FieldMask.of_keys("set", "legalities")

    @pytest.mark.parametrize(
        "game",
        [GameId.DOMINION, GameId.YUGIOH, GameId.UNION_ARENA, GameId.RIFTBOUND],
    )
    def test_games_without_a_deck_naming_field_have_none(self, game: GameId) -> None:
        assert deck_defining_fields(game) is None


class TestMaskDeckFields:
    def test_masks_the_declared_group(self) -> None:
        card = mtg_cards(1)[0]

        masked = MaskDeckFields().applied_to(card, random.Random(0), _MTG_FIELDS)

        assert _masked_keys(masked.raw_content) == {"set", "legalities"}
        assert card.raw_content["set"] == "abc"  # never mutated

    @pytest.mark.parametrize("game", [GameId.DOMINION, GameId.RIFTBOUND])
    def test_a_game_without_a_group_masks_one_random_key(self, game: GameId) -> None:
        card = card_of({"name": "Village", "cost": "3", "types": ["Action"]}, game)

        masked = MaskDeckFields().applied_to(
            card, random.Random(0), deck_defining_fields(game)
        )

        assert len(_masked_keys(masked.raw_content)) == 1

    def test_a_card_lacking_its_games_group_masks_one_random_key(self) -> None:
        card = card_of({"name": "Token", "type_line": "Token", "power": "1"})

        masked = MaskDeckFields().applied_to(card, random.Random(0), _MTG_FIELDS)

        assert len(_masked_keys(masked.raw_content)) == 1


class TestMaskRandomKeys:
    def test_masks_count_distinct_keys(self) -> None:
        card = mtg_cards(1)[0]

        masked = MaskRandomKeys(3).applied_to(card, random.Random(0), None)

        assert len(_masked_keys(masked.raw_content)) == 3

    def test_never_picks_a_key_already_masked(self) -> None:
        card = card_of({"name": "a", "set": "abc", "power": "1"})
        first = MaskDeckFields().applied_to(card, random.Random(0), _MTG_FIELDS)

        for seed in range(20):
            masked = MaskRandomKeys(1).applied_to(first, random.Random(seed), None)
            assert _masked_keys(masked.raw_content) - {"set"} != set()

    def test_masks_what_is_left_when_count_exceeds_the_keys(self) -> None:
        card = card_of({"name": "a", "power": "1"})

        masked = MaskRandomKeys(5).applied_to(card, random.Random(0), None)

        assert _masked_keys(masked.raw_content) == {"name", "power"}

    def test_a_fully_masked_card_is_returned_as_is(self) -> None:
        card = card_of({"name": MASK_TOKEN})

        assert MaskRandomKeys(1).applied_to(card, random.Random(0), None) is card

    @pytest.mark.parametrize("count", [0, -1, True])
    def test_a_count_below_one_is_refused(self, count: int) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            MaskRandomKeys(count)


class TestShuffleKeys:
    def test_makes_the_mods_draws(self) -> None:
        card = mtg_cards(1)[0]
        mod = ShuffleKeysMod(rng_seed=0)

        for seed in range(10):
            step = ShuffleKeys().applied_to(card, random.Random(seed), None)
            from_mod = mod.modified_card(card, random.Random(seed))
            assert list(step.raw_content) == list(from_mod.raw_content)

    def test_makes_the_mods_old_draws(self) -> None:
        # ShuffleKeysMod before the move: one rng.sample over the keys
        card = mtg_cards(1)[0]
        keys = list(card.raw_content)

        for seed in range(10):
            want = random.Random(seed).sample(keys, len(keys))
            shuffled = shuffle_top_level_keys(card, random.Random(seed))
            assert list(shuffled.raw_content) == want
            assert shuffled.raw_content == card.raw_content
