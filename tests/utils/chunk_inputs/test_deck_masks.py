"""Tests for deck_key_groups_for: the deck mask tables as top-level key
groups; and the object path's default augmentations built from them."""

import pytest

from src.dojos.augmentation_defaults import DEFAULT_AUGMENTATIONS
from src.dojos.mods.card_field_mods import FieldMask
from src.dojos.mods.mod_specs import WeightedFieldMaskSpec
from src.schema.game_id import GameId
from src.utils.chunk_inputs.deck_masks import DECK_MASKS, deck_key_groups_for


@pytest.mark.parametrize("game", list(DECK_MASKS))
def test_every_tabled_games_chances_sum_to_1(game: GameId) -> None:
    groups = deck_key_groups_for(game)

    assert groups
    assert sum(groups.values()) == pytest.approx(1.0)


def test_groups_and_chances_follow_the_table() -> None:
    assert deck_key_groups_for(GameId.GUNDAM) == pytest.approx(
        {
            frozenset(): 0.30,
            frozenset({"color"}): 0.45,
            frozenset({"traits", "link_condition"}): 0.15,
            frozenset({"name"}): 0.10,
        }
    )


def test_nested_paths_collapse_to_their_top_level_key() -> None:
    # FaB rolls back_face.name or all of back_face, half the time each
    groups = deck_key_groups_for(GameId.FLESH_AND_BLOOD)

    assert groups[frozenset({"back_face"})] == pytest.approx(0.10)


def test_a_sub_tables_chances_are_split() -> None:
    groups = deck_key_groups_for(GameId.MTG)

    assert groups[frozenset({"colors", "color_identity"})] == pytest.approx(0.075)
    assert groups[
        frozenset({"colors", "color_identity", "mana_cost"})
    ] == pytest.approx(0.075)


def test_a_game_without_a_table_has_no_groups() -> None:
    assert deck_key_groups_for(GameId.RIFTBOUND) == {}


@pytest.mark.parametrize("game", list(DECK_MASKS))
def test_default_augmentations_wrap_each_tabled_outcome_in_a_field_mask(
    game: GameId,
) -> None:
    spec = DEFAULT_AUGMENTATIONS[game][0]

    assert isinstance(spec, WeightedFieldMaskSpec)
    wrapped = spec.table.outcome_probabilities()
    expected = {
        FieldMask(paths): chance
        for paths, chance in DECK_MASKS[game].outcome_probabilities().items()
    }
    assert wrapped == pytest.approx(expected)
