import dataclasses
import logging
import random
from uuid import UUID

import pytest

from src.dojos.augmentation_defaults import deck_defining_fields
from src.dojos.mods.card_field_mods import FieldMask
from src.dojos.mods.variant_seeds import MAX_VARIANTS
from src.encoder_model.card_serialization import serialize_card_to_json
from src.schema.card import GenericCard
from src.schema.game_id import GameId
from src.training.resident_training.variants.variant_factory import (
    VariantFactory,
    VariantRecipe,
    VariantSpec,
    VariantTally,
)
from src.training.resident_training.variants.variant_steps import (
    MaskDeckFields,
    MaskRandomKeys,
    ShuffleKeys,
)
from tests.training.resident_fixtures import card_of, mtg_cards

_CANONICAL = VariantRecipe("canonical", (), 1.0)
_LOW = VariantRecipe("low", (MaskRandomKeys(1),), 1.0)
_MEDIUM = VariantRecipe("medium", (MaskDeckFields(),), 1.0)
_HIGH = VariantRecipe("high", (MaskDeckFields(), MaskRandomKeys(1), ShuffleKeys()), 1.0)
_LADDER = VariantSpec((_CANONICAL, _LOW, _MEDIUM, _HIGH))
_MTG_FIELDS = deck_defining_fields(GameId.MTG)


class _ExplodingStep:
    def applied_to(
        self, card: GenericCard, rng: random.Random, deck_fields: FieldMask | None
    ) -> GenericCard:
        raise RuntimeError("boom")


class TestVariantSpec:
    def test_the_default_is_one_canonical_slot(self) -> None:
        spec = VariantSpec()
        assert spec.count == 1
        assert spec.canonical_slot == 0
        assert spec.weights() == (1.0,)

    def test_the_ladder_has_uniform_weights_and_slot_zero_canonical(self) -> None:
        assert _LADDER.count == 4
        assert _LADDER.canonical_slot == 0
        assert _LADDER.weights() == (0.25, 0.25, 0.25, 0.25)

    def test_weights_are_normalized(self) -> None:
        spec = VariantSpec((_CANONICAL, VariantRecipe("low", _LOW.steps, 3.0)))
        assert spec.weights() == (0.25, 0.75)

    def test_no_canonical_recipe_is_allowed(self) -> None:
        assert VariantSpec((_LOW, _MEDIUM)).canonical_slot is None

    def test_a_zero_weight_slot_is_allowed(self) -> None:
        spec = VariantSpec((VariantRecipe("canonical", (), 0.0), _LOW))
        assert spec.weights() == (0.0, 1.0)

    @pytest.mark.parametrize(
        "recipes, message",
        [
            ((), "1 to"),
            ((_CANONICAL, VariantRecipe("other", (), 1.0)), "at most one"),
            ((_CANONICAL, VariantRecipe("canonical", _LOW.steps, 1.0)), "repeat"),
            (
                (VariantRecipe("a", (), 0.0), VariantRecipe("b", _LOW.steps, 0.0)),
                "positive",
            ),
            (
                tuple(
                    VariantRecipe(f"r{i}", _LOW.steps, 1.0)
                    for i in range(MAX_VARIANTS + 1)
                ),
                "1 to",
            ),
        ],
    )
    def test_bad_recipe_sets_are_refused(
        self, recipes: tuple[VariantRecipe, ...], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            VariantSpec(recipes)

    def test_a_list_is_refused(self) -> None:
        with pytest.raises(TypeError):
            VariantSpec([_CANONICAL])  # type: ignore[arg-type]

    @pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf")])
    def test_a_bad_weight_is_refused(self, weight: float) -> None:
        with pytest.raises(ValueError, match="weight"):
            VariantRecipe("w", (), weight)


class TestVariantFactoryTexts:
    @pytest.mark.parametrize("slot", [0, 2])
    def test_a_recipe_with_no_steps_is_the_canonical_text(self, slot: int) -> None:
        recipes = [_LOW, _MEDIUM, _HIGH]
        recipes.insert(slot, _CANONICAL)
        card = mtg_cards(1)[0]

        texts = VariantFactory(VariantSpec(tuple(recipes)), _MTG_FIELDS).texts_of(card)

        assert texts[slot] == serialize_card_to_json(card)
        assert len(texts) == 4

    def test_two_factories_give_the_same_texts(self) -> None:
        cards = mtg_cards(5)
        first = VariantFactory(_LADDER, _MTG_FIELDS)
        second = VariantFactory(_LADDER, _MTG_FIELDS)

        assert [first.texts_of(c) for c in cards] == [second.texts_of(c) for c in cards]

    def test_two_slots_with_one_recipe_give_different_texts(self) -> None:
        spec = VariantSpec((_LOW, VariantRecipe("low_again", _LOW.steps, 1.0)))
        factory = VariantFactory(spec, None)

        differing = [len(set(factory.texts_of(card))) == 2 for card in mtg_cards(10)]

        # Six keys each: a slot pair picks the same key about 1 time in 6
        assert sum(differing) >= 6

    def test_every_slot_of_the_ladder_differs_from_canonical(self) -> None:
        card = mtg_cards(1)[0]

        texts = VariantFactory(_LADDER, _MTG_FIELDS).texts_of(card)

        assert len(set(texts)) == 4


class TestVariantTally:
    def test_counts_a_slot_whose_step_is_a_no_op(self) -> None:
        # A one-key card already masked: MaskRandomKeys has nothing to mask
        no_op_card = card_of({"name": "[MASK]"})
        factory = VariantFactory(VariantSpec((_CANONICAL, _LOW)), None)

        factory.texts_of(no_op_card)
        factory.texts_of(mtg_cards(1)[0])
        tally = factory.tally()

        assert tally.cards == 2
        assert tally.canonical_slot == 0
        assert tally.equal_to_canonical == (2, 1)
        assert tally.step_failures == (0, 0)

    def test_flags_a_slot_more_than_half_canonical(self) -> None:
        tally = VariantTally(
            cards=10,
            canonical_slot=0,
            equal_to_canonical=(10, 6, 5, 0),
            step_failures=(0, 0, 0, 0),
        )
        assert tally.slots_mostly_canonical() == (1,)

    def test_no_cards_flags_nothing(self) -> None:
        assert VariantTally(0, None, (0,), (0,)).slots_mostly_canonical() == ()

    def test_mismatched_lengths_are_refused(self) -> None:
        with pytest.raises(ValueError, match="slots"):
            VariantTally(1, 0, (1, 0), (0,))
        with pytest.raises(ValueError, match="canonical_slot"):
            VariantTally(1, 2, (1, 0), (0, 0))


class TestStepFailures:
    def test_a_failing_step_keeps_the_card_and_is_counted(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        exploding = VariantRecipe("boom", (_ExplodingStep(), ShuffleKeys()), 1.0)
        factory = VariantFactory(VariantSpec((_CANONICAL, exploding)), None)
        card = mtg_cards(1)[0]

        with caplog.at_level(logging.DEBUG):
            texts = factory.texts_of(card)
            factory.texts_of(card)

        # The shuffle after the failed step still ran
        assert texts[1] != texts[0]
        assert factory.tally().step_failures == (0, 2)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1


class TestGoldenTexts:
    """Pins VARIANT_FACTORY_SALT and every step's draws: a change here
    changes every cached variant text, so it must be deliberate."""

    def test_the_ladder_texts_of_a_fixed_card(self) -> None:
        card = dataclasses.replace(
            mtg_cards(1)[0], nocab_uuid=UUID("f31d20d2-c391-589e-bbb8-726a0dee56ba")
        )

        texts = VariantFactory(_LADDER, _MTG_FIELDS).texts_of(card)

        assert texts == (
            '{"name":"Card 0","set":"abc","legalities":{"standard":"legal"},'
            '"mana_cost":"{0}","type_line":"Creature","oracle_text":"Does thing 0."}',
            '{"name":"Card 0","set":"[MASK]","legalities":{"standard":"legal"},'
            '"mana_cost":"{0}","type_line":"Creature","oracle_text":"Does thing 0."}',
            '{"name":"Card 0","set":"[MASK]","legalities":"[MASK]",'
            '"mana_cost":"{0}","type_line":"Creature","oracle_text":"Does thing 0."}',
            '{"set":"[MASK]","oracle_text":"Does thing 0.","mana_cost":"{0}",'
            '"name":"[MASK]","type_line":"Creature","legalities":"[MASK]"}',
        )


def test_a_list_of_steps_is_refused() -> None:
    with pytest.raises(TypeError):
        VariantRecipe("low", [MaskRandomKeys(1)], 1.0)  # type: ignore[arg-type]
