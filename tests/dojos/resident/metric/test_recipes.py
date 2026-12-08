"""Tests for the recipe families and the registered (ported) recipes."""

from pathlib import Path
from typing import ClassVar

import pyarrow as pa
import pytest

from src.data_refinement.metrics.cross_game.rarity.translator_tables import (
    RARITY_TRANSLATORS,
)
from src.dojos.resident.metric.example_shapes import (
    DeckShape,
    GroupPairShape,
    OptionsShape,
    SingleCardShape,
)
from src.dojos.resident.metric.recipes.hand_written_recipes import (
    PickColumns,
    pick_recipe,
)
from src.dojos.resident.metric.recipes.recipe_families import (
    BINARY_VALUES,
    DeckLabelKind,
    MetricFile,
    card_average_recipe,
    deck_card_mask_recipe,
    deck_class_recipe,
    deck_label_recipe,
    file_of,
    held_out_deck_card_recipe,
    masked_class_recipe,
    masked_multi_label_recipe,
    masked_regression_recipe,
    recipe_name,
)
from src.dojos.resident.metric.recipes.registered_recipes import METRIC_RECIPES
from src.dojos.tensor_tables.column_encoding import string_values_of
from src.dojos.tensor_tables.columns import (
    ByCardTier,
    ByDeck,
    ByGroupColumn,
    ClassLabel,
    DeckColumn,
    FloatLabel,
    MaskedVectorLabel,
    MultiHotLabel,
    PickIndexLabel,
)
from src.schema.game_id import GameId


class _Rarity:
    """A fake masked-field metric class with a vocabulary."""

    SOURCE_GAME: ClassVar[GameId] = GameId.MTG
    MASKED_FIELD: ClassVar[list[str]] = ["rarity"]
    DEFAULT_OUTPUT_PATH: ClassVar[Path] = Path(
        "data/metrics/scryfall/rarity_mask.parquet"
    )
    LABEL_VALUES: ClassVar[tuple[str, ...]] = ("common", "rare")


class _WinRate:
    """A fake label-column metric class."""

    LABEL_COLUMN: ClassVar[str] = "win_rate"
    LABEL_VALUES: ClassVar[tuple[str, ...]] = ("a", "b")
    DEFAULT_OUTPUT_PATH: ClassVar[Path] = Path(
        "data/metrics/sts_gg/card_win_rate.parquet"
    )


class _Leader:
    """A fake deck metric class of one game."""

    SOURCE_GAME: ClassVar[GameId] = GameId.GWENT
    DEFAULT_OUTPUT_PATH: ClassVar[Path] = Path("data/metrics/play_gwent/leader.parquet")
    LABEL_VALUES: ClassVar[tuple[str, ...]] = ("monsters",)


class TestFamilies:
    def test_a_masked_class_masks_its_field_and_extras(self) -> None:
        recipe = masked_class_recipe(_Rarity, [("set",), ("faces", 0, "rarity")])

        assert recipe.declaration.name == "mtg.rarity_mask"
        assert recipe.declaration.label == ClassLabel("label", ("common", "rare"))
        assert isinstance(recipe.declaration.split_rule, ByCardTier)
        assert isinstance(recipe.shape, SingleCardShape)
        assert recipe.masked is not None
        assert recipe.masked.keys.keys_of(GameId.MTG) == {"rarity", "set", "faces"}
        assert len(recipe.task_specs()) == 2

    def test_masked_numbers_and_subsets(self) -> None:
        assert masked_regression_recipe(_Rarity).declaration.label == FloatLabel(
            "label"
        )
        assert masked_multi_label_recipe(_Rarity).declaration.label == MultiHotLabel(
            "label", ("common", "rare")
        )

    def test_a_card_average_is_a_float_per_card(self) -> None:
        recipe = card_average_recipe(
            _WinRate, GameId.SLAY_THE_SPIRE_2, file_of(_WinRate)
        )

        assert recipe.declaration.name == "slay_the_spire_2.card_win_rate"
        assert recipe.declaration.label == FloatLabel("win_rate")
        assert recipe.masked is None and recipe.task_specs() == ()

    def test_a_card_average_may_read_another_file(self) -> None:
        file = MetricFile(Path("x/rate.all.parquet"), "rate")
        recipe = card_average_recipe(_WinRate, GameId.MTG, file)
        assert recipe.declaration.name == "mtg.rate"
        assert recipe.declaration.source.path == file.path

    @pytest.mark.parametrize(
        ("kind", "label"),
        [
            (DeckLabelKind.NUMBER, FloatLabel("win_rate")),
            (DeckLabelKind.BINARY, ClassLabel("win_rate", BINARY_VALUES)),
        ],
    )
    def test_deck_labels(self, kind: DeckLabelKind, label: object) -> None:
        recipe = deck_label_recipe(_WinRate, GameId.GWENT, file_of(_WinRate), kind)

        assert recipe.declaration.label == label
        assert recipe.declaration.split_rule == ByDeck("deck")
        assert isinstance(recipe.shape, DeckShape)

    def test_a_deck_class_reads_its_vocabulary(self) -> None:
        recipe = deck_class_recipe(_WinRate, GameId.GWENT, file_of(_WinRate))
        assert recipe.declaration.label == ClassLabel("win_rate", ("a", "b"))

    def test_a_deck_card_mask_excludes_its_target(self) -> None:
        recipe = deck_card_mask_recipe(_Leader)

        deck = recipe.declaration.inputs[0].encoder
        assert isinstance(deck, DeckColumn) and deck.excluding == "target"
        assert recipe.declaration.anchor == "target"

    def test_a_held_out_card_is_picked_among_candidates_against_the_deck(self) -> None:
        recipe = held_out_deck_card_recipe(_Leader)

        assert recipe.declaration.label == PickIndexLabel(
            "target_card_uuid", "candidates"
        )
        assert recipe.shape == OptionsShape("candidates", "deck")
        assert recipe.declaration.name == recipe_name(GameId.GWENT, "leader")

    def test_binary_values_are_arrow_bool_text(self) -> None:
        assert tuple(string_values_of(pa.array([False, True]))) == BINARY_VALUES


class TestRegistered:
    def test_every_port_is_registered_under_its_game(self) -> None:
        assert len(METRIC_RECIPES) == 92 + 14
        for name, recipe in METRIC_RECIPES.items():
            assert name == recipe.declaration.name
            game = recipe.declaration.source.game
            prefix = "cross_game" if game is None else game.value
            assert name.startswith(f"{prefix}.")

    def test_masked_recipes_cover_their_game(self) -> None:
        masked = [r for r in METRIC_RECIPES.values() if r.masked is not None]

        assert len(masked) == 38 + 2
        for recipe in masked:
            game = recipe.declaration.source.game
            if game is not None:
                assert recipe.masked is not None
                assert recipe.masked.keys.games == {game}

    def test_deck_card_masks_are_not_registered(self) -> None:
        assert "gwent.leader_masked_from_deck" not in METRIC_RECIPES
        assert "flesh_and_blood.hero_masked_from_deck" not in METRIC_RECIPES

    def test_the_replay_tutor_twin_has_its_own_name(self) -> None:
        assert {"mtg.tutor_target_rate", "mtg.replay_tutor_target_rate"} <= set(
            METRIC_RECIPES
        )


class TestHandWritten:
    def test_rarity_tiers_span_games_and_mask_each(self) -> None:
        recipe = METRIC_RECIPES["cross_game.rarity_tier"]

        assert recipe.declaration.source.game_column == "source_game"
        assert recipe.masked is not None
        assert recipe.masked.keys.games == set(RARITY_TRANSLATORS)
        label = recipe.declaration.label
        assert isinstance(label, ClassLabel) and "other" not in label.values

    def test_dense_vectors_have_no_bucket_column(self) -> None:
        for name in (
            "flesh_and_blood.hero_conditioned_inclusion",
            "gwent.faction_conditioned_inclusion",
            "mtg.pick_number_decay_curve",
        ):
            label = METRIC_RECIPES[name].declaration.label
            assert isinstance(label, MaskedVectorLabel) and label.buckets_column is None

    def test_the_card_reward_skips_and_splits_by_run(self) -> None:
        recipe = METRIC_RECIPES["slay_the_spire_2.card_reward_pick"]

        label = recipe.declaration.label
        assert isinstance(label, PickIndexLabel) and label.can_skip
        assert recipe.declaration.split_rule == ByGroupColumn("run_id")
        assert recipe.shape == OptionsShape("options", "context")

    def test_a_pool_may_be_empty(self) -> None:
        recipe = METRIC_RECIPES["mtg.pool_conditioned_pick"]

        context = recipe.declaration.inputs[1]
        assert context.name == "context" and context.min_cards == 0
        assert isinstance(recipe.declaration.split_rule, ByCardTier)

    def test_combat_pairs_attackers_with_blockers(self) -> None:
        recipe = METRIC_RECIPES["mtg.attacker_blocker_combat_outcome"]

        assert recipe.shape == GroupPairShape("attackers", "blockers")
        attackers, blockers = recipe.declaration.inputs
        assert attackers.min_cards == 1 and blockers.min_cards == 0
        assert recipe.declaration.split_rule == ByGroupColumn("draft_id")

    def test_the_dominion_set_masks_nothing(self) -> None:
        assert METRIC_RECIPES["dominion.set_mask"].masked is None
        assert METRIC_RECIPES["dominion.cost_regression"].masked is not None

    def test_a_pick_recipe_reads_its_columns(self) -> None:
        recipe = pick_recipe(
            GameId.MTG,
            MetricFile(Path("p.parquet"), "p"),
            PickColumns("o", "k"),
            ByCardTier(),
        )

        assert recipe.declaration.label == PickIndexLabel("k", "options")
        assert recipe.shape == OptionsShape("options", None)
