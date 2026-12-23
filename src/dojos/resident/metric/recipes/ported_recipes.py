"""The object path's metric dojos ported as recipes (generated once from
the wrappers in src/dojos/<source>/, then kept by hand): every
masked-field, card average and deck metric whose wrapper only named its
metric class. A 17lands metric reads its all-data slice file, which the
17lands refinement builds (SeventeenLandsSliceFile.build).

The deck card mask metrics whose target is a role card (FaB hero, Gwent
leader masked from a deck) are picks among the file's role cards
(deck_card_pick_recipe), not classes over their names: a held-out
hero's name never occurs on TRAIN, while a pick drops off-tier
candidates.
"""

from src.data_refinement.metrics.cardvault_fabtcg import (
    card_mask_metrics as cardvault_card_mask,
)
from src.data_refinement.metrics.dominiontabs import (
    type_mask_metric as dominion_type_mask,
)
from src.data_refinement.metrics.fabtcg_decklists import (
    card_inclusion_metrics as fab_decks_card_inclusion,
)
from src.data_refinement.metrics.fabtcg_decklists import (
    hero_masked_from_deck_metric as fab_decks_hero_masked,
)
from src.data_refinement.metrics.final_decks import held_out_card_metrics as held_out
from src.data_refinement.metrics.gwent_one import (
    armor_mask_metric as gwent_one_armor_mask,
)
from src.data_refinement.metrics.gwent_one import (
    color_mask_metric as gwent_one_color_mask,
)
from src.data_refinement.metrics.gwent_one import (
    faction_mask_metric as gwent_one_faction_mask,
)
from src.data_refinement.metrics.gwent_one import (
    power_mask_metric as gwent_one_power_mask,
)
from src.data_refinement.metrics.gwent_one import (
    provision_mask_metric as gwent_one_provision_mask,
)
from src.data_refinement.metrics.gwent_one import (
    rarity_mask_metric as gwent_one_rarity_mask,
)
from src.data_refinement.metrics.gwent_one import set_mask_metric as gwent_one_set_mask
from src.data_refinement.metrics.gwent_one import (
    type_mask_metric as gwent_one_type_mask,
)
from src.data_refinement.metrics.hearthstonejson import (
    card_mask_metrics as hsjson_card_mask,
)
from src.data_refinement.metrics.play_gwent import (
    card_inclusion_metrics as play_gwent_card_inclusion,
)
from src.data_refinement.metrics.play_gwent import (
    guide_votes_metric as play_gwent_guide_votes,
)
from src.data_refinement.metrics.play_gwent import (
    leader_masked_from_deck_metric as play_gwent_leader_masked,
)
from src.data_refinement.metrics.pokemon_tcg import (
    card_mask_metrics as pokemon_tcg_card_mask,
)
from src.data_refinement.metrics.scryfall import card_mask_metrics as scryfall_card_mask
from src.data_refinement.metrics.seventeenlands.draft_data import (
    pack_card_tally_metrics as sl_draft_pack_card_tally,
)
from src.data_refinement.metrics.seventeenlands.game_data import (
    game_card_average_metrics as sl_game_game_card_average,
)
from src.data_refinement.metrics.seventeenlands.game_data import (
    game_deck_label_metrics as sl_game_game_deck_label,
)
from src.data_refinement.metrics.seventeenlands.game_data import (
    game_length_association_metric as sl_game_game_length_association,
)
from src.data_refinement.metrics.seventeenlands.game_data import (
    on_play_win_rate_delta_metric as sl_game_on_play_win_rate_delta,
)
from src.data_refinement.metrics.seventeenlands.game_data import (
    on_play_win_rate_sensitivity_by_deck_metric as sl_game_on_play_win_rate_sensitivity_by_deck,
)
from src.data_refinement.metrics.seventeenlands.game_data import (
    tutor_choice_rate_metric as sl_game_tutor_choice_rate,
)
from src.data_refinement.metrics.seventeenlands.game_data import (
    tutor_target_rate_metric as sl_game_tutor_target_rate,
)
from src.data_refinement.metrics.seventeenlands.replay_data import (
    average_turn_cast_metric as sl_replay_average_turn_cast,
)
from src.data_refinement.metrics.seventeenlands.replay_data import (
    cast_rate_metric as sl_replay_cast_rate,
)
from src.data_refinement.metrics.seventeenlands.replay_data import (
    combat_aggression_profile_metric as sl_replay_combat_aggression_profile,
)
from src.data_refinement.metrics.seventeenlands.replay_data import (
    discard_rate_metric as sl_replay_discard_rate,
)
from src.data_refinement.metrics.seventeenlands.replay_data import (
    replay_turn_event_rate_metrics as sl_replay_replay_turn_event_rate,
)
from src.data_refinement.metrics.seventeenlands.replay_data import (
    turns_to_game_end_after_cast_metric as sl_replay_turns_to_game_end_after_cast,
)
from src.data_refinement.metrics.seventeenlands.replay_data import (
    tutor_target_rate_metric as sl_replay_tutor_target_rate,
)
from src.data_refinement.metrics.spire_codex import (
    card_mask_metrics as spire_codex_card_mask,
)
from src.data_refinement.metrics.sts_gg import (
    ascension_prediction_metric as sts_gg_ascension_prediction,
)
from src.data_refinement.metrics.sts_gg import (
    card_average_metrics as sts_gg_card_average,
)
from src.data_refinement.metrics.sts_gg import (
    card_upgrade_rate_metric as sts_gg_card_upgrade_rate,
)
from src.data_refinement.metrics.sts_gg import (
    card_win_rate_at_act2_metric as sts_gg_card_win_rate_at_act2,
)
from src.data_refinement.metrics.sts_gg import deck_label_metrics as sts_gg_deck_label
from src.dojos.resident.metric.metric_recipes import MetricRecipe
from src.dojos.resident.metric.recipes.recipe_families import (
    DeckLabelKind,
    card_average_recipe,
    deck_class_recipe,
    deck_label_recipe,
    file_of,
    deck_card_pick_recipe,
    masked_class_recipe,
    masked_multi_label_recipe,
    masked_regression_recipe,
    seventeenlands_file_of,
)
from src.schema.game_id import GameId

# A card, its target field masked -> that field
MASKED_FIELD_RECIPES: tuple[MetricRecipe, ...] = (
    masked_class_recipe(cardvault_card_mask.CardTypeMaskMetric),
    masked_class_recipe(cardvault_card_mask.ClassMaskMetric),
    masked_class_recipe(cardvault_card_mask.PitchMaskMetric, (("color",),)),
    masked_class_recipe(dominion_type_mask.TypeMaskMetric),
    masked_class_recipe(gwent_one_armor_mask.ArmorMaskMetric),
    masked_class_recipe(gwent_one_color_mask.ColorMaskMetric),
    masked_class_recipe(gwent_one_faction_mask.FactionMaskMetric, (("faction-duo",),)),
    masked_class_recipe(gwent_one_power_mask.PowerMaskMetric),
    masked_class_recipe(gwent_one_provision_mask.ProvisionMaskMetric),
    masked_class_recipe(gwent_one_rarity_mask.RarityMaskMetric),
    masked_class_recipe(gwent_one_set_mask.SetMaskMetric),
    masked_class_recipe(gwent_one_type_mask.TypeMaskMetric),
    masked_class_recipe(
        hsjson_card_mask.CardTypeMaskMetric,
        (
            ("attack",),
            ("health",),
            ("durability",),
            ("armor",),
            ("races",),
            ("spellSchool",),
        ),
    ),
    masked_class_recipe(
        hsjson_card_mask.ClassMaskMetric, (("classes",), ("runeCost",))
    ),
    masked_class_recipe(hsjson_card_mask.RarityMaskMetric),
    masked_class_recipe(hsjson_card_mask.SpellSchoolMaskMetric),
    masked_class_recipe(
        pokemon_tcg_card_mask.StageMaskMetric, (("evolvesFrom",), ("evolvesTo",))
    ),
    masked_class_recipe(pokemon_tcg_card_mask.WeaknessMaskMetric),
    masked_class_recipe(
        scryfall_card_mask.CardTypeMaskMetric,
        (("power",), ("toughness",), ("loyalty",), ("defense",)),
    ),
    masked_class_recipe(scryfall_card_mask.RarityMaskMetric),
    masked_class_recipe(spire_codex_card_mask.CardTypeMaskMetric),
    masked_class_recipe(spire_codex_card_mask.ColorMaskMetric),
    # A nested path masks its own key in a tree run, the whole top-level
    # field (upgrade) in a field run
    masked_class_recipe(spire_codex_card_mask.CostMaskMetric, (("upgrade", "cost"),)),
    masked_class_recipe(spire_codex_card_mask.RarityMaskMetric),
    masked_multi_label_recipe(hsjson_card_mask.RacesMaskMetric),
    # A nested path masks its own key in a tree run, the whole top-level
    # field (attacks) in a field run
    masked_multi_label_recipe(
        pokemon_tcg_card_mask.TypesMaskMetric,
        (
            ("attacks", 0, "cost"),
            ("attacks", 1, "cost"),
            ("attacks", 2, "cost"),
            ("attacks", 3, "cost"),
        ),
    ),
    masked_multi_label_recipe(
        scryfall_card_mask.ColorsMaskMetric,
        (("color_identity",), ("mana_cost",), ("color_indicator",)),
    ),
    masked_regression_recipe(cardvault_card_mask.CostRegressionMetric),
    masked_regression_recipe(cardvault_card_mask.DefenseRegressionMetric),
    masked_regression_recipe(cardvault_card_mask.PowerRegressionMetric),
    masked_regression_recipe(hsjson_card_mask.AttackRegressionMetric),
    masked_regression_recipe(hsjson_card_mask.CostRegressionMetric),
    masked_regression_recipe(hsjson_card_mask.HealthRegressionMetric),
    masked_regression_recipe(pokemon_tcg_card_mask.HpRegressionMetric),
    masked_regression_recipe(pokemon_tcg_card_mask.RetreatCostRegressionMetric),
    masked_regression_recipe(scryfall_card_mask.CmcRegressionMetric, (("mana_cost",),)),
    masked_regression_recipe(scryfall_card_mask.PowerRegressionMetric),
    masked_regression_recipe(scryfall_card_mask.ToughnessRegressionMetric),
)

# A card -> a per-card number
CARD_RECIPES: tuple[MetricRecipe, ...] = (
    card_average_recipe(
        fab_decks_card_inclusion.CardInclusionRateMetric,
        GameId.FLESH_AND_BLOOD,
        file_of(fab_decks_card_inclusion.CardInclusionRateMetric),
    ),
    card_average_recipe(
        play_gwent_card_inclusion.CardInclusionRateMetric,
        GameId.GWENT,
        file_of(play_gwent_card_inclusion.CardInclusionRateMetric),
    ),
    card_average_recipe(
        sts_gg_card_average.CardDeckSizeMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_card_average.CardDeckSizeMetric),
    ),
    card_average_recipe(
        sts_gg_card_average.CardElitesKilledMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_card_average.CardElitesKilledMetric),
    ),
    card_average_recipe(
        sts_gg_card_average.CardFloorsClearedMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_card_average.CardFloorsClearedMetric),
    ),
    card_average_recipe(
        sts_gg_card_average.CardRelicCountMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_card_average.CardRelicCountMetric),
    ),
    card_average_recipe(
        sts_gg_card_average.CardTotalCardsPickedMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_card_average.CardTotalCardsPickedMetric),
    ),
    card_average_recipe(
        sts_gg_card_average.CardTotalCombatsMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_card_average.CardTotalCombatsMetric),
    ),
    card_average_recipe(
        sts_gg_card_average.CardTotalDamageTakenMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_card_average.CardTotalDamageTakenMetric),
    ),
    card_average_recipe(
        sts_gg_card_average.CardTotalTurnsMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_card_average.CardTotalTurnsMetric),
    ),
    card_average_recipe(
        sts_gg_card_upgrade_rate.CardUpgradeRateMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_card_upgrade_rate.CardUpgradeRateMetric),
    ),
    card_average_recipe(
        sts_gg_card_win_rate_at_act2.CardWinRateAtAct2Metric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_card_win_rate_at_act2.CardWinRateAtAct2Metric),
    ),
    card_average_recipe(
        sts_gg_card_average.CardWinRateMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_card_average.CardWinRateMetric),
    ),
    card_average_recipe(
        sl_replay_average_turn_cast.AverageTurnCastMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_replay_average_turn_cast.AverageTurnCastMetric),
    ),
    card_average_recipe(
        sl_draft_pack_card_tally.CardTakeRateMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_draft_pack_card_tally.CardTakeRateMetric),
    ),
    card_average_recipe(
        sl_replay_cast_rate.CastRateMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_replay_cast_rate.CastRateMetric),
    ),
    card_average_recipe(
        sl_replay_replay_turn_event_rate.CombatDamagePushThroughRateMetric,
        GameId.MTG,
        seventeenlands_file_of(
            sl_replay_replay_turn_event_rate.CombatDamagePushThroughRateMetric
        ),
    ),
    card_average_recipe(
        sl_replay_replay_turn_event_rate.CombatKillInvolvementRateMetric,
        GameId.MTG,
        seventeenlands_file_of(
            sl_replay_replay_turn_event_rate.CombatKillInvolvementRateMetric
        ),
    ),
    card_average_recipe(
        sl_replay_discard_rate.DiscardRateMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_replay_discard_rate.DiscardRateMetric),
    ),
    card_average_recipe(
        sl_game_game_card_average.DrawnWinRateMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_game_game_card_average.DrawnWinRateMetric),
    ),
    card_average_recipe(
        sl_draft_pack_card_tally.FirstPickRateMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_draft_pack_card_tally.FirstPickRateMetric),
    ),
    card_average_recipe(
        sl_game_game_length_association.GameLengthAssociationMetric,
        GameId.MTG,
        seventeenlands_file_of(
            sl_game_game_length_association.GameLengthAssociationMetric
        ),
    ),
    card_average_recipe(
        sl_game_on_play_win_rate_delta.OnPlayWinRateDeltaMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_game_on_play_win_rate_delta.OnPlayWinRateDeltaMetric),
    ),
    card_average_recipe(
        sl_game_game_card_average.OpeningHandWinRateMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_game_game_card_average.OpeningHandWinRateMetric),
    ),
    card_average_recipe(
        sl_draft_pack_card_tally.RankStratifiedTakeRateMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_draft_pack_card_tally.RankStratifiedTakeRateMetric),
    ),
    card_average_recipe(
        sl_replay_turns_to_game_end_after_cast.TurnsToGameEndAfterCastMetric,
        GameId.MTG,
        seventeenlands_file_of(
            sl_replay_turns_to_game_end_after_cast.TurnsToGameEndAfterCastMetric
        ),
    ),
    card_average_recipe(
        sl_game_tutor_choice_rate.TutorChoiceRateMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_game_tutor_choice_rate.TutorChoiceRateMetric),
    ),
    card_average_recipe(
        sl_game_tutor_target_rate.TutorTargetRateMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_game_tutor_target_rate.TutorTargetRateMetric),
    ),
    card_average_recipe(
        sl_replay_tutor_target_rate.TutorTargetRateMetric,
        GameId.MTG,
        # Its game-data twin has the same OUTPUT_STEM
        seventeenlands_file_of(
            sl_replay_tutor_target_rate.TutorTargetRateMetric
        )._replace(name="replay_tutor_target_rate"),
    ),
    card_average_recipe(
        sl_game_game_card_average.WinRateWhenInDeckMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_game_game_card_average.WinRateWhenInDeckMetric),
    ),
)

# A deck (or a deck less one card) -> a per-deck label (or the lost card)
DECK_RECIPES: tuple[MetricRecipe, ...] = (
    deck_label_recipe(
        sts_gg_deck_label.WinMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_deck_label.WinMetric),
        DeckLabelKind.BINARY,
    ),
    deck_class_recipe(
        sts_gg_deck_label.CharacterPredictionMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_deck_label.CharacterPredictionMetric),
    ),
    deck_class_recipe(
        sts_gg_deck_label.KilledByMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_deck_label.KilledByMetric),
    ),
    deck_label_recipe(
        play_gwent_guide_votes.GuideVotesMetric,
        GameId.GWENT,
        file_of(play_gwent_guide_votes.GuideVotesMetric),
        DeckLabelKind.NUMBER,
    ),
    deck_label_recipe(
        sts_gg_ascension_prediction.AscensionPredictionMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_ascension_prediction.AscensionPredictionMetric),
        DeckLabelKind.NUMBER,
    ),
    deck_label_recipe(
        sts_gg_deck_label.ElitesKilledMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_deck_label.ElitesKilledMetric),
        DeckLabelKind.NUMBER,
    ),
    deck_label_recipe(
        sts_gg_deck_label.FloorsClearedMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_deck_label.FloorsClearedMetric),
        DeckLabelKind.NUMBER,
    ),
    deck_label_recipe(
        sts_gg_deck_label.RelicCountMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_deck_label.RelicCountMetric),
        DeckLabelKind.NUMBER,
    ),
    deck_label_recipe(
        sts_gg_deck_label.TotalCardsPickedMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_deck_label.TotalCardsPickedMetric),
        DeckLabelKind.NUMBER,
    ),
    deck_label_recipe(
        sts_gg_deck_label.TotalCardsSkippedMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_deck_label.TotalCardsSkippedMetric),
        DeckLabelKind.NUMBER,
    ),
    deck_label_recipe(
        sts_gg_deck_label.TotalCombatsMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_deck_label.TotalCombatsMetric),
        DeckLabelKind.NUMBER,
    ),
    deck_label_recipe(
        sts_gg_deck_label.TotalDamageTakenMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_deck_label.TotalDamageTakenMetric),
        DeckLabelKind.NUMBER,
    ),
    deck_label_recipe(
        sts_gg_deck_label.TotalTurnsMetric,
        GameId.SLAY_THE_SPIRE_2,
        file_of(sts_gg_deck_label.TotalTurnsMetric),
        DeckLabelKind.NUMBER,
    ),
    deck_card_pick_recipe(held_out.DominionHeldOutCardMetric),
    deck_card_pick_recipe(held_out.FleshAndBloodHeldOutCardMetric),
    deck_card_pick_recipe(held_out.GwentHeldOutCardMetric),
    deck_card_pick_recipe(held_out.MtgHeldOutCardMetric),
    deck_card_pick_recipe(held_out.PokemonHeldOutCardMetric),
    deck_card_pick_recipe(held_out.SlayTheSpire2HeldOutCardMetric),
    deck_card_pick_recipe(fab_decks_hero_masked.HeroMaskedFromDeckMetric),
    deck_card_pick_recipe(play_gwent_leader_masked.LeaderMaskedFromDeckMetric),
    deck_label_recipe(
        sl_game_game_deck_label.DeckWinPredictionMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_game_game_deck_label.DeckWinPredictionMetric),
        DeckLabelKind.BINARY,
    ),
    deck_class_recipe(
        sl_game_game_deck_label.DeckRankTierPredictionMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_game_game_deck_label.DeckRankTierPredictionMetric),
    ),
    deck_label_recipe(
        sl_replay_combat_aggression_profile.CombatAggressionProfileMetric,
        GameId.MTG,
        seventeenlands_file_of(
            sl_replay_combat_aggression_profile.CombatAggressionProfileMetric
        ),
        DeckLabelKind.NUMBER,
    ),
    deck_label_recipe(
        sl_game_game_deck_label.DeckGameLengthPredictionMetric,
        GameId.MTG,
        seventeenlands_file_of(sl_game_game_deck_label.DeckGameLengthPredictionMetric),
        DeckLabelKind.NUMBER,
    ),
    deck_label_recipe(
        sl_game_on_play_win_rate_sensitivity_by_deck.OnPlayWinRateSensitivityByDeckMetric,
        GameId.MTG,
        seventeenlands_file_of(
            sl_game_on_play_win_rate_sensitivity_by_deck.OnPlayWinRateSensitivityByDeckMetric
        ),
        DeckLabelKind.NUMBER,
    ),
)
