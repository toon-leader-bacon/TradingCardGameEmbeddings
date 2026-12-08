"""The object path's hand-written metric wrappers ported as recipes: each
declaration spelled out, since no family covers its file.

- Cross-game rarity tiers: one multi-game file (source_game per
  row); each game's rarity path masked; OTHER rows dropped (ClassLabel
  keeps only the ladder and SPECIAL). TRAIN's game balance is the
  metric dojo's game_balanced knob.
- Dominion set (nothing to mask: the binder never held cardset_tags)
  and cost (its field masked).
- Dense per-bucket vectors (MaskedVectorLabel without a buckets column):
  inclusion rate by FaB hero and by Gwent faction, 17lands take rate by
  pick number.
- StS2 character distribution (DistributionLabel).
- 17lands draft picks (a pack's options; with the pool as context) and
  combat outcomes (attackers against blockers -> net kills), split by
  the picked card's tier and by draft.
- StS2 run picks (offered options, the run's deck as context), split by
  run as the object path did (the card reward may skip, which has no
  anchor card).
"""

from typing import NamedTuple

from src.data_refinement.metrics.cross_game.rarity.rarity_tier_metric import (
    RarityTierMetric,
)
from src.data_refinement.metrics.cross_game.rarity.translator_tables import (
    RARITY_TRANSLATORS,
)
from src.data_refinement.metrics.dominiontabs.cost_regression_metric import (
    CostRegressionMetric,
)
from src.data_refinement.metrics.dominiontabs.set_mask_metric import SetMaskMetric
from src.data_refinement.metrics.fabtcg_decklists.card_inclusion_metrics import (
    HeroConditionedInclusionMetric,
)
from src.data_refinement.metrics.fabtcg_decklists.hero_labels import MIN_DECKS_PER_HERO
from src.data_refinement.metrics.play_gwent.card_inclusion_metrics import (
    FactionConditionedInclusionMetric,
)
from src.data_refinement.metrics.seventeenlands.draft_data import (
    pack_to_pick_choice_set_metric as pack_picks,
)
from src.data_refinement.metrics.seventeenlands.draft_data.draft_choice_stream_metric import (
    PACK_OPTIONS_COLUMN,
    PICK_COLUMN,
    POOL_COLUMN,
)
from src.data_refinement.metrics.seventeenlands.draft_data import (
    pick_number_decay_curve_metric as decay_curve,
)
from src.data_refinement.metrics.seventeenlands.draft_data import (
    pool_conditioned_pick_metric as pool_picks,
)
from src.data_refinement.metrics.seventeenlands.replay_data import (
    attacker_blocker_combat_outcome_metric as combat_outcome,
)
from src.data_refinement.metrics.sts2_runs.card_removal_pick_metric import (
    CardRemovalPickMetric,
)
from src.data_refinement.metrics.sts2_runs.card_reward_pick_metric import (
    CardRewardPickMetric,
)
from src.data_refinement.metrics.sts2_runs.card_upgrade_pick_metric import (
    CardUpgradePickMetric,
)
from src.data_refinement.metrics.sts2_runs.pick_choice_metric import PickChoiceMetric
from src.data_refinement.metrics.sts2_runs.shop_purchase_pick_metric import (
    ShopPurchasePickMetric,
)
from src.data_refinement.metrics.sts_gg.card_character_prediction_metric import (
    CardCharacterPredictionMetric,
)
from src.data_refinement.metrics.sts_gg.deck_label_metrics import (
    CharacterPredictionMetric,
)
from src.dojos.resident.metric.example_shapes import (
    GroupPairShape,
    OptionsShape,
    SingleCardShape,
)
from src.dojos.resident.metric.masked_fields import MaskedFields
from src.dojos.resident.metric.metric_recipes import MetricRecipe
from src.dojos.resident.metric.recipes.recipe_families import (
    MetricFile,
    card_label_recipe,
    file_of,
    masked_regression_recipe,
    recipe_name,
    seventeenlands_file_of,
)
from src.dojos.tensor_tables.columns import (
    ByCardTier,
    ByGroupColumn,
    CardColumn,
    CardListColumn,
    ClassLabel,
    DistributionLabel,
    DropCard,
    DropExample,
    FloatLabel,
    InputColumn,
    MaskedVectorLabel,
    PickIndexLabel,
    Placeholder,
)
from src.dojos.tensor_tables.metric_declaration import (
    MetricDeclaration,
    MetricSourceSpec,
)
from src.schema.game_id import GameId
from src.schema.rarity_tier import LADDER, RarityTier

# Fewest Gwent decks of a faction for its inclusion rate to count (the
# object path's MIN_FACTION_DECKS)
MIN_FACTION_DECKS = 20

# Fewest 17lands picks at a pick number for its take rate to count
MIN_PICKS_PER_BUCKET = 10


class PickColumns(NamedTuple):
    """A pick file's columns: options (a card list), pick (a card),
    context (a card list, or None)."""

    options: str
    pick: str
    context: str | None = None


def rarity_tier_recipe() -> MetricRecipe:
    """Every game's card, its rarity masked -> its RarityTier.

    Inputs: none. Output: MetricRecipe "cross_game.rarity_tier".
    Side effects: none. Exceptions: none.

    Example:
        >>> rarity_tier_recipe().declaration.source.game_column
        'source_game'
    """
    path = RarityTierMetric.DEFAULT_OUTPUT_PATH
    declaration = MetricDeclaration(
        f"cross_game.{path.stem}",
        MetricSourceSpec(path, None, "source_game"),
        (InputColumn("card", CardColumn("nocab_uuid"), DropExample()),),
        # OTHER (curses, tokens, quests) is a shortcut to the card's game,
        # not a scarcity: not a listed value, so its rows are dropped
        ClassLabel(
            "label", tuple(tier.value for tier in (*LADDER, RarityTier.SPECIAL))
        ),
        ByCardTier(),
        "card",
    )
    masked = MaskedFields.of_paths(
        {
            game: translator.masked_paths()
            for game, translator in RARITY_TRANSLATORS.items()
        }
    )
    return MetricRecipe(declaration, SingleCardShape("card"), masked)


def pick_recipe(
    game: GameId,
    file: MetricFile,
    columns: PickColumns,
    split_rule: ByCardTier | ByGroupColumn,
    can_skip: bool = False,
) -> MetricRecipe:
    """options (a card list; unusable options left out) and an optional
    context list (unusable cards as the Unknown row; may be empty) ->
    which option the row picked.

    Inputs: game; file; columns (PickColumns); split_rule (ByCardTier:
        the picked card's tier; ByGroupColumn: the group's split);
        can_skip (a null pick is a skip).
    Output: MetricRecipe. Side effects: none.
    Exceptions: ValueError as MetricDeclaration (a skip split by tier).

    Example:
        >>> columns = PickColumns("pack_option_uuids", "pick_uuid")
        >>> pick_recipe(GameId.MTG, file_of(M), columns, ByCardTier()).shape
        OptionsShape(options='options', context=None)
    """
    inputs = [InputColumn("options", CardListColumn(columns.options), DropCard())]
    if columns.context is not None:
        context = InputColumn(
            "context", CardListColumn(columns.context), Placeholder(), min_cards=0
        )
        inputs.append(context)
    declaration = MetricDeclaration(
        recipe_name(game, file.name),
        MetricSourceSpec(file.path, game),
        tuple(inputs),
        PickIndexLabel(columns.pick, "options", can_skip=can_skip),
        split_rule,
        "options",
    )
    shape = OptionsShape("options", None if columns.context is None else "context")
    return MetricRecipe(declaration, shape)


def combat_outcome_recipe() -> MetricRecipe:
    """A combat's attackers, then its blockers -> net_kill_delta; split by
    draft (one player's games together). No flip: attacking and blocking
    are not mirror roles.

    Inputs: none. Output: MetricRecipe. Side effects: none.
    Exceptions: none.

    Example:
        >>> combat_outcome_recipe().shape
        GroupPairShape(first='attackers', second='blockers', flip=None)
    """
    file = seventeenlands_file_of(combat_outcome.AttackerBlockerCombatOutcomeMetric)
    declaration = MetricDeclaration(
        recipe_name(GameId.MTG, file.name),
        MetricSourceSpec(file.path, GameId.MTG),
        (
            InputColumn("attackers", CardListColumn("attacker_uuids"), Placeholder()),
            # No blockers: an unblocked attack, a real outcome
            InputColumn(
                "blockers", CardListColumn("blocker_uuids"), Placeholder(), min_cards=0
            ),
        ),
        FloatLabel("net_kill_delta"),
        ByGroupColumn("draft_id"),
        None,
    )
    return MetricRecipe(declaration, GroupPairShape("attackers", "blockers"))


def sts2_pick_recipe(
    metric: type[PickChoiceMetric], can_skip: bool = False
) -> MetricRecipe:
    """A StS2 run pick: offered_uuids, the run's deck_uuids as context ->
    picked_uuid; split by run_id.

    Inputs: metric (class); can_skip (the card reward: a null pick).
    Output: MetricRecipe. Side effects: none. Exceptions: none.

    Example:
        >>> sts2_pick_recipe(CardRewardPickMetric, can_skip=True).declaration.name
        'slay_the_spire_2.card_reward_pick'
    """
    return pick_recipe(
        GameId.SLAY_THE_SPIRE_2,
        file_of(metric),
        PickColumns("offered_uuids", "picked_uuid", "deck_uuids"),
        ByGroupColumn("run_id"),
        can_skip,
    )


HAND_WRITTEN_RECIPES: tuple[MetricRecipe, ...] = (
    rarity_tier_recipe(),
    # cardset_tags never reached the binder: nothing to mask
    card_label_recipe(
        GameId.DOMINION,
        file_of(SetMaskMetric),
        ClassLabel("label", SetMaskMetric.LABEL_VALUES),
    ),
    masked_regression_recipe(CostRegressionMetric),
    card_label_recipe(
        GameId.FLESH_AND_BLOOD,
        file_of(HeroConditionedInclusionMetric),
        MaskedVectorLabel(
            "inclusion_rate_by_hero",
            "legal_deck_count_by_hero",
            len(HeroConditionedInclusionMetric.LABEL_VALUES),
            MIN_DECKS_PER_HERO,
        ),
    ),
    card_label_recipe(
        GameId.GWENT,
        file_of(FactionConditionedInclusionMetric),
        MaskedVectorLabel(
            "inclusion_rate_by_faction",
            "legal_deck_count_by_faction",
            len(FactionConditionedInclusionMetric.LABEL_VALUES),
            MIN_FACTION_DECKS,
        ),
    ),
    card_label_recipe(
        GameId.MTG,
        seventeenlands_file_of(decay_curve.PickNumberDecayCurveMetric),
        MaskedVectorLabel(
            decay_curve.TAKE_RATE_COLUMN,
            decay_curve.SAMPLE_COUNT_COLUMN,
            decay_curve.PickNumberDecayCurveMetric.MAX_BUCKET_COUNT,
            MIN_PICKS_PER_BUCKET,
        ),
    ),
    card_label_recipe(
        GameId.SLAY_THE_SPIRE_2,
        file_of(CardCharacterPredictionMetric),
        DistributionLabel(
            "characters", "probabilities", CharacterPredictionMetric.LABEL_VALUES
        ),
    ),
    pick_recipe(
        GameId.MTG,
        seventeenlands_file_of(pack_picks.PackToPickChoiceSetMetric),
        PickColumns(PACK_OPTIONS_COLUMN, PICK_COLUMN),
        ByCardTier(),
    ),
    pick_recipe(
        GameId.MTG,
        seventeenlands_file_of(pool_picks.PoolConditionedPickMetric),
        PickColumns(PACK_OPTIONS_COLUMN, PICK_COLUMN, POOL_COLUMN),
        ByCardTier(),
    ),
    combat_outcome_recipe(),
    sts2_pick_recipe(CardRewardPickMetric, can_skip=True),
    sts2_pick_recipe(CardRemovalPickMetric),
    sts2_pick_recipe(CardUpgradePickMetric),
    sts2_pick_recipe(ShopPurchasePickMetric),
)
