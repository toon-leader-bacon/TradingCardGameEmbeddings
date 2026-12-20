"""A metric dojo's config entry -> MetricDojoSpec. The kind is a
registered recipe's declaration name (METRIC_RECIPES):

    dojos:
      - name: card_win_rate
        kind: slay_the_spire_2.card_win_rate   # a recipe
        games: [slay_the_spire_2]     # required for a multi-game source
        hidden: 256                   # optional
        pooling: mean                 # optional: mean | attention
        game_balanced: true           # optional
"""

from typing import Mapping

from src.dojos.resident.dojo_building import ResidentDojoSpec
from src.dojos.resident.metric.metric_recipes import (
    DEFAULT_HIDDEN,
    MetricKnobs,
    MetricRecipe,
)
from src.dojos.resident.metric.metric_reductions import PoolingKind
from src.dojos.resident.metric.metric_specs import MetricDojoSpec
from src.schema.game_id import GameId
from src.training.config_parsing.config_section import ConfigSection, construct_at
from src.training.config_parsing.resident_dojo_parsing import DojoEntry, DojoSpecParser


def metric_parser(recipe: MetricRecipe) -> DojoSpecParser:
    """The parser of recipe's kind.

    Inputs: recipe. Output: DojoSpecParser. Side effects: none.
    Exceptions: none.

    Example:
        >>> metric_parser(recipe)(section, entry).recipe is recipe
        True
    """

    def parse(section: ConfigSection, entry: DojoEntry) -> ResidentDojoSpec:
        """recipe's entry (parse_metric_dojo)."""
        return parse_metric_dojo(section, entry, recipe)

    return parse


def parse_metric_dojo(
    section: ConfigSection, entry: DojoEntry, recipe: MetricRecipe
) -> MetricDojoSpec:
    """A metric entry's keys (module docstring) -> MetricDojoSpec, errors
    prefixed by the entry's location.

    Inputs: section, entry, recipe. Output: MetricDojoSpec.
    Side effects: marks keys read.
    Exceptions: ValueError naming the location: an unknown game or
        pooling, no games for a multi-game source, a bad knob.

    Example:
        >>> parse_metric_dojo(section, entry, recipe).games
        frozenset({<GameId.MTG: 'mtg'>})
    """
    source_game = recipe.declaration.source.game
    if section.has("games") or source_game is None:
        games = frozenset(section.required_choice_list("games", GameId))
    else:
        games = frozenset({source_game})
    hidden = section.optional("hidden", int, DEFAULT_HIDDEN)
    pooling = section.optional_choice("pooling", PoolingKind, PoolingKind.MEAN)
    game_balanced = section.optional("game_balanced", bool, True)
    return construct_at(
        section.where,
        lambda: MetricDojoSpec(
            entry.name,
            recipe,
            games,
            entry.augmentation,
            entry.head_reset,
            MetricKnobs(hidden, pooling, game_balanced),
            entry.takes_shared_augmentations,
            entry.base_depth,
        ),
    )


def metric_kinds(recipes: Mapping[str, MetricRecipe]) -> dict[str, DojoSpecParser]:
    """Every recipe's kind -> its parser.

    Inputs: recipes (by declaration name). Output: dict.
    Side effects: none. Exceptions: none.

    Example:
        >>> sorted(metric_kinds(METRIC_RECIPES))[0]
        'dominion.held_out_card_dominion'
    """
    return {name: metric_parser(recipe) for name, recipe in recipes.items()}
