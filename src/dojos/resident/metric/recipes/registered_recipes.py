"""METRIC_RECIPES: every registered recipe by name (the resident dojo
catalog offers each as a kind)."""

from typing import Mapping

from src.dojos.resident.metric.metric_recipes import MetricRecipe
from src.dojos.resident.metric.metric_specs import recipes_by_name
from src.dojos.resident.metric.recipes.hand_written_recipes import HAND_WRITTEN_RECIPES
from src.dojos.resident.metric.recipes.ported_recipes import (
    CARD_RECIPES,
    DECK_RECIPES,
    MASKED_FIELD_RECIPES,
)

METRIC_RECIPES: Mapping[str, MetricRecipe] = recipes_by_name(
    (*MASKED_FIELD_RECIPES, *CARD_RECIPES, *DECK_RECIPES, *HAND_WRITTEN_RECIPES)
)
