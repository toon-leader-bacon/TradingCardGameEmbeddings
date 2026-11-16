"""The resident config's `inputs:` block -> VariantSpec.

    inputs:
      recipes:
        - {name: canonical, weight: 1, steps: []}
        - {name: low,    weight: 1, steps: [{mask_random_keys: 1}]}
        - {name: medium, weight: 1, steps: [mask_deck_fields]}
        - {name: high,   weight: 1, steps: [mask_deck_fields, {mask_random_keys: 1}, shuffle_keys]}

A step is a bare name (a step with no argument) or a one-key mapping
{name: argument}. Step names map to parsers in one table, not an
if-chain. An absent `inputs:` block is V = 1, slot 0 canonical.
"""

from typing import Any, Callable, Mapping

from src.training.common.config_parsing.config_section import (
    ConfigSection,
    checked_scalar,
    construct_at,
)
from src.training.resident_training.variants.variant_factory import (
    VariantRecipe,
    VariantSpec,
)
from src.training.resident_training.variants.variant_steps import (
    MaskDeckFields,
    MaskRandomKeys,
    ShuffleKeys,
    VariantStep,
)

_RECIPES_KEY = "recipes"

# A step's argument (None for a bare name) and its location -> the step
_StepParser = Callable[[Any, str], VariantStep]


def parse_variant_spec(section: ConfigSection) -> VariantSpec:
    """The `inputs:` section as a VariantSpec; VariantSpec() (V = 1,
    canonical) when the section is empty (the block was absent).

    Inputs: section (ConfigSection.optional_section("inputs")).
    Output: VariantSpec.
    Side effects: none.
    Exceptions: ValueError, naming the location, for a missing or empty
        recipe list, a malformed recipe or step, an unknown step, a bad
        step argument (mask_random_keys below 1), an unknown key, or any
        VariantRecipe / VariantSpec refusal (duplicate name, two canonical
        recipes, negative or all-zero weights, more than MAX_VARIANTS).

    Example:
        >>> parse_variant_spec(document_section.optional_section("inputs")).count
        4
    """
    # An absent block: the default, V = 1
    if not section.keys():
        return VariantSpec()

    # Parse each recipe in slot order
    recipes = tuple(
        _parse_recipe(recipe_section)
        for recipe_section in section.required_section_list(_RECIPES_KEY)
    )
    section.reject_unread_keys()

    # The spec's own checks, at the block's location
    return construct_at(section.where, lambda: VariantSpec(recipes))


def _parse_recipe(section: ConfigSection) -> VariantRecipe:
    """Private helper - single consumer is parse_variant_spec.

    Inputs: section (one recipe: name, weight, steps).
    Output: VariantRecipe.
    Side effects: none.
    Exceptions: ValueError naming the location (see parse_variant_spec).
    """
    name = section.required("name", str)
    weight = section.required("weight", float)
    steps_where = section.location_of("steps")
    steps = tuple(
        _parse_step(raw, f"{steps_where}.{index}")
        for index, raw in enumerate(section.required_list("steps"))
    )
    section.reject_unread_keys()
    return construct_at(section.where, lambda: VariantRecipe(name, steps, weight))


def _parse_step(raw: Any, where: str) -> VariantStep:
    """Private helper - single consumer is _parse_recipe. A bare string
    is a step with no argument; a one-key mapping is {name: argument};
    the name picks the parser from _STEP_PARSERS.

    Inputs: raw (one item of a recipe's steps list), where (its location).
    Output: VariantStep.
    Side effects: none.
    Exceptions: ValueError for any other shape, an unknown name, or the
        parser's refusal.
    """
    # A bare name, or {name: argument}
    if isinstance(raw, str):
        name, argument = raw, None
    elif isinstance(raw, dict) and len(raw) == 1:
        ((name, argument),) = raw.items()
    else:
        raise ValueError(
            f"{where} must be a step name or a one-key mapping "
            f"{{name: argument}}, got {raw!r}"
        )
    parser = _STEP_PARSERS.get(name) if isinstance(name, str) else None
    if parser is None:
        raise ValueError(f"{where} is {name!r}, want one of {sorted(_STEP_PARSERS)}")
    return parser(argument, f"{where}.{name}")


def _no_argument_step(build: Callable[[], VariantStep]) -> _StepParser:
    """Private helper - consumer is _STEP_PARSERS. A parser for a step
    that takes no argument: refuses one ({shuffle_keys: 2}).

    Inputs: build (the step's constructor). Output: _StepParser.
    Side effects: none. Exceptions: none (the parser raises ValueError).
    """

    # Written out in the skeleton: _STEP_PARSERS calls this at import
    def parse(argument: Any, where: str) -> VariantStep:
        if argument is not None:
            raise ValueError(f"{where} takes no argument, got {argument!r}")
        return build()

    return parse


def _mask_random_keys_step(argument: Any, where: str) -> VariantStep:
    """Private helper - consumer is _STEP_PARSERS.

    Inputs: argument (the key count; an int, not a bool), where.
    Output: MaskRandomKeys. Side effects: none.
    Exceptions: ValueError for a missing or non-int count, or one below 1.
    """
    count = checked_scalar(argument, int, where)
    return construct_at(where, lambda: MaskRandomKeys(count))


_STEP_PARSERS: Mapping[str, _StepParser] = {
    "mask_deck_fields": _no_argument_step(MaskDeckFields),
    "mask_random_keys": _mask_random_keys_step,
    "shuffle_keys": _no_argument_step(ShuffleKeys),
}
