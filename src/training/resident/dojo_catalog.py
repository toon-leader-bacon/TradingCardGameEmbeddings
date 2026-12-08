"""The resident dojo catalog: each dojo `kind` a resident run config may
name -> the parser of its spec (resident_dojo_parsing.DojoSpecParser).

Contrastive kinds are `<source>.<style>` (decks.single_card,
self_pairs.single_card, ...; the group styles take decks only:
decks.missing_card, decks.odd_one_out, decks.cross_slice,
decks.slice_match, decks.card_in_contexts); metric kinds are the
registered metric recipes' declaration names (METRIC_RECIPES, which may
not reuse a contrastive kind).
"""

from types import MappingProxyType
from typing import Mapping

from src.dojos.resident.contrastive.contrastive_specs import ContrastiveStyleKind
from src.dojos.resident.metric.recipes.registered_recipes import METRIC_RECIPES
from src.training.config_parsing.contrastive_dojo_parsing import (
    decks_parser,
    parse_misfits_single_card,
    parse_self_pairs_single_card,
    parse_teacher_neighbours_single_card,
)
from src.training.config_parsing.metric_dojo_parsing import metric_kinds
from src.training.config_parsing.resident_dojo_parsing import DojoSpecParser

_CONTRASTIVE_KINDS: dict[str, DojoSpecParser] = {
    **{f"decks.{style.value}": decks_parser(style) for style in ContrastiveStyleKind},
    "self_pairs.single_card": parse_self_pairs_single_card,
    "teacher_neighbours.single_card": parse_teacher_neighbours_single_card,
    "misfits.single_card": parse_misfits_single_card,
}


def resident_dojo_kinds(
    metric_parsers: Mapping[str, DojoSpecParser],
) -> Mapping[str, DojoSpecParser]:
    """The contrastive kinds plus the metric recipes' kinds.

    Inputs: metric_parsers (kind -> parser, metric_kinds' output).
    Output: read-only Mapping. Side effects: none.
    Exceptions: ValueError for a metric kind that is a contrastive one.

    Example:
        >>> "decks.single_card" in resident_dojo_kinds({})
        True
    """
    clashes = sorted(set(metric_parsers) & set(_CONTRASTIVE_KINDS))
    if clashes:
        raise ValueError(f"metric recipes reuse contrastive kinds {clashes}")
    return MappingProxyType({**_CONTRASTIVE_KINDS, **metric_parsers})


RESIDENT_DOJO_KINDS: Mapping[str, DojoSpecParser] = resident_dojo_kinds(
    metric_kinds(METRIC_RECIPES)
)
