"""The resident dojo catalog: each dojo `kind` a resident run config may
name -> the parser of its spec (resident_dojo_parsing.DojoSpecParser).

Contrastive kinds are `<source>.<style>` (decks.single_card,
self_pairs.single_card, ...; the group styles take decks only:
decks.missing_card, decks.odd_one_out, decks.cross_slice,
decks.slice_match, decks.card_in_contexts); metric kinds are metric
declaration names (with the metric dojos).
"""

from types import MappingProxyType
from typing import Mapping

from src.dojos.resident.contrastive.contrastive_specs import ContrastiveStyleKind
from src.training.config_parsing.contrastive_dojo_parsing import (
    decks_parser,
    parse_misfits_single_card,
    parse_self_pairs_single_card,
    parse_teacher_neighbours_single_card,
)
from src.training.config_parsing.resident_dojo_parsing import DojoSpecParser

RESIDENT_DOJO_KINDS: Mapping[str, DojoSpecParser] = MappingProxyType(
    {
        **{
            f"decks.{style.value}": decks_parser(style)
            for style in ContrastiveStyleKind
        },
        "self_pairs.single_card": parse_self_pairs_single_card,
        "teacher_neighbours.single_card": parse_teacher_neighbours_single_card,
        "misfits.single_card": parse_misfits_single_card,
    }
)
