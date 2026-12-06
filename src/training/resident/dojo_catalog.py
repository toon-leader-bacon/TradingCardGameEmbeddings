"""The resident dojo catalog: each dojo `kind` a resident run config may
name -> the parser of its spec (resident_dojo_parsing.DojoSpecParser).

Contrastive kinds are `<source>.<style>` (decks.single_card,
self_pairs.single_card, ...); metric kinds are metric declaration names (with the metric dojos).
"""

from types import MappingProxyType
from typing import Mapping

from src.training.config_parsing.contrastive_dojo_parsing import (
    parse_decks_single_card,
    parse_misfits_single_card,
    parse_self_pairs_single_card,
    parse_teacher_neighbours_single_card,
)
from src.training.config_parsing.resident_dojo_parsing import DojoSpecParser

RESIDENT_DOJO_KINDS: Mapping[str, DojoSpecParser] = MappingProxyType(
    {
        "decks.single_card": parse_decks_single_card,
        "self_pairs.single_card": parse_self_pairs_single_card,
        "teacher_neighbours.single_card": parse_teacher_neighbours_single_card,
        "misfits.single_card": parse_misfits_single_card,
    }
)
