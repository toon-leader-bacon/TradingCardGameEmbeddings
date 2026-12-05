"""The resident dojo catalog: each dojo `kind` a resident run config may
name -> the parser of its spec (resident_dojo_parsing.DojoSpecParser).

Contrastive kinds are `<source>.<style>` (decks.single_card,
self_pairs.single_card, ...); metric kinds are metric declaration names.
No kind is registered yet: the first ones (decks.single_card,
self_pairs.single_card) come with the deck tables.
"""

from types import MappingProxyType
from typing import Mapping

from src.training.config_parsing.resident_dojo_parsing import DojoSpecParser

RESIDENT_DOJO_KINDS: Mapping[str, DojoSpecParser] = MappingProxyType({})
