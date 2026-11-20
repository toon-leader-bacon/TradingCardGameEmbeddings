"""The kind registry: a config name -> its settings parser. Config reads
`positives:` keys and `sources:` kinds through it, so adding a kind is
one line here (and its module), with no branch elsewhere."""

from collections.abc import Callable, Mapping
from types import MappingProxyType

from src.training.common.config_parsing.config_section import ConfigSection
from src.training.resident_training.positive_kinds import (
    decks,
    self_pairs,
    teacher_neighbours,
)
from src.training.resident_training.positive_kinds.positive_kind import (
    KindParseContext,
    PositiveKind,
)

# A kind's parser: its (possibly empty) `positives:` section and the run's
# parse context -> the kind; reads its keys and calls reject_unread_keys.
# Every refusal carries its location: ConfigSection's own do, and a
# parser's own refusals use section.where (e.g. "config.positives.
# teacher_neighbours needs a teacher: section"); callers do not wrap
KindParser = Callable[[ConfigSection, KindParseContext], PositiveKind]

KIND_PARSERS: Mapping[str, KindParser] = MappingProxyType(
    {
        decks.NAME: decks.parse_deck_positives,
        teacher_neighbours.NAME: teacher_neighbours.parse_neighbour_positives,
        **{
            selection.value: self_pairs.self_pair_parser_of(selection)
            for selection in self_pairs.SelfPairSelection
        },
    }
)


def kind_parser_of(name: str, where: str) -> KindParser:
    """The parser registered under name, in the project's registry format
    (as variant_parsing's _STEP_PARSERS and choice_of).

    Inputs: name (a `positives:` key or a source's `positives:` value),
        where (that key's or value's location).
    Output: KindParser.
    Side effects: none.
    Exceptions: ValueError f"{where} is {name!r}, want one of
        {sorted(KIND_PARSERS)}".

    Example:
        >>> kind_parser_of("decks", "config.sources.0.positives") is decks.parse_deck_positives
        True
    """
    result = KIND_PARSERS.get(name)
    if result is None:
        raise ValueError(f"{where} is {name!r}, want one of {sorted(KIND_PARSERS)}")
    return result
