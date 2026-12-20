"""A resident run config's `dojos:` list -> ResidentDojoSpecs.

Every entry names one dojo; the keys every kind shares are read here,
the rest by the kind's parser (the resident dojo catalog,
../resident/dojo_catalog.py):

    dojos:
      - name: decks.mtg                 # unique in the run
        kind: decks.single_card         # a catalog kind
        augmentation: jittered          # optional: a chunk_mods chain
        base_depth: 1                   # optional: 1 (fields, the default) or 0 (whole card)
        head_reset: {kind: every_rounds, every: 5}   # optional: never
        game: mtg                       # ...and the kind's own keys

head_reset kinds: never, every_rounds {every}, on_saturation.
"""

from typing import Callable, Mapping, NamedTuple

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    FrontierDepth,
    depth_value_of,
    frontier_depth_of,
)
from src.dojos.resident.dojo_building import ResidentDojoSpec
from src.dojos.resident.head_reset_policy import (
    HeadResetPolicy,
    NeverReset,
    ResetEveryRounds,
    ResetOnSaturation,
)
from src.training.config_parsing.config_section import (
    ConfigSection,
    construct_at,
    parse_by_kind,
)


class DojoEntry(NamedTuple):
    """The keys every dojo entry shares, parsed: its name, its
    augmentation chain's name (None: no augmentation), its head reset
    policy, whether it takes the shared augmentation suites (False:
    `shared_augmentations: off`) and its base depth. A kind's parser
    builds its spec from these and its own keys.
    """

    name: str
    augmentation: str | None
    head_reset: HeadResetPolicy
    takes_shared_augmentations: bool = True
    base_depth: FrontierDepth = FIELD_DEPTH


# A kind's parser: its own keys (the entry's section, the shared keys
# already read) and the shared ones -> the spec. It reads every key it
# knows; parse_dojo_specs rejects the rest.
DojoSpecParser = Callable[[ConfigSection, DojoEntry], ResidentDojoSpec]


def parse_dojo_specs(
    sections: list[ConfigSection], kinds: Mapping[str, DojoSpecParser]
) -> tuple[ResidentDojoSpec, ...]:
    """The `dojos:` entries -> specs, in order.

    Inputs: sections (the dojos list's entries), kinds (kind name ->
        parser: the resident dojo catalog).
    Output: tuple of ResidentDojoSpec, one per entry.
    Side effects: none.
    Exceptions: ValueError, naming the entry's location, for a missing
        name or kind, an unknown kind, a repeated name, an unknown head
        reset kind, an unread key, a spec not named as its entry, or
        whatever the kind's parser raises.

    Example:
        >>> specs = parse_dojo_specs(top.required_section_list("dojos"), RESIDENT_DOJO_KINDS)
    """
    result: list[ResidentDojoSpec] = []
    names: set[str] = set()

    # Each entry: the shared keys, then the kind's own
    for section in sections:
        entry = _parse_entry(section)
        # Names are the run's dojo ids: unique
        if entry.name in names:
            raise ValueError(
                f"{section.location_of('name')}: dojo {entry.name!r} is repeated"
            )
        names.add(entry.name)
        kind = section.required("kind", str)
        parser = _parser_of(kind, kinds, section.location_of("kind"))
        spec = parser(section, entry)
        if spec.name != entry.name:
            raise ValueError(
                f"{section.where}: kind {kind!r} named its spec "
                f"{spec.name!r}, not the entry's {entry.name!r}"
            )
        section.reject_unread_keys()
        result.append(spec)
    return tuple(result)


def parse_head_reset(section: ConfigSection) -> HeadResetPolicy:
    """`{kind: never}`, `{kind: every_rounds, every}` or `{kind:
    on_saturation}` -> HeadResetPolicy.

    Inputs: section. Output: HeadResetPolicy. Side effects: none.
    Exceptions: ValueError for an unknown kind, an unread key or every < 1.

    Example:
        >>> parse_head_reset(ConfigSection({"kind": "every_rounds", "every": 5}, "h"))
        ResetEveryRounds(every=5)
    """
    return parse_by_kind(section, _HEAD_RESET_PARSERS)


def _parse_entry(section: ConfigSection) -> DojoEntry:
    """The shared keys of one dojo entry: name, [augmentation],
    [head_reset] (NeverReset when absent), [shared_augmentations] (a bool;
    YAML's `off` reads as false; absent: true), [base_depth] (a depth
    int; absent: 1).

    Private helper - single caller is parse_dojo_specs.
    Inputs: section. Output: DojoEntry. Side effects: marks keys read.
    Exceptions: ValueError for a missing name or a bad head_reset.
    """
    name = section.required("name", str)
    augmentation = (
        section.required("augmentation", str) if section.has("augmentation") else None
    )
    head_reset = (
        parse_head_reset(section.required_section("head_reset"))
        if section.has("head_reset")
        else NeverReset()
    )
    takes_shared = section.optional("shared_augmentations", bool, True)
    base_depth = construct_at(
        section.location_of("base_depth"),
        lambda: frontier_depth_of(
            section.optional("base_depth", int, depth_value_of(FIELD_DEPTH))
        ),
    )
    return DojoEntry(name, augmentation, head_reset, takes_shared, base_depth)


def _parser_of(
    kind: str, kinds: Mapping[str, DojoSpecParser], where: str
) -> DojoSpecParser:
    """kinds[kind], or a ValueError listing the known kinds.

    Private helper - single caller is parse_dojo_specs.
    Inputs: kind, kinds, where. Output: DojoSpecParser.
    Side effects: none. Exceptions: ValueError for an unknown kind.
    """
    parser = kinds.get(kind)
    if parser is None:
        raise ValueError(f"{where} is {kind!r}, want one of {sorted(kinds)}")
    return parser


def _parse_every_rounds(section: ConfigSection) -> HeadResetPolicy:
    """`{kind: every_rounds, every}` -> ResetEveryRounds.

    Private helper - consumer is _HEAD_RESET_PARSERS.
    Inputs: section (kind read). Output: ResetEveryRounds.
    Side effects: none. Exceptions: ValueError for every < 1.
    """
    every = section.required("every", int)
    return construct_at(section.where, lambda: ResetEveryRounds(every))


# Each head reset kind's parser (parse_by_kind refuses unread keys)
_HEAD_RESET_PARSERS: dict[str, Callable[[ConfigSection], HeadResetPolicy]] = {
    "never": lambda section: NeverReset(),
    "every_rounds": _parse_every_rounds,
    "on_saturation": lambda section: ResetOnSaturation(),
}
