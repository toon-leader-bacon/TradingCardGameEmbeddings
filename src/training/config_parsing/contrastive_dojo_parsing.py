"""The contrastive dojo kinds' parsers (the resident dojo catalog's
decks.single_card and self_pairs.single_card entries):

    - name: decks.mtg
      kind: decks.single_card
      game: mtg
      temperature: 0.0175     # optional, default 0.07
      per_group: 2            # optional, default 2 (k)

    - name: self_pairs.mtg
      kind: self_pairs.single_card
      game: mtg
      variants: jittered      # a chunk_mods chain: the task's variant mods

A head_reset other than never is refused (contrastive dojos have no
head), by ContrastiveDojoSpec.
"""

from src.dojos.resident.contrastive.contrastive_specs import (
    DEFAULT_PER_GROUP,
    DEFAULT_TEMPERATURE,
    ContrastiveDojoSpec,
    DeckPositivesSpec,
    PositiveSourceSpec,
    SelfPairPositivesSpec,
)
from src.dojos.resident.dojo_building import ResidentDojoSpec
from src.training.config_parsing.config_section import ConfigSection, construct_at
from src.training.config_parsing.plan_parsing import parse_game
from src.training.config_parsing.resident_dojo_parsing import DojoEntry


def parse_decks_single_card(
    section: ConfigSection, entry: DojoEntry
) -> ResidentDojoSpec:
    """A decks.single_card entry -> ContrastiveDojoSpec over the game's
    main-box decks.

    Inputs: section (the entry; shared keys read), entry.
    Output: ContrastiveDojoSpec. Side effects: marks keys read.
    Exceptions: ValueError, naming the location, for a missing or unknown
        game or a bad knob.

    Example:
        >>> parse_decks_single_card(ConfigSection({"game": "mtg"}, "dojos[0]"), entry).games
        frozenset({<GameId.MTG: 'mtg'>})
    """
    return _parse_contrastive(section, entry, DeckPositivesSpec())


def parse_self_pairs_single_card(
    section: ConfigSection, entry: DojoEntry
) -> ResidentDojoSpec:
    """A self_pairs.single_card entry -> ContrastiveDojoSpec over the
    game's cards, variants naming its task chain.

    Inputs: section, entry. Output: ContrastiveDojoSpec.
    Side effects: marks keys read.
    Exceptions: ValueError, naming the location, for a missing variants
        key or as parse_decks_single_card.

    Example:
        >>> parse_self_pairs_single_card(section, entry).positives
        SelfPairPositivesSpec(variants='jittered')
    """
    variants = section.required("variants", str)
    return _parse_contrastive(section, entry, SelfPairPositivesSpec(variants))


def _parse_contrastive(
    section: ConfigSection, entry: DojoEntry, positives: PositiveSourceSpec
) -> ContrastiveDojoSpec:
    """The keys every contrastive kind shares (game, temperature,
    per_group) -> the spec, its errors prefixed by the entry's location.

    Private helper - callers are the two kind parsers.
    Inputs: section, entry, positives. Output: ContrastiveDojoSpec.
    Side effects: marks keys read.
    Exceptions: ValueError naming the location.
    """
    game = parse_game(section.required("game", str), section.location_of("game"))
    temperature = section.optional("temperature", float, DEFAULT_TEMPERATURE)
    per_group = section.optional("per_group", int, DEFAULT_PER_GROUP)
    return construct_at(
        section.where,
        lambda: ContrastiveDojoSpec(
            entry.name,
            game,
            entry.augmentation,
            entry.head_reset,
            positives,
            temperature,
            per_group,
        ),
    )
