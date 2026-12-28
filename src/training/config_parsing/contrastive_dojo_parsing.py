"""The contrastive dojo kinds' parsers (the resident dojo catalog's
decks, self_pairs, teacher_neighbours and misfits .single_card entries,
and the decks group styles: decks.missing_card, decks.odd_one_out,
decks.cross_slice, decks.slice_match, decks.card_in_contexts, with the
same keys as decks.single_card and per_group as each style needs it:
missing card k >= 2 (a slice of k - 1), odd one out k >= 2 (plus an
intruder), cross-slice and slice match an even k (two slices of k / 2),
card in contexts an odd k >= 3):

    - name: decks.mtg
      kind: decks.single_card
      game: mtg
      temperature: 0.0175     # optional, default 0.07
      per_group: 2            # optional, default 2 (k)
      staple_threshold: 0.001 # optional: staple subsampling's t (none: uniform)

    - name: self_pairs.mtg
      kind: self_pairs.single_card
      game: mtg
      variants: jittered      # a chunk_mods chain: the task's variant mods

    - name: teacher.mtg
      kind: teacher_neighbours.single_card
      game: mtg
      teacher: ppmi           # a teachers: entry
      loss: info_nce          # optional: info_nce (default) | kl
      weighted_draw: false    # optional: neighbours in proportion to cosines
      weighted_positives: false   # optional: pairs weighted by cosines

    - name: misfits.mtg
      kind: misfits.single_card
      game: mtg
      variants: jittered      # as self_pairs; anchors no other dojo covers

A head_reset other than never is refused (contrastive dojos have no
head), by ContrastiveDojoSpec.
"""

from src.dojos.resident.lesson_scopes import LessonScope
from src.dojos.resident.contrastive.contrastive_specs import (
    DEFAULT_PER_GROUP,
    DEFAULT_TEMPERATURE,
    ContrastiveDojoSpec,
    ContrastiveStyleKind,
    DeckPositivesSpec,
    MisfitPositivesSpec,
    NeighbourLoss,
    PositiveSourceSpec,
    SelfPairPositivesSpec,
    TeacherNeighbourPositivesSpec,
)
from src.dojos.resident.dojo_building import ResidentDojoSpec
from src.training.config_parsing.config_section import ConfigSection, construct_at
from src.training.config_parsing.plan_parsing import parse_game
from src.training.config_parsing.resident_dojo_parsing import (
    DojoEntry,
    DojoSpecParser,
)


def decks_parser(style: ContrastiveStyleKind) -> DojoSpecParser:
    """The parser of the decks.<style> kind.

    Inputs: style. Output: DojoSpecParser (parse_decks bound to style).
    Side effects: none. Exceptions: none.

    Example:
        >>> decks_parser(ContrastiveStyleKind.MISSING_CARD)(section, entry).games
        frozenset({<GameId.MTG: 'mtg'>})
    """

    def parse(section: ConfigSection, entry: DojoEntry) -> ResidentDojoSpec:
        """parse_decks in style. Inputs: section, entry.
        Output: ContrastiveDojoSpec. Side effects: marks keys read.
        Exceptions: as parse_decks."""
        return parse_decks(section, entry, style)

    return parse


def parse_decks(
    section: ConfigSection, entry: DojoEntry, style: ContrastiveStyleKind
) -> ResidentDojoSpec:
    """A decks.<style> entry -> ContrastiveDojoSpec over the game's
    main-box decks in style.

    Inputs: section (the entry; shared keys read), entry, style.
    Output: ContrastiveDojoSpec. Side effects: marks keys read.
    Exceptions: ValueError, naming the location, for a missing or unknown
        game or a bad knob.

    Example:
        >>> section = ConfigSection({"game": "mtg"}, "dojos[0]")
        >>> parse_decks(section, entry, ContrastiveStyleKind.SINGLE_CARD).games
        frozenset({<GameId.MTG: 'mtg'>})
    """
    threshold = section.optional_or_none("staple_threshold", float)
    positives = construct_at(section.where, lambda: DeckPositivesSpec(threshold))
    return _parse_contrastive(section, entry, positives, style)


def parse_self_pairs_single_card(
    section: ConfigSection, entry: DojoEntry
) -> ResidentDojoSpec:
    """A self_pairs.single_card entry -> ContrastiveDojoSpec over the
    game's cards, variants naming its task chain.

    Inputs: section, entry. Output: ContrastiveDojoSpec.
    Side effects: marks keys read.
    Exceptions: ValueError, naming the location, for a missing variants
        key or as parse_decks.

    Example:
        >>> parse_self_pairs_single_card(section, entry).positives
        SelfPairPositivesSpec(variants='jittered')
    """
    variants = section.required("variants", str)
    return _parse_contrastive(section, entry, SelfPairPositivesSpec(variants))


def parse_teacher_neighbours_single_card(
    section: ConfigSection, entry: DojoEntry
) -> ResidentDojoSpec:
    """A teacher_neighbours.single_card entry -> ContrastiveDojoSpec over
    the named run teacher's neighbours (whether the name is a teachers:
    entry of the dojo's game is checked by parse_resident_run_config).

    Inputs: section, entry. Output: ContrastiveDojoSpec.
    Side effects: marks keys read.
    Exceptions: ValueError, naming the location, for a missing teacher
        key, a loss outside info_nce | kl, or as parse_decks.

    Example:
        >>> parse_teacher_neighbours_single_card(section, entry).positives.loss
        <NeighbourLoss.INFO_NCE: 'info_nce'>
    """
    teacher = section.required("teacher", str)
    loss = section.optional_choice("loss", NeighbourLoss, NeighbourLoss.INFO_NCE)
    weighted_draw = section.optional("weighted_draw", bool, False)
    weighted_positives = section.optional("weighted_positives", bool, False)
    positives = construct_at(
        section.where,
        lambda: TeacherNeighbourPositivesSpec(
            teacher, loss, weighted_draw, weighted_positives
        ),
    )
    return _parse_contrastive(section, entry, positives)


def parse_misfits_single_card(
    section: ConfigSection, entry: DojoEntry
) -> ResidentDojoSpec:
    """A misfits.single_card entry -> a derived ContrastiveDojoSpec, self
    pairs over the cards no other dojo covers.

    Inputs: section, entry. Output: ContrastiveDojoSpec (derived).
    Side effects: marks keys read.
    Exceptions: ValueError as parse_self_pairs_single_card.

    Example:
        >>> parse_misfits_single_card(section, entry).derived
        True
    """
    variants = section.required("variants", str)
    return _parse_contrastive(section, entry, MisfitPositivesSpec(variants))


def _parse_contrastive(
    section: ConfigSection,
    entry: DojoEntry,
    positives: PositiveSourceSpec,
    style: ContrastiveStyleKind = ContrastiveStyleKind.SINGLE_CARD,
) -> ContrastiveDojoSpec:
    """The keys every contrastive kind shares (game, temperature,
    per_group, scope) -> the spec, its errors prefixed by the entry's location.

    Private helper - callers are the kind parsers.
    Inputs: section, entry, positives, style. Output: ContrastiveDojoSpec.
    Side effects: marks keys read.
    Exceptions: ValueError naming the location.
    """
    game = parse_game(section.required("game", str), section.location_of("game"))
    temperature = section.optional("temperature", float, DEFAULT_TEMPERATURE)
    per_group = section.optional("per_group", int, DEFAULT_PER_GROUP)
    scope = (
        section.optional_choice("scope", LessonScope, LessonScope.STEP)
        if section.has("scope")
        else None
    )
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
            style,
            entry.takes_shared_augmentations,
            entry.base_depth,
            scope,
        ),
    )
