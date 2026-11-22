"""A run config's `holdout:` section -> HoldoutSpec, and the checks both
trainers make of a teacher's views against it."""

from src.schema.game_id import GameId
from src.schema.holdout import DEFAULT_DECK_SPLIT_RATIOS, HeldOutGames, HoldoutSpec
from src.teacher.teacher_settings import TeacherViews
from src.training.common.config_parsing.config_section import (
    ConfigSection,
    checked_scalar,
    construct_at,
)

_TIER_COUNT = 3

_HELD_OUT_KEY = "held_out_games"

# The two forms held_out_games takes, for error messages
_FORMS = (
    "held_out_games takes a list of games (each validation-tier) or "
    "{test: [games], validation: [games]}"
)


def parse_holdout(section: ConfigSection) -> HoldoutSpec:
    """{"seed", "tier_ratios": [train, test, validation], "held_out_games",
    "deck_split_ratios": [train, test, validation]} -> HoldoutSpec.
    held_out_games (optional: none held out) is either a list of games,
    each VALIDATION-tier, or a mapping {test: [games], validation:
    [games]}, both keys optional; deck_split_ratios is optional
    (HoldoutSpec's default).

    Inputs: section ("holdout"). Output: HoldoutSpec.
    Side effects: none.
    Exceptions: ValueError for a ratio list that is not three numbers, an
        unknown game, a held_out_games that is neither form, an unknown
        tier key, or a game under both tiers.

    Example:
        >>> parse_holdout(ConfigSection({"seed": 0, "tier_ratios": [8, 1, 1],
        ...     "held_out_games": {"test": ["gundam"], "validation": ["gwent"]}}, "holdout"))
        HoldoutSpec(seed=0, ..., held_out_games=HeldOutGames({gundam: test, gwent:
            validation}), ...)
    """
    seed = section.required("seed", int)
    tier_ratios = parse_ratios(section, "tier_ratios")
    deck_split_ratios = (
        parse_ratios(section, "deck_split_ratios")
        if section.has("deck_split_ratios")
        else DEFAULT_DECK_SPLIT_RATIOS
    )
    games = _held_out_games_of(section)
    section.reject_unread_keys()
    return construct_at(
        section.where,
        lambda: HoldoutSpec(
            seed=seed,
            tier_ratios=tier_ratios,
            held_out_games=games,
            deck_split_ratios=deck_split_ratios,
        ),
    )


def _held_out_games_of(section: ConfigSection) -> HeldOutGames:
    """Private helper - single consumer is parse_holdout.

    Inputs: section (the holdout section; reads held_out_games).
    Output: HeldOutGames: a list's games at VALIDATION; a mapping's per
        tier; HeldOutGames() when absent.
    Side effects: marks held_out_games (and the mapping's keys) read.
    Exceptions: ValueError naming the location for a value that is
        neither a list nor a mapping, an unknown game or tier key, or a
        game under both tiers.
    """
    # The plain list (or nothing): every game VALIDATION-tier. Its errors
    # (a scalar, an unknown game) name both forms
    if not section.holds_mapping(_HELD_OUT_KEY):
        try:
            validation = _games_listed_at(section, _HELD_OUT_KEY)
        except ValueError as error:
            raise ValueError(f"{error} ({_FORMS})") from error
        return HeldOutGames.of_tiers(validation=validation)

    # The mapping: one list per tier, a game under both refused
    tiers = section.required_section(_HELD_OUT_KEY)
    test = _games_listed_at(tiers, "test")
    validation = _games_listed_at(tiers, "validation")
    tiers.reject_unread_keys()
    return construct_at(
        section.location_of(_HELD_OUT_KEY),
        lambda: HeldOutGames.of_tiers(test=test, validation=validation),
    )


def _games_listed_at(section: ConfigSection, key: str) -> frozenset[GameId]:
    """Private helper - consumer is _held_out_games_of: section[key] (an
    optional list) as games, each through parse_game.

    Inputs: section, key. Output: frozenset[GameId] (empty when absent).
    Side effects: marks key read.
    Exceptions: ValueError naming the location for an unknown game or a
        value that is not a list of strings.
    """
    return frozenset(
        parse_game(value, section.location_of(key))
        for value in section.optional_str_list(key)
    )


def parse_ratios(section: ConfigSection, key: str) -> tuple[float, float, float]:
    """section[key] as (train, test, validation) ratios.

    Inputs: section, key (a required three-number list).
    Output: three floats. Side effects: marks key read.
    Exceptions: ValueError naming the location if key is missing or not a
        list of three numbers.

    Example:
        >>> parse_ratios(ConfigSection({"r": [8, 1, 1]}, "holdout"), "r")
        (8.0, 1.0, 1.0)
    """
    location = section.location_of(key)
    ratios = section.required_list(key)
    if len(ratios) != _TIER_COUNT:
        raise ValueError(f"{location} must have {_TIER_COUNT} numbers")
    train, test, validation = (
        checked_scalar(ratio, float, f"{location}.{index}")
        for index, ratio in enumerate(ratios)
    )
    return (train, test, validation)


def parse_game(value: str, where: str) -> GameId:
    """GameId(value), with a message naming the valid games.

    Inputs: value, where (for the message). Output: GameId.
    Side effects: none. Exceptions: ValueError for an unknown game.

    Example:
        >>> parse_game("mtg", "warm_feature_cache")
        <GameId.MTG: 'mtg'>
    """
    try:
        return GameId(value)
    except ValueError as error:
        choices = sorted(game.value for game in GameId)
        raise ValueError(
            f"{where}: unknown game {value!r}, want one of {choices}"
        ) from error


def require_visible_views(views: TeacherViews, holdout: HoldoutSpec) -> None:
    """Raise unless each view keeps only cards its split may see
    (card_tiers within holdout.visible_tiers(split)): the student hides
    the others, so their pairs would be dropped silently.

    Inputs: views, holdout. Output: None. Side effects: none.
    Exceptions: ValueError naming each view and its hidden tiers.

    Example:
        >>> require_visible_views(config.teacher, config.plan.holdout)
    """
    # deck_splits are deliberately not limited: which decks a view counts
    # is an experiment choice (plans/teacher_student_training.md)
    hidden = {
        split.value: sorted(
            tier.value for tier in settings.card_tiers - holdout.visible_tiers(split)
        )
        for split, settings in views.by_split.items()
        if not settings.card_tiers <= holdout.visible_tiers(split)
    }
    if hidden:
        raise ValueError(f"teacher views keep cards their split cannot see: {hidden}")
