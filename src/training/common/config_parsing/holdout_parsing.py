"""A run config's `holdout:` section -> HoldoutSpec, and the checks both
trainers make of a teacher's views against it."""

from src.schema.game_id import GameId
from src.schema.holdout import DEFAULT_DECK_SPLIT_RATIOS, HoldoutSpec
from src.teacher.teacher_settings import TeacherViews
from src.training.common.config_parsing.config_section import (
    ConfigSection,
    checked_scalar,
    construct_at,
)

_TIER_COUNT = 3


def parse_holdout(section: ConfigSection) -> HoldoutSpec:
    """{"seed", "tier_ratios": [train, test, validation], "held_out_games":
    [GameId values], "deck_split_ratios": [train, test, validation]} ->
    HoldoutSpec; held_out_games optional (empty), deck_split_ratios
    optional (HoldoutSpec's default).

    Inputs: section ("holdout"). Output: HoldoutSpec.
    Side effects: none.
    Exceptions: ValueError for a ratio list that is not three numbers, or
        an unknown game.

    Example:
        >>> parse_holdout(ConfigSection({"seed": 0, "tier_ratios": [8, 1, 1]}, "holdout"))
        HoldoutSpec(seed=0, tier_ratios=(8.0, 1.0, 1.0), ...)
    """
    seed = section.required("seed", int)
    tier_ratios = parse_ratios(section, "tier_ratios")
    deck_split_ratios = (
        parse_ratios(section, "deck_split_ratios")
        if section.has("deck_split_ratios")
        else DEFAULT_DECK_SPLIT_RATIOS
    )
    games = frozenset(
        parse_game(value, section.location_of("held_out_games"))
        for value in section.optional_str_list("held_out_games")
    )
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
