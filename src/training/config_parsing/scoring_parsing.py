"""The resident config's optional `scoring:` section -> ScoringConfig:
which games the round scoring suite scores, how their decks are
sampled, their label sources, and the checkpoint selection.

    scoring:
      games: [mtg, gwent]          # default (and the most allowed): the dojos'
                                   # games less TEST-tier held-out ones, plus
                                   # holdout.validation_games
      decks: {count: 512, seed: 0, min_cards: 4}
      labels:
        - {game: hearthstone, grouping: class, parquets: [data/metrics/...parquet]}
      selection: mean.deck_auc.all # or diet_loss (the default)

Absent, no round scoring runs and the best checkpoint is chosen by the
diet loss. Scoring only observes: a game no dojo trains joins X only as
a VALIDATION-tier held-out game (never a training game, which mods would
borrow from and statistics fit on), and a TEST-tier held-out game is
never scored per round (TEST is the final check, touched once).
"""

from dataclasses import dataclass
from pathlib import Path

from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.training.config_parsing.config_section import ConfigSection, construct_at
from src.training.config_parsing.plan_parsing import parse_game
from src.training.resident.checkpoint_selection import (
    DIET_LOSS,
    CheckpointSelection,
    selection_of,
)
from src.training.resident.game_scoring import LabelSource

# The deck sample when the config sets none
DEFAULT_SCORING_DECKS = EvaluationDeckSpec(count=512, seed=0)


@dataclass(frozen=True)
class ScoringConfig:
    """The `scoring:` section (round scoring on).

    games: the scored games (non-empty). decks: their deck sample.
    labels: their label sources, (game, grouping) distinct.
    selection: the checkpoint selection.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none (parse_scoring checks it).
    """

    games: frozenset[GameId]
    decks: EvaluationDeckSpec
    labels: tuple[LabelSource, ...]
    selection: CheckpointSelection


def parse_scoring(
    top: ConfigSection, dojo_games: frozenset[GameId], holdout: HoldoutSpec
) -> ScoringConfig | None:
    """top's optional `scoring:` section (module docstring) -> ScoringConfig.

    Inputs: top (the config's top section); dojo_games (every game a
        dojo reads); holdout (the run's).
    Output: ScoringConfig, or None when the section is absent.
    Side effects: marks keys read.
    Exceptions: ValueError naming the location for an unknown game, a
        game outside the default set (a TEST-tier held-out game, or one
        no dojo trains that is not a VALIDATION-tier held-out game), a
        label source of an unscored game or repeating a (game, grouping),
        an unknown selection, or an unread key.

    Example:
        >>> parse_scoring(top, frozenset({GameId.MTG}), holdout).selection.name
        'diet_loss'
    """
    if not top.has("scoring"):
        return None
    section = top.required_section("scoring")

    # The scored games: listed (within the default), or the default
    allowed = (dojo_games - holdout.test_games) | holdout.validation_games
    games = allowed
    if section.has("games"):
        where = section.location_of("games")
        games = frozenset(
            parse_game(name, where) for name in section.required_str_list("games")
        )
    _require_scorable(games, allowed, holdout, section.location_of("games"))

    # The decks, the labels and the selection over them
    decks = parse_deck_sample(section)
    labels = parse_label_sources(section, games)
    groupings = {
        game: {label.grouping for label in labels if label.game is game}
        for game in games
    }
    name = section.optional("selection", str, DIET_LOSS)
    selection = construct_at(
        section.location_of("selection"), lambda: selection_of(name, groupings)
    )
    section.reject_unread_keys()
    return ScoringConfig(games, decks, labels, selection)


def _require_scorable(
    games: frozenset[GameId],
    allowed: frozenset[GameId],
    holdout: HoldoutSpec,
    where: str,
) -> None:
    """Raise unless games is non-empty and within allowed (the default set).

    Private helper - single caller is parse_scoring.
    Inputs: games, allowed, holdout (names the TEST-tier ones), where.
    Output: none. Side effects: none.
    Exceptions: ValueError naming where.
    """
    if not games:
        raise ValueError(f"{where}: round scoring needs a game")
    test = {
        game for game in games if Split.VALIDATION not in holdout.scored_splits(game)
    }
    if test:
        raise ValueError(
            f"{where}: {sorted(g.value for g in test)} are TEST-tier held-out games, "
            "scored only by the final check"
        )
    untrained = games - allowed
    if untrained:
        raise ValueError(
            f"{where}: no dojo trains {sorted(g.value for g in untrained)}; scoring "
            "only observes, so such a game must be a holdout.validation_games game"
        )


def parse_deck_sample(section: ConfigSection) -> EvaluationDeckSpec:
    """section's optional `decks: {count, seed, min_cards}` (defaults:
    DEFAULT_SCORING_DECKS). Shared with final_check_parsing.

    Inputs: section (the one holding `decks:`). Output: EvaluationDeckSpec.
    Side effects: marks keys read.
    Exceptions: ValueError naming the location for a bad value or an
        unread key.

    Example:
        >>> parse_deck_sample(section).count
        512
    """
    decks_section = section.optional_section("decks")
    result = construct_at(
        decks_section.where,
        lambda: EvaluationDeckSpec(
            decks_section.optional("count", int, DEFAULT_SCORING_DECKS.count),
            decks_section.optional("seed", int, DEFAULT_SCORING_DECKS.seed),
            decks_section.optional("min_cards", int, DEFAULT_SCORING_DECKS.min_cards),
        ),
    )
    decks_section.reject_unread_keys()
    return result


def parse_label_sources(
    section: ConfigSection, games: frozenset[GameId]
) -> tuple[LabelSource, ...]:
    """section's optional `labels:` entries, each of one of games, no
    (game, grouping) twice. Shared with final_check_parsing.

    Inputs: section, games (the scored ones). Output: tuple.
    Side effects: marks keys read.
    Exceptions: as _parse_label; ValueError naming the repeated pair.

    Example:
        >>> parse_label_sources(section, frozenset({GameId.GWENT}))[0].grouping
        'faction'
    """
    result: list[LabelSource] = []
    seen: set[tuple[GameId, str]] = set()
    for entry in _label_sections(section):
        label = _parse_label(entry, games)
        if (label.game, label.grouping) in seen:
            raise ValueError(
                f"{entry.where}: {label.game.value} has grouping {label.grouping!r} twice"
            )
        seen.add((label.game, label.grouping))
        result.append(label)
    return tuple(result)


def _label_sections(section: ConfigSection) -> list[ConfigSection]:
    """section's label entries (none when absent).

    Private helper - single caller is parse_label_sources.
    Inputs: section. Output: list. Side effects: marks the key read.
    Exceptions: ValueError for a non-list.
    """
    return section.required_section_list("labels") if section.has("labels") else []


def _parse_label(entry: ConfigSection, games: frozenset[GameId]) -> LabelSource:
    """One `{game, grouping, parquets}` entry -> LabelSource of a scored game.

    Private helper - single caller is parse_label_sources.
    Inputs: entry, games (the scored ones). Output: LabelSource.
    Side effects: marks keys read.
    Exceptions: ValueError naming the entry for an unknown or unscored
        game, an empty grouping or no parquet, or an unread key.
    """
    game = parse_game(entry.required("game", str), entry.location_of("game"))
    if game not in games:
        raise ValueError(f"{entry.where}: {game.value} is not a scored game")
    grouping = entry.required("grouping", str)
    parquets = tuple(Path(path) for path in entry.required_str_list("parquets"))
    entry.reject_unread_keys()
    return construct_at(entry.where, lambda: LabelSource(game, grouping, parquets))
