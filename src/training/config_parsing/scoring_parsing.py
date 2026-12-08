"""The resident config's optional `scoring:` section -> ScoringConfig:
which games the round scoring suite scores, how their decks are
sampled, their label sources, and the checkpoint selection.

    scoring:
      games: [mtg, gwent]          # default: the dojos' games less TEST-tier
                                   # held-out ones, plus holdout.validation_games
      decks: {count: 512, seed: 0, min_cards: 4}
      labels:
        - {game: hearthstone, grouping: class, parquets: [data/metrics/...parquet]}
      selection: mean.deck_auc.all # or diet_loss (the default)

Absent, no round scoring runs and the best checkpoint is chosen by the
diet loss. A TEST-tier held-out game is never scored per round (TEST is
the final check, touched once).
"""

from dataclasses import dataclass, field
from pathlib import Path

from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.training.config_parsing.config_section import ConfigSection, construct_at
from src.training.config_parsing.plan_parsing import parse_game
from src.training.resident.checkpoint_selection import (
    DIET_LOSS,
    CheckpointSelection,
    DietLossSelection,
    selection_of,
)
from src.training.resident.game_scoring import LabelSource

# The deck sample when the config sets none
DEFAULT_SCORING_DECKS = EvaluationDeckSpec(count=512, seed=0)


@dataclass(frozen=True)
class ScoringConfig:
    """enabled: whether round scoring runs (the section is present).
    games: the scored games. decks: their deck sample. labels: their
    label sources. selection: the checkpoint selection."""

    enabled: bool = False
    games: frozenset[GameId] = frozenset()
    decks: EvaluationDeckSpec = DEFAULT_SCORING_DECKS
    labels: tuple[LabelSource, ...] = ()
    selection: CheckpointSelection = field(default_factory=DietLossSelection)


def parse_scoring(
    top: ConfigSection, dojo_games: frozenset[GameId], holdout: HoldoutSpec
) -> ScoringConfig:
    """top's optional `scoring:` section (module docstring) -> ScoringConfig.

    Inputs: top (the config's top section); dojo_games (every game a
        dojo reads); holdout (the run's).
    Output: ScoringConfig (the default when the section is absent).
    Side effects: marks keys read.
    Exceptions: ValueError naming the location for an unknown game, a
        TEST-tier held-out game scored, a label source of an unscored
        game, an unknown selection, or an unread key.

    Example:
        >>> parse_scoring(top, frozenset({GameId.MTG}), holdout).selection.name
        'diet_loss'
    """
    if not top.has("scoring"):
        return ScoringConfig()
    section = top.required_section("scoring")

    # The scored games: listed, or the default
    games = (dojo_games - holdout.test_games) | holdout.validation_games
    if section.has("games"):
        where = section.location_of("games")
        games = frozenset(
            parse_game(name, where) for name in section.required_str_list("games")
        )
    _require_scorable(games, holdout, section.location_of("games"))

    # The decks, the labels and the selection over them
    decks_section = section.optional_section("decks")
    decks = construct_at(
        decks_section.where,
        lambda: EvaluationDeckSpec(
            decks_section.optional("count", int, DEFAULT_SCORING_DECKS.count),
            decks_section.optional("seed", int, DEFAULT_SCORING_DECKS.seed),
            decks_section.optional("min_cards", int, DEFAULT_SCORING_DECKS.min_cards),
        ),
    )
    decks_section.reject_unread_keys()
    labels = tuple(_parse_label(entry, games) for entry in _label_sections(section))
    name = section.optional("selection", str, DIET_LOSS)
    selection = construct_at(
        section.location_of("selection"),
        lambda: selection_of(name, games, {label.grouping for label in labels}),
    )
    section.reject_unread_keys()
    return ScoringConfig(True, games, decks, labels, selection)


def _require_scorable(
    games: frozenset[GameId], holdout: HoldoutSpec, where: str
) -> None:
    """Raise unless games is non-empty and holds no TEST-tier held-out game.

    Private helper - single caller is parse_scoring.
    Inputs: games, holdout, where. Output: none. Side effects: none.
    Exceptions: ValueError naming where.
    """
    if not games:
        raise ValueError(f"{where}: round scoring needs a game")
    test = games & holdout.test_games
    if test:
        raise ValueError(
            f"{where}: {sorted(g.value for g in test)} are TEST-tier held-out games, "
            "scored only by the final check"
        )


def _label_sections(section: ConfigSection) -> list[ConfigSection]:
    """section's label entries (none when absent).

    Private helper - single caller is parse_scoring.
    Inputs: section. Output: list. Side effects: marks the key read.
    Exceptions: ValueError for a non-list.
    """
    return section.required_section_list("labels") if section.has("labels") else []


def _parse_label(entry: ConfigSection, games: frozenset[GameId]) -> LabelSource:
    """One `{game, grouping, parquets}` entry -> LabelSource of a scored game.

    Private helper - single caller is parse_scoring.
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
