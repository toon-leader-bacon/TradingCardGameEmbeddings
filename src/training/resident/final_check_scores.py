"""One final check entry's scores on the host (final_check.py): per game
its scalars and per-deck AUCs, and per entry the round-style scalar names
with each game's deck AUC bootstrap intervals.
"""

from dataclasses import dataclass
from typing import Mapping
from uuid import UUID

import numpy as np

from src.evaluation.bootstrap_intervals import bootstrap_interval
from src.evaluation.device_scoring.deck_auc import DeckAucView
from src.evaluation.device_scoring.game_scores import (
    GameScores,
    deck_auc_name,
    game_scalar_name,
    macro_means,
)
from src.evaluation.device_scoring.scoring_sets import GameScoringSet
from src.schema.game_id import GameId


@dataclass(frozen=True, eq=False)
class HostGameScores:
    """One game's scores for one entry, on the host.

    game: the scored game.
    scalars: per-game scalar name -> finite value (GameScores.host_scalars).
    per_deck: view -> float64 [g] per-deck AUCs (NaN: nothing to score in
        that view); empty without decks.
    deck_uuids: one per deck, in per_deck's order; empty without decks.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    game: GameId
    scalars: Mapping[str, float]
    per_deck: Mapping[DeckAucView, np.ndarray]
    deck_uuids: tuple[UUID, ...]

    @classmethod
    def of(cls, scores: GameScores, scoring_set: GameScoringSet) -> "HostGameScores":
        """scores (scoring_set's) read back to the host.

        Inputs: scores, scoring_set (the set they scored: its deck uuids).
        Output: HostGameScores.
        Side effects: host reads (the scalars, then each view's AUCs).
        Exceptions: none.

        Example:
            >>> HostGameScores.of(scores, scoring_set).scalars["deck_auc.all"]
            0.71
        """
        decks = scoring_set.decks
        return cls(
            scores.game,
            scores.host_scalars(),
            {
                view: values.double().cpu().numpy()
                for view, values in scores.per_deck.items()
            },
            () if decks is None else decks.deck_uuids,
        )

    def deck_auc_intervals(
        self, draws: int, rng: np.random.Generator
    ) -> dict[str, tuple[float, float]]:
        """Each reported deck AUC scalar's 95% bootstrap interval over its
        view's finite per-deck values (bootstrap_interval), by per-game
        scalar name; a view not reported has none.

        Inputs: draws (>= 1), rng (advanced; one per game).
        Output: dict. Side effects: advances rng. Exceptions: none.

        Example:
            >>> host.deck_auc_intervals(1000, rng)["deck_auc.all"]
            (0.68, 0.74)
        """
        result: dict[str, tuple[float, float]] = {}
        for view, values in self.per_deck.items():
            name = deck_auc_name(view)
            finite = values[np.isfinite(values)]
            if name in self.scalars and len(finite):
                result[name] = bootstrap_interval(finite, draws, rng)
        return result


@dataclass(frozen=True, eq=False)
class CheckpointScores:
    """One entry's scores, one HostGameScores per game in config.games'
    order (score_checkpoint's).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    games: tuple[HostGameScores, ...]

    def scalars(self) -> dict[str, float]:
        """Every scalar as a round names it: "<game>.<scalar>" per game,
        then "mean.<scalar>" (macro_means over the games that have it).

        Inputs: none. Output: dict. Side effects: none. Exceptions: none.

        Example:
            >>> scores.scalars()["mean.deck_auc.all"]
            0.71
        """
        result = {
            game_scalar_name(host.game, name): value
            for host in self.games
            for name, value in host.scalars.items()
        }
        result.update(macro_means([host.scalars for host in self.games]))
        return result

    def intervals(self, draws: int, seed: int) -> dict[str, tuple[float, float]]:
        """Every game's deck AUC intervals (HostGameScores.deck_auc_intervals)
        by "<game>.<scalar>"; one generator per game, seeded by (seed, the
        game's name), so a game's intervals never depend on the others.

        Inputs: draws (>= 1), seed (the deck sample's).
        Output: dict. Side effects: none. Exceptions: none.

        Example:
            >>> scores.intervals(1000, 0)["mtg.deck_auc.all"]
            (0.68, 0.74)
        """
        result: dict[str, tuple[float, float]] = {}
        for host in self.games:
            rng = np.random.default_rng([seed, *host.game.value.encode()])
            for name, pair in host.deck_auc_intervals(draws, rng).items():
                result[game_scalar_name(host.game, name)] = pair
        return result
