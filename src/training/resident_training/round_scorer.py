"""RoundScorer: every scored game scored on its TEST scoring set after a
round, for the run's best checkpoint.

Only TRAIN and TEST ever reach the trainer: the scoring sets are TEST's
(TEST decks, TEST-tier cold-start anchors). The scored games are the
trained games and the TEST-tier held-out games (every card and deck of
one is TEST), the latter outside mean.*; VALIDATION-tier games are
scripts/score_encoders.py's job, with --final.
"""

from dataclasses import dataclass
from typing import Mapping

import torch

from src.evaluation.device_scoring.game_scores import (
    SelectionScalar,
    macro_means,
    score_game,
)
from src.evaluation.device_scoring.scoring_sets import GameScoringSet
from src.schema.game_id import GameId
from src.training.resident_training.card_inputs import CardInputs
from src.training.resident_training.game_scoring import (
    canonical_embeddings,
    row_space_key_of,
)
from src.training.resident_training.scoring_spec import ScoringSpec


@dataclass(frozen=True)
class RoundScores:
    """One round's scores, host floats (NaN scalars left out).

    by_game: game -> scalar name -> value.
    means: "mean.<scalar>" -> the unweighted mean over the trained games
        that have it (macro_means); scored held-out games are not in it.
    selection: the scalar the run's best checkpoint is chosen by.
    selection_value: its value this round; None when it is absent (a
        view or label with nothing to score).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    by_game: Mapping[GameId, Mapping[str, float]]
    means: Mapping[str, float]
    selection: SelectionScalar
    selection_value: float | None


class RoundScorer:
    """Scores the head on every scored game's canonical X.

    Construction checks once that each scoring set indexes its game's X
    and sits on X's device; score() then reads the device once per game.
    """

    def __init__(
        self,
        scoring_sets: Mapping[GameId, GameScoringSet],
        inputs_by_game: Mapping[GameId, CardInputs],
        spec: ScoringSpec,
    ) -> None:
        """Inputs: scoring_sets (on the device, one per scored game),
            inputs_by_game (every game's X; each scored game must have
            one), spec (the run's `evaluation:` block; its selection picks
            best/).
        Output: none. Side effects: none.
        Exceptions: ValueError if scoring_sets is empty, a scored game has
            no X, a set's key is not its X's row space
            (RowSpaceKey.require_same), or a set is on another device.

        Example:
            >>> RoundScorer(sets, inputs_by_game, config.scoring)
        """
        _require_scoring_sets_fit(scoring_sets, inputs_by_game)
        self._scoring_sets = dict(scoring_sets)
        self._inputs = {game: inputs_by_game[game] for game in scoring_sets}
        self._spec = spec

    @property
    def spec(self) -> ScoringSpec:
        """The spec this scorer was built for (the trainer checks it is the
        config's). Inputs: none. Output: ScoringSpec. Side effects: none.
        Exceptions: none."""
        return self._spec

    def score(self, head: torch.nn.Module) -> RoundScores:
        """Every scored game: canonical_embeddings through head, then
        score_game, read once; then the macro means over the trained
        games (not spec.scored_held_out_games) and the selection.

        Inputs: head (the model's embedding head, on the device).
        Output: RoundScores.
        Side effects: one host read per game; the head's mode is toggled
            to eval and restored (canonical_embeddings).
        Exceptions: whatever the head raises.

        Example:
            >>> scorer.score(model.card_pipeline.embedding_head).selection_value
            0.71
        """
        by_game: dict[GameId, dict[str, float]] = {}

        # Each game: embed its canonical X, score it, read it once
        for game, scoring_set in self._scoring_sets.items():
            embeddings = canonical_embeddings(head, self._inputs[game])
            by_game[game] = score_game(embeddings, scoring_set).host_scalars()

        # Means over the trained games, then the selection scalar
        held_out = set(self._spec.scored_held_out_games)
        means = macro_means(
            [scores for game, scores in by_game.items() if game not in held_out]
        )
        selection = self._spec.selection
        return RoundScores(
            by_game, means, selection, selection.value_in(by_game, means)
        )


def _require_scoring_sets_fit(
    scoring_sets: Mapping[GameId, GameScoringSet],
    inputs_by_game: Mapping[GameId, CardInputs],
) -> None:
    """Private helper - single consumer is RoundScorer.__init__.

    Inputs: scoring_sets, inputs_by_game. Output: none. Side effects: none.
    Exceptions: ValueError as RoundScorer.__init__.
    """
    if not scoring_sets:
        raise ValueError("a round scorer needs at least one scoring set")
    for game, scoring_set in scoring_sets.items():
        inputs = inputs_by_game.get(game)
        if inputs is None:
            raise ValueError(f"{game.value} is scored but has no X")
        what = f"{game.value}'s X"
        row_space_key_of(inputs.rows).require_same(scoring_set.rows.key, what)
        if scoring_set.population.device != inputs.features.device:
            raise ValueError(
                f"{game.value}'s scoring set is on {scoring_set.population.device}, "
                f"its X on {inputs.features.device}"
            )
