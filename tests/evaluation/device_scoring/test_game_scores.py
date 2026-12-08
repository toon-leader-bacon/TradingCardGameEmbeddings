import math

import numpy as np
import pytest
import torch

from src.evaluation.device_scoring.deck_auc import DeckAucView, deck_aucs
from src.evaluation.device_scoring.game_scores import (
    GameScores,
    game_scalar_names,
    macro_means,
    score_game,
)
from src.schema.game_id import GameId
from tests.evaluation.device_scoring.scoring_fixtures import (
    label_column,
    scoring_decks,
    scoring_rows,
    scoring_set,
)


def _embeddings(rows: int, width: int, seed: int) -> torch.Tensor:
    return torch.tensor(np.random.default_rng(seed).normal(size=(rows, width)))


class TestScoreGame:
    def test_reports_every_scalar_of_a_full_set(self) -> None:
        labels = (label_column([r % 3 for r in range(12)]),)
        scores = score_game(
            _embeddings(12, 4, seed=0),
            scoring_set(
                12,
                decks=[[1, 2, 3], [4, 5, 6, 7]],
                labels=labels,
                rows=scoring_rows(12, train_tier=[1, 2, 4, 5]),
            ),
        ).host_scalars()
        assert set(scores) == game_scalar_names(["class"])

    def test_deck_auc_is_the_mean_of_the_per_deck_values(self) -> None:
        embeddings = _embeddings(10, 3, seed=1)
        decks = [[1, 2, 3], [4, 5]]
        scored = score_game(embeddings, scoring_set(10, decks=decks))
        unit = embeddings / embeddings.norm(dim=1, keepdim=True)
        per_deck = deck_aucs(
            unit, scoring_decks(decks), scoring_rows(10), DeckAucView.ALL
        )
        assert scored.host_scalars()["deck_auc.all"] == pytest.approx(
            per_deck.mean().item()
        )
        assert torch.allclose(scored.per_deck[DeckAucView.ALL], per_deck)

    def test_no_decks_means_no_deck_scalars(self) -> None:
        scores = score_game(_embeddings(6, 3, seed=2), scoring_set(6)).host_scalars()
        assert not any(name.startswith("deck_auc") for name in scores)
        assert {"effective_rank", "mean_cosine"} <= set(scores)

    def test_scale_does_not_change_the_scores(self) -> None:
        embeddings = _embeddings(10, 3, seed=3)
        scoring = scoring_set(10, decks=[[1, 2, 3]])
        once = score_game(embeddings, scoring).host_scalars()
        scaled = score_game(embeddings * 7.0, scoring).host_scalars()
        assert once == pytest.approx(scaled)

    def test_embeddings_of_another_row_count_are_refused(self) -> None:
        with pytest.raises(ValueError, match="rows"):
            score_game(_embeddings(5, 3, seed=4), scoring_set(6))


class TestHostScalars:
    def test_nan_scalars_are_left_out(self) -> None:
        scores = GameScores(
            GameId.MTG,
            {"a": torch.tensor(0.5), "b": torch.tensor(math.nan)},
            {},
        )
        assert scores.host_scalars() == {"a": 0.5}

    def test_no_scalars_reads_nothing(self) -> None:
        assert GameScores(GameId.MTG, {}, {}).host_scalars() == {}


class TestMacroMeans:
    def test_means_over_the_games_that_have_each_scalar(self) -> None:
        means = macro_means([{"a": 0.8, "b": 1.0}, {"a": 0.6}])
        assert means == pytest.approx({"mean.a": 0.7, "mean.b": 1.0})


class TestScalarNames:
    def test_label_names_follow_the_groupings(self) -> None:
        names = game_scalar_names(["class", "rarity"])
        assert "label.rarity.majority" in names
        assert "deck_auc.played" in names
        assert "label.cost.majority" not in names
