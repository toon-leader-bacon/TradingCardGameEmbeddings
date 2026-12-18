"""Tests for the shared percentile bootstrap."""

from uuid import uuid4

import numpy as np
import pytest

from src.evaluation.bootstrap_intervals import (
    bootstrap_interval,
    bootstrap_means,
    percentile_interval,
)
from src.evaluation.intrinsic.deck_retrieval.deck_auc_summary import (
    summarize_deck_scores,
)
from src.evaluation.intrinsic.deck_retrieval.deck_score import DeckScore
from src.schema.game_id import GameId


def test_matches_the_deck_summary_s_per_game_interval() -> None:
    aucs = [0.6, 0.9, 0.7, 0.8]
    scores = [
        DeckScore(uuid4(), GameId.MTG, np.array([v, v]), np.array([True, True]))
        for v in aucs
    ]
    summary = summarize_deck_scores(scores, 300, np.random.SeedSequence(5))

    interval = bootstrap_interval(
        np.array(aucs), 300, np.random.default_rng(np.random.SeedSequence(5))
    )

    assert interval == (summary["deck_auc.mtg_lo95"], summary["deck_auc.mtg_hi95"])


def test_one_value_is_a_point() -> None:
    assert bootstrap_interval(np.array([0.7]), 50, np.random.default_rng(0)) == (
        0.7,
        0.7,
    )


def test_means_resample_the_values() -> None:
    means = bootstrap_means(np.array([0.0, 1.0]), 400, np.random.default_rng(1))
    assert means.shape == (400,)
    assert set(np.unique(means)) <= {0.0, 0.5, 1.0}


def test_percentiles_bound_the_middle_95() -> None:
    assert percentile_interval(np.linspace(0.0, 1.0, 401)) == pytest.approx(
        (0.025, 0.975)
    )


@pytest.mark.parametrize(("values", "draws"), [([], 10), ([0.5], 0)])
def test_no_value_or_no_draw_is_refused(values: list, draws: int) -> None:
    with pytest.raises(ValueError, match="draws"):
        bootstrap_interval(np.array(values), draws, np.random.default_rng(0))
