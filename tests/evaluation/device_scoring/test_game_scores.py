import math

import numpy as np
import pytest
import torch

from src.evaluation.device_scoring.deck_auc import DeckAucView, deck_aucs
from src.evaluation.device_scoring.game_scores import (
    GameScores,
    SelectionScalar,
    game_scalar_names,
    macro_means,
    scalar_names_of,
    score_game,
    score_game_work_bytes,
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


class TestScalarNamesOf:
    def test_a_full_set_can_give_every_name(self) -> None:
        full = scoring_set(
            12,
            decks=[[1, 2, 3], [4, 5, 6, 7]],
            labels=(label_column([r % 3 for r in range(12)]),),
            rows=scoring_rows(12, train_tier=[1, 2, 4, 5]),
        )
        assert scalar_names_of(full) == game_scalar_names(["class"])

    def test_a_set_names_only_what_its_rows_fill(self) -> None:
        held_out = scoring_set(
            6, decks=[[1, 2, 3]], rows=scoring_rows(6, train_tier=[], played=[])
        )
        all_train = scoring_set(6, decks=[[1, 2, 3]])

        assert scalar_names_of(held_out) == {
            "deck_auc.all",
            "deck_auc.heldout_anchor",
            "effective_rank",
            "mean_cosine",
        }
        assert "deck_auc.heldout_anchor" not in scalar_names_of(all_train)
        assert scalar_names_of(scoring_set(6)) == {"effective_rank", "mean_cosine"}

    def test_a_scored_set_gives_no_name_it_did_not_declare(self) -> None:
        held_out = scoring_set(
            8, decks=[[1, 2, 3], [4, 5]], rows=scoring_rows(8, train_tier=[], played=[])
        )
        scores = score_game(_embeddings(8, 3, seed=5), held_out).host_scalars()
        assert set(scores) <= scalar_names_of(held_out)


class TestSelectionScalar:
    def test_names_round_trip(self) -> None:
        for name in ("mean.deck_auc.all", "mtg.label.class.nearest_centroid"):
            assert SelectionScalar.parsed(name, {GameId.MTG}).name == name

    @pytest.mark.parametrize("name", ["deck_auc.all", "gwent.effective_rank", "mtg"])
    def test_an_unknown_prefix_is_refused(self, name: str) -> None:
        with pytest.raises(ValueError, match="neither"):
            SelectionScalar.parsed(name, {GameId.MTG})

    def test_value_in_reads_finite_values_only(self) -> None:
        scalar = SelectionScalar(GameId.MTG, "effective_rank")
        assert scalar.value_in({"mtg.effective_rank": 3.0}) == 3.0
        assert scalar.value_in({"mtg.effective_rank": math.nan}) is None
        assert scalar.value_in({}) is None


class TestScoreGameWorkBytes:
    def test_covers_the_unit_rows_and_their_making(self) -> None:
        width = 8
        assert score_game_work_bytes(scoring_set(50), width) >= 2 * 50 * width * 4

    def test_decks_and_labels_add_work(self) -> None:
        plain = scoring_set(50)
        decks = [list(range(start, start + 5)) for start in range(0, 50, 5)]
        labelled = scoring_set(
            50, decks, (label_column([code % 7 for code in range(50)]),)
        )
        assert score_game_work_bytes(labelled, 8) > score_game_work_bytes(plain, 8)

    def test_wider_floats_cost_more(self) -> None:
        one = scoring_set(50)
        assert score_game_work_bytes(one, 8, 8) > score_game_work_bytes(one, 8, 4)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    @pytest.mark.parametrize(
        ("count", "width", "deck_size"), [(3000, 64, 6), (120, 768, 60)]
    )
    def test_the_estimate_covers_the_measured_peak(
        self, count: int, width: int, deck_size: int
    ) -> None:
        decks = [
            list(range(start, start + deck_size))
            for start in range(0, count, deck_size)
        ]
        labels = (label_column([row % 40 for row in range(count)]),)
        device = torch.device("cuda")
        one = scoring_set(count, decks, labels).moved_to(device)
        embeddings = _embeddings(count, width, seed=3).float().to(device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)

        score_game(embeddings, one).host_scalars()

        peak = torch.cuda.max_memory_allocated(device) - before
        assert peak <= score_game_work_bytes(one, width)
