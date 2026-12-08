"""Tests for round scoring, game scoring sets and checkpoint selection."""

import dataclasses
import logging
from pathlib import Path
from typing import Mapping

import numpy as np
import pytest
import torch

from src.dojos.file_managers.deck_split_index import DeckSplitIndex
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec
from src.evaluation.device_scoring.game_scores import SelectionScalar
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import SPLIT_ORDER, Split
from src.training.recording.reports import RoundReport, SplitLoss
from src.training.resident.checkpoint_selection import (
    DIET_LOSS,
    DietLossSelection,
    ScalarSelection,
    SelectionEntry,
    selection_of,
)
from src.training.resident.game_scoring import (
    GameDecks,
    LabelSource,
    scoring_set_of,
)
from src.training.resident.round_scoring import GameEmbeddingScorer, RoundScoring
from src.utils.chunk_inputs.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from tests.evaluation.device_scoring.scoring_fixtures import (
    card_snapshot,
    deck_snapshot_of,
)
from tests.training.resident.resident_fakes import chunked_model, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import two_games

ALL_TRAIN = HoldoutSpec(0, (1, 0, 0), frozenset(), (1, 0, 0))
SPEC = EvaluationDeckSpec(count=8, seed=0, min_cards=2)


def _decks(
    cards, decks: list[list[int]], splits: list[Split], holdout: HoldoutSpec
) -> GameDecks:
    snapshot = deck_snapshot_of(cards, decks)
    codes = np.array([SPLIT_ORDER.index(split) for split in splits], dtype=np.uint8)
    key = holdout.deck_split_key(cards.source_game)
    return GameDecks(snapshot, DeckSplitIndex(key, snapshot.stamp, codes))


class TestScoringSets:
    def test_rows_decks_and_played(self) -> None:
        cards = card_snapshot(6)
        decks = _decks(
            cards,
            [[1, 2, 3], [3, 4, 5], [5, 6]],
            [Split.TRAIN, Split.VALIDATION, Split.VALIDATION],
            ALL_TRAIN,
        )

        scoring_set = scoring_set_of(cards, ALL_TRAIN, decks, (), SPEC)

        assert scoring_set.rows.negative_pool.tolist() == [False] + [True] * 6
        assert scoring_set.rows.played.tolist() == [
            False,
            True,
            True,
            True,
            False,
            False,
            False,
        ]
        assert scoring_set.decks is not None and scoring_set.decks.deck_count == 2
        assert scoring_set.rows.key.row_count == cards.card_count

    def test_no_decks_scores_without_deck_auc(self) -> None:
        scoring_set = scoring_set_of(card_snapshot(4), ALL_TRAIN, None, (), SPEC)
        assert scoring_set.decks is None

    def test_decks_split_under_another_holdout_are_refused(self) -> None:
        cards = card_snapshot(4)
        other = HoldoutSpec(9, (1, 0, 0), frozenset(), (1, 0, 0))
        decks = _decks(cards, [[1, 2]], [Split.TRAIN], other)
        with pytest.raises(ValueError, match="another holdout"):
            scoring_set_of(cards, ALL_TRAIN, decks, (), SPEC)

    def test_a_split_index_of_another_snapshot_is_refused(self) -> None:
        cards = card_snapshot(4)
        decks = _decks(cards, [[1, 2]], [Split.TRAIN], ALL_TRAIN)
        stamp = dataclasses.replace(decks.snapshot.stamp, deck_box_version="box v2")
        index = DeckSplitIndex(
            decks.split_index.deck_split_key, stamp, np.zeros(1, np.uint8)
        )
        with pytest.raises(ValueError, match="another deck snapshot"):
            GameDecks(decks.snapshot, index)

    def test_a_label_source_of_another_game_is_refused(self) -> None:
        source = LabelSource(GameId.GWENT, "faction", (Path("x.parquet"),))
        with pytest.raises(ValueError, match="gwent's"):
            scoring_set_of(card_snapshot(4), ALL_TRAIN, None, (source,), SPEC)

    def test_a_label_source_needs_a_parquet(self) -> None:
        with pytest.raises(ValueError, match="names no parquet"):
            LabelSource(GameId.MTG, "color", ())


def _report() -> RoundReport:
    return RoundReport("p", 0, 1, 0.0, {"decks": SplitLoss(1.0, 2.0)}, {}, frozenset())


class TestSelection:
    def test_diet_loss_takes_the_first_scored_round(self) -> None:
        assert DietLossSelection().is_new_best(
            SelectionEntry(_report(), {}), None, ("decks",)
        )

    def test_a_scalar_selection_prefers_higher(self) -> None:
        selection = ScalarSelection(SelectionScalar(None, "deck_auc.all"))
        low = SelectionEntry(_report(), {"mean.deck_auc.all": 0.6})
        high = SelectionEntry(_report(), {"mean.deck_auc.all": 0.7})

        assert selection.is_new_best(low, None, ())
        assert selection.is_new_best(high, low, ())
        assert not selection.is_new_best(low, high, ())

    def test_a_round_without_the_scalar_is_never_best(self) -> None:
        selection = ScalarSelection(SelectionScalar(None, "deck_auc.all"))
        missing = SelectionEntry(_report(), {"mean.effective_rank": 9.0})
        nan = SelectionEntry(_report(), {"mean.deck_auc.all": float("nan")})
        scored = SelectionEntry(_report(), {"mean.deck_auc.all": 0.5})

        assert not selection.is_new_best(missing, None, ())
        assert not selection.is_new_best(nan, None, ())
        assert selection.is_new_best(scored, nan, ())

    def test_names_parse_once(self) -> None:
        assert selection_of(DIET_LOSS, (), ()).scalar is None
        assert selection_of("mean.deck_auc.all", (), ()).scalar == "mean.deck_auc.all"
        game = selection_of("mtg.label.color.nearest_centroid", {GameId.MTG}, {"color"})
        assert game.name == "mtg.label.color.nearest_centroid"

    @pytest.mark.parametrize(
        "name",
        [
            "mean.mean_cosine",
            "gwent.deck_auc.all",
            "deck_auc.all",
            "mean.label.x.majority",
        ],
    )
    def test_unselectable_names_are_refused(self, name: str) -> None:
        with pytest.raises(ValueError, match="selection"):
            selection_of(name, {GameId.MTG}, {"x"})


class _Fixed:
    """A fake scorer giving fixed scalars (or raising)."""

    def __init__(self, scalars: Mapping[str, float], fails: bool = False) -> None:
        self._scalars = dict(scalars)
        self._fails = fails
        self.saw_training: bool | None = None

    @property
    def scalar_names(self) -> frozenset[str]:
        return frozenset(self._scalars)

    def scalars(self, model: ChunkedCardModel) -> Mapping[str, float]:
        self.saw_training = model.training
        if self._fails:
            raise RuntimeError("scorer broke")
        return self._scalars


class TestRoundScoring:
    def test_scorers_run_in_eval_mode_and_merge(self, tmp_path: Path) -> None:
        model = chunked_model(_tables(tmp_path))
        model.train()
        first, second = _Fixed({"a": 1.0}), _Fixed({"b": 2.0})

        scores = RoundScoring([first, second]).scores(model)

        assert scores == {"a": 1.0, "b": 2.0}
        assert first.saw_training is False and model.training

    def test_a_failed_scorer_is_left_out(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        model = chunked_model(_tables(tmp_path))
        with caplog.at_level(logging.ERROR):
            scores = RoundScoring(
                [_Fixed({"a": 1.0}, fails=True), _Fixed({"b": 2.0})]
            ).scores(model)
        assert scores == {"b": 2.0}
        assert "failed" in caplog.text

    def test_shared_names_are_refused(self) -> None:
        with pytest.raises(ValueError, match="both give"):
            RoundScoring([_Fixed({"a": 1.0}), _Fixed({"a": 2.0})])

    def test_no_scorer_is_disabled(self) -> None:
        assert not RoundScoring().enabled


def _tables(root: Path) -> ChunkTables:
    files = two_games(root)
    return ChunkTables.build(
        {game: f.chunk_snapshot for game, f in files.items()},
        frozen_encoder(),
        torch.device("cpu"),
    )


class TestGameEmbeddingScorer:
    def test_games_are_scored_and_averaged(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = ChunkTables.build(
            {game: f.chunk_snapshot for game, f in files.items()},
            frozen_encoder(),
            torch.device("cpu"),
        )
        sets = [
            scoring_set_of(files[game].card_snapshot, ALL_TRAIN, None, (), SPEC)
            for game in (GameId.GUNDAM, GameId.MTG)
        ]
        scorer = GameEmbeddingScorer(CardAssembler(tables, 0), sets, embed_rows=5)

        scores = RoundScoring([scorer]).scores(chunked_model(tables))

        assert {
            "mtg.effective_rank",
            "gundam.effective_rank",
            "mean.effective_rank",
        } <= set(scores)
        assert set(scores) <= scorer.scalar_names
        assert "mean.deck_auc.all" in scorer.scalar_names

    def test_a_game_outside_x_is_refused(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = ChunkTables.build(
            {GameId.MTG: files[GameId.MTG].chunk_snapshot},
            frozen_encoder(),
            torch.device("cpu"),
        )
        gundam = scoring_set_of(
            files[GameId.GUNDAM].card_snapshot, ALL_TRAIN, None, (), SPEC
        )
        with pytest.raises(ValueError, match="not in the run's X"):
            GameEmbeddingScorer(CardAssembler(tables, 0), [gundam])

    def test_a_set_of_another_row_count_is_refused(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = ChunkTables.build(
            {GameId.MTG: files[GameId.MTG].chunk_snapshot},
            frozen_encoder(),
            torch.device("cpu"),
        )
        wrong = scoring_set_of(card_snapshot(3), ALL_TRAIN, None, (), SPEC)
        with pytest.raises(ValueError, match="rows"):
            GameEmbeddingScorer(CardAssembler(tables, 0), [wrong])
