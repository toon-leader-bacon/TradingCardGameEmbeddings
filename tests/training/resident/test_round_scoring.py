"""Tests for round scoring, game scoring sets and checkpoint selection."""

import dataclasses
import logging
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.dojos.file_managers.deck_split_index import DeckSplitIndex
from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec
from src.evaluation.device_scoring.game_scores import (
    SelectionScalar,
    score_game,
    score_game_work_bytes,
)
from src.schema.game_id import GameId
from src.schema.holdout import CardTier, HoldoutSpec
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
    label_column_of,
    scoring_set_of,
)
from src.data_refinement.card_chunking.frontier_depth import FIELD_DEPTH
from src.training.resident.canonical_reading import CanonicalCardReader
from src.training.resident.round_scoring import GameEmbeddingScorer, RoundScoring
from src.training.resident.run_assembly import _require_scoring_fits
from src.utils.chunk_mods.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from tests.evaluation.device_scoring.scoring_fixtures import (
    card_snapshot,
    deck_snapshot_of,
)
from tests.training.resident.resident_fakes import chunked_model, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import two_games

ALL_TRAIN = HoldoutSpec(0, (1, 0, 0), frozenset(), (1, 0, 0))
TIERED = HoldoutSpec(0, (1, 1, 1), frozenset(), (1, 0, 0))
MTG_VALIDATION = HoldoutSpec(
    0, (1, 0, 0), frozenset({GameId.MTG}), (1, 0, 0), frozenset({GameId.MTG})
)
MTG_TEST = HoldoutSpec(0, (1, 0, 0), frozenset({GameId.MTG}), (1, 0, 0))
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

    def test_test_tier_rows_are_never_scored(self) -> None:
        cards = card_snapshot(40)
        test = cards.tier_mask(TIERED, frozenset({CardTier.TEST}))
        assert test.any()
        decks = _decks(
            cards,
            [list(range(1, 21)), list(range(21, 41))],
            [Split.VALIDATION, Split.VALIDATION],
            TIERED,
        )

        scoring_set = scoring_set_of(cards, TIERED, decks, (), SPEC)

        test_rows = torch.from_numpy(test)
        assert not (scoring_set.rows.negative_pool & test_rows).any()
        assert not (scoring_set.population & test_rows).any()
        assert scoring_set.decks is not None
        assert not test_rows[scoring_set.decks.members].any()
        assert not test_rows[scoring_set.scored_rows].any()
        visible = int(scoring_set.rows.negative_pool.sum())
        assert scoring_set.scored_rows.numel() == visible

    def test_scored_rows_are_every_row_a_metric_reads(self) -> None:
        cards = card_snapshot(6)
        decks = _decks(cards, [[3, 4], [5, 6]], [Split.VALIDATION] * 2, ALL_TRAIN)
        full = scoring_set_of(cards, ALL_TRAIN, decks, (), SPEC)
        assert full.decks is not None
        only = torch.zeros(7, dtype=torch.bool)

        # Pool {1, 2}, population {2}; the decks' members lie outside both
        pool, population = only.clone(), only.clone()
        pool[[1, 2]] = True
        population[2] = True
        scoring_set = dataclasses.replace(
            full,
            rows=dataclasses.replace(full.rows, negative_pool=pool),
            population=population,
        )

        assert scoring_set.scored_rows.tolist() == [1, 2, 3, 4, 5, 6]

    def test_a_validation_held_out_game_is_scored_whole(self) -> None:
        cards = card_snapshot(6)
        decks = _decks(
            cards,
            [[1, 2, 3], [4, 5, 6]],
            [Split.VALIDATION, Split.VALIDATION],
            MTG_VALIDATION,
        )

        scoring_set = scoring_set_of(cards, MTG_VALIDATION, decks, (), SPEC)

        assert scoring_set.rows.negative_pool[1:].all()
        assert not scoring_set.rows.train_tier.any()
        assert not scoring_set.rows.played.any()
        assert scoring_set.decks is not None and scoring_set.decks.deck_count == 2

    def test_test_scores_every_tier_and_the_test_decks(self) -> None:
        cards = card_snapshot(40)
        test = torch.from_numpy(cards.tier_mask(TIERED, frozenset({CardTier.TEST})))
        decks = _decks(
            cards,
            [list(range(1, 21)), list(range(21, 41)), [1, 2, 3]],
            [Split.TEST, Split.TEST, Split.VALIDATION],
            TIERED,
        )

        scoring_set = scoring_set_of(cards, TIERED, decks, (), SPEC, Split.TEST)

        assert scoring_set.rows.negative_pool[1:].all()
        assert (scoring_set.population & test).any()
        assert scoring_set.decks is not None and scoring_set.decks.deck_count == 2

    def test_a_test_held_out_game_is_scored_whole_on_test(self) -> None:
        cards = card_snapshot(6)
        decks = _decks(cards, [[1, 2, 3], [4, 5, 6]], [Split.TEST] * 2, MTG_TEST)

        scoring_set = scoring_set_of(cards, MTG_TEST, decks, (), SPEC, Split.TEST)

        assert scoring_set.rows.negative_pool[1:].all()
        assert not scoring_set.rows.train_tier.any()
        assert scoring_set.decks is not None and scoring_set.decks.deck_count == 2

    @pytest.mark.parametrize(
        ("holdout", "split"),
        [
            (ALL_TRAIN, Split.TRAIN),
            (MTG_VALIDATION, Split.TEST),
            (MTG_TEST, Split.VALIDATION),
        ],
    )
    def test_a_split_the_game_is_never_scored_on_is_refused(
        self, holdout: HoldoutSpec, split: Split
    ) -> None:
        with pytest.raises(ValueError, match="never scored on"):
            scoring_set_of(card_snapshot(4), holdout, None, (), SPEC, split)


class TestScoredRowsOnly:
    def test_score_game_ignores_every_unscored_row(self) -> None:
        cards = card_snapshot(40)
        decks = _decks(
            cards,
            [list(range(1, 21)), list(range(21, 41))],
            [Split.VALIDATION, Split.VALIDATION],
            TIERED,
        )
        scoring_set = scoring_set_of(cards, TIERED, decks, (), SPEC)
        unscored = torch.ones(41, dtype=torch.bool)
        unscored[scoring_set.scored_rows] = False
        assert unscored.any()
        embeddings = torch.randn(41, 8, generator=torch.Generator().manual_seed(0))

        # Zero, NaN and random values in the unscored rows give one result
        fills = torch.Generator().manual_seed(1)
        results = []
        for fill in (0.0, float("nan"), None):
            table = embeddings.clone()
            table[unscored] = (
                torch.randn(int(unscored.sum()), 8, generator=fills)
                if fill is None
                else fill
            )
            results.append(score_game(table, scoring_set).host_scalars())

        assert results[0].keys() == results[1].keys() == results[2].keys()
        for name, value in results[0].items():
            for other in results[1:]:
                assert other[name] == value or (
                    math.isnan(value) and math.isnan(other[name])
                )


class TestLabelColumns:
    def test_codes_are_sorted_and_missing_cards_unlabelled(
        self, tmp_path: Path
    ) -> None:
        cards = card_snapshot(4)
        uuids = [str(uuid) for uuid in cards.card_uuids]
        path = tmp_path / "labels.parquet"
        pq.write_table(
            pa.table(
                {
                    "nocab_uuid": [uuids[1], uuids[2], uuids[3]],
                    "label": ["red", "blue", "red"],
                }
            ),
            path,
        )

        column = label_column_of(cards, LabelSource(GameId.MTG, "color", (path,)))

        assert column.names == ("blue", "red")
        assert column.codes.tolist() == [-1, 1, 0, 1, -1]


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
        assert selection_of(DIET_LOSS, {}).scalar is None
        assert selection_of("mean.deck_auc.all", {}).scalar == "mean.deck_auc.all"
        game = selection_of("mtg.label.color.nearest_centroid", {GameId.MTG: {"color"}})
        assert game.name == "mtg.label.color.nearest_centroid"

    def test_selections_compare_by_value(self) -> None:
        assert DietLossSelection() == DietLossSelection()
        assert selection_of("mean.effective_rank", {}) == selection_of(
            "mean.effective_rank", {}
        )

    @pytest.mark.parametrize(
        "name",
        [
            "mean.mean_cosine",
            "gwent.deck_auc.all",
            "deck_auc.all",
            "mean.label.x.majority",
            "mtg.label.y.nearest_centroid",
            "mean.",
        ],
    )
    def test_unselectable_names_are_refused(self, name: str) -> None:
        groupings = {GameId.MTG: {"x"}, GameId.GUNDAM: {"y"}}
        with pytest.raises(ValueError, match="selection"):
            selection_of(name, groupings)


class _Fixed:
    """A fake scorer giving fixed scalars (or raising)."""

    def __init__(
        self, scalars: Mapping[str, float], fails: bool = False, working: int = 0
    ) -> None:
        self._scalars = dict(scalars)
        self._fails = fails
        self._working = working
        self.saw_training: bool | None = None

    @property
    def scalar_names(self) -> frozenset[str]:
        return frozenset(self._scalars)

    @property
    def device_bytes(self) -> int:
        return 8

    def working_bytes(self, width: int) -> int:
        return self._working * width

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
        assert RoundScoring().device_bytes == 0

    def test_device_bytes_add_up(self) -> None:
        assert RoundScoring([_Fixed({"a": 1.0}), _Fixed({"b": 1.0})]).device_bytes == 16

    def test_working_bytes_are_the_largest_scorer_s(self) -> None:
        scoring = RoundScoring(
            [_Fixed({"a": 1.0}, working=3), _Fixed({"b": 1.0}, working=5)]
        )
        assert scoring.working_bytes(10) == 50
        assert RoundScoring().working_bytes(10) == 0

    def test_scoring_over_the_reserve_is_refused(self) -> None:
        scoring = RoundScoring([_Fixed({"a": 1.0}, working=2**20)])
        _require_scoring_fits(scoring, 4, 4 * 2**20)
        with pytest.raises(ValueError, match="activation_reserve_mib"):
            _require_scoring_fits(scoring, 5, 4 * 2**20)


def _tables(root: Path) -> ChunkTables:
    files = two_games(root)
    return ChunkTables.build(
        {game: f.chunk_snapshot for game, f in files.items()},
        frozen_encoder(),
        torch.device("cpu"),
    )


def _reader(root: Path, tables: ChunkTables) -> CanonicalCardReader:
    """A reader over tables' games at depth 1, 5 cards per model call."""
    files = two_games(root)
    snapshots = {game: files[game].chunk_snapshot for game in tables.games}
    return CanonicalCardReader(tables, snapshots, FIELD_DEPTH, 5)


class TestGameEmbeddingScorer:
    def test_games_are_scored_and_averaged(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = _tables(tmp_path)
        sets = [
            scoring_set_of(files[game].card_snapshot, ALL_TRAIN, None, (), SPEC)
            for game in (GameId.GUNDAM, GameId.MTG)
        ]
        scorer = GameEmbeddingScorer(_reader(tmp_path, tables), sets)

        scores = RoundScoring([scorer]).scores(chunked_model(tables))

        assert {
            "mtg.effective_rank",
            "gundam.effective_rank",
            "mean.effective_rank",
        } <= set(scores)
        assert set(scores) <= scorer.scalar_names
        assert "mean.deck_auc.all" not in scorer.scalar_names  # no decks
        assert scorer.device_bytes > 0

    def test_working_bytes_are_the_largest_game_s(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        reader = _reader(tmp_path, _tables(tmp_path))
        sets = [
            scoring_set_of(files[game].card_snapshot, ALL_TRAIN, None, (), SPEC)
            for game in (GameId.GUNDAM, GameId.MTG)
        ]
        alone = [GameEmbeddingScorer(reader, [one]).working_bytes(16) for one in sets]

        both = GameEmbeddingScorer(reader, sets).working_bytes(16)

        assert both == max(alone)
        for one, bytes_alone in zip(sets, alone):
            table = one.rows.row_count * 16 * 4
            assert bytes_alone >= table + score_game_work_bytes(one, 16)

    def test_only_scored_rows_are_embedded(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = _tables(tmp_path)
        cards = files[GameId.MTG].card_snapshot
        tiered = scoring_set_of(cards, TIERED, None, (), SPEC)
        whole = scoring_set_of(cards, MTG_TEST, None, (), SPEC, Split.TEST)
        model = chunked_model(tables)
        seen: list[int] = []
        model.register_forward_hook(lambda _m, _a, out: seen.append(out.shape[0]))

        # VALIDATION skips the TEST tier; a held-out game on TEST is whole
        for scoring_set in (tiered, whole):
            seen.clear()
            scorer = GameEmbeddingScorer(_reader(tmp_path, tables), [scoring_set])
            RoundScoring([scorer]).scores(model)
            # Blocks of 5 bay rows, as many as the scored rows need
            assert seen == [5] * math.ceil(scoring_set.scored_rows.numel() / 5)
        assert tiered.scored_rows.numel() < cards.card_count - 1
        assert whole.scored_rows.numel() == cards.card_count - 1

    def test_scores_match_embedding_every_row(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = _tables(tmp_path)
        cards = files[GameId.MTG].card_snapshot
        decks = _decks(
            cards,
            [list(range(1, 7)), list(range(7, 13))],
            [Split.VALIDATION, Split.VALIDATION],
            TIERED,
        )
        scoring_set = scoring_set_of(cards, TIERED, decks, (), SPEC)
        model = chunked_model(tables).eval()
        scorer = GameEmbeddingScorer(_reader(tmp_path, tables), [scoring_set])

        # The old path: every row, assembled directly, 5 per call
        assembler = CardAssembler(tables, 0)
        generator = torch.Generator()
        with torch.no_grad():
            blocks = [
                model(
                    assembler.assemble(GameId.MTG, rows, (), generator),
                    CardGroups.singletons(len(rows), torch.device("cpu")),
                ).float()
                for rows in torch.arange(cards.card_count).split(5)
            ]
            expected = score_game(torch.cat(blocks), scoring_set).host_scalars()
            scores = scorer.scalars(model)

        assert "deck_auc.all" in expected
        for name, value in expected.items():
            assert scores[f"mtg.{name}"] == pytest.approx(value, rel=1e-5, abs=1e-6)

    def test_a_set_with_no_scored_row_is_refused(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = _tables(tmp_path)
        full = scoring_set_of(
            files[GameId.MTG].card_snapshot, ALL_TRAIN, None, (), SPEC
        )
        none = torch.zeros_like(full.population)
        empty = dataclasses.replace(
            full,
            rows=dataclasses.replace(full.rows, negative_pool=none),
            population=none,
        )
        with pytest.raises(ValueError, match="scores no row"):
            GameEmbeddingScorer(_reader(tmp_path, tables), [empty])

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
            GameEmbeddingScorer(_reader(tmp_path, tables), [gundam])

    def test_a_set_of_another_snapshot_is_refused(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = ChunkTables.build(
            {GameId.MTG: files[GameId.MTG].chunk_snapshot},
            frozen_encoder(),
            torch.device("cpu"),
        )
        wrong = scoring_set_of(card_snapshot(3), ALL_TRAIN, None, (), SPEC)
        with pytest.raises(ValueError, match="another card snapshot"):
            GameEmbeddingScorer(_reader(tmp_path, tables), [wrong])
