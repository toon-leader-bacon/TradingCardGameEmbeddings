"""Tests for fit_key_statistics, statistics_stamp_of and
KeyStatisticsStamp.require_fits."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.schema.game_id import GameId
from src.schema.holdout import CardTier, HoldoutSpec
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.key_statistics_fit import (
    fit_key_statistics,
    statistics_stamp_of,
)
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import (
    GameFiles,
    game_files,
    two_games,
)

_HOLDOUT = HoldoutSpec(3, (8, 1, 1), frozenset({GameId.GUNDAM}))


def _setup(tmp_path: Path) -> tuple[dict[GameId, GameFiles], ChunkTables]:
    files = two_games(tmp_path)
    tables = ChunkTables.build(
        {g: f.chunk_snapshot for g, f in files.items()}, frozen_encoder(), CPU
    )
    return files, tables


def _card_snapshots(files: dict[GameId, GameFiles]):  # type: ignore[no-untyped-def]
    return {game: f.card_snapshot for game, f in files.items()}


def _train_vectors(
    files: dict[GameId, GameFiles], tables: ChunkTables, key: str
) -> torch.Tensor:
    """Every MTG TRAIN-tier card's chunk of key, as float64 rows."""
    snapshot = files[GameId.MTG].card_snapshot
    chunks = tables.chunks_of(GameId.MTG)
    key_id = tables.registry.id_of(GameId.MTG, key)
    rows = np.flatnonzero(snapshot.tier_mask(_HOLDOUT, frozenset({CardTier.TRAIN})))
    ids = chunks.card_chunks[torch.from_numpy(rows)].reshape(-1).long()
    ids = ids[chunks.chunk_key_ids[ids].long() == key_id]
    return chunks.table[ids].double()


class TestFit:
    def test_a_keys_mean_is_over_its_train_tier_cards(self, tmp_path: Path) -> None:
        files, tables = _setup(tmp_path)

        statistics = fit_key_statistics(tables, _card_snapshots(files), _HOLDOUT, None)

        expected = _train_vectors(files, tables, "rarity").mean(dim=0).float()
        assert torch.allclose(
            statistics.means[(GameId.MTG, "rarity")], expected, atol=1e-6
        )
        assert statistics.scales is None

    def test_held_out_games_are_neither_fitted_nor_stamped(
        self, tmp_path: Path
    ) -> None:
        files, tables = _setup(tmp_path)

        statistics = fit_key_statistics(tables, _card_snapshots(files), _HOLDOUT, None)

        assert all(game is GameId.MTG for game, _ in statistics.means)
        assert [game for game, _ in statistics.stamp.chunk_snapshots] == [GameId.MTG]
        assert statistics.stamp == statistics_stamp_of(tables, _HOLDOUT, [GameId.MTG])

    def test_scales_are_floored_deviations(self, tmp_path: Path) -> None:
        files, tables = _setup(tmp_path)

        statistics = fit_key_statistics(tables, _card_snapshots(files), _HOLDOUT, 0.05)

        assert statistics.scales is not None
        vectors = _train_vectors(files, tables, "cost")
        expected = vectors.std(dim=0, unbiased=False).clamp_min(0.05).float()
        assert torch.allclose(
            statistics.scales.per_key[(GameId.MTG, "cost")], expected, atol=1e-5
        )
        assert bool((statistics.scales.global_scale >= 0.05).all())

    def test_a_non_positive_floor_is_refused(self, tmp_path: Path) -> None:
        files, tables = _setup(tmp_path)
        with pytest.raises(ValueError, match="scale_floor"):
            fit_key_statistics(tables, _card_snapshots(files), _HOLDOUT, 0.0)

    def test_every_game_held_out_is_refused(self, tmp_path: Path) -> None:
        files, tables = _setup(tmp_path)
        all_out = HoldoutSpec(3, (8, 1, 1), frozenset({GameId.GUNDAM, GameId.MTG}))
        with pytest.raises(ValueError, match="held out"):
            fit_key_statistics(tables, _card_snapshots(files), all_out, None)

    def test_another_card_snapshot_is_refused(self, tmp_path: Path) -> None:
        files, tables = _setup(tmp_path)
        other = two_games(tmp_path / "other", id_salt="other")
        with pytest.raises(ValueError, match="not the one its X used"):
            fit_key_statistics(tables, _card_snapshots(other), _HOLDOUT, None)

    def test_a_missing_card_snapshot_is_refused(self, tmp_path: Path) -> None:
        _, tables = _setup(tmp_path)
        with pytest.raises(ValueError, match="no card snapshot for training game mtg"):
            fit_key_statistics(tables, {}, _HOLDOUT, None)


class TestRequireFits:
    def test_statistics_fit_their_own_run(self, tmp_path: Path) -> None:
        files, tables = _setup(tmp_path)
        statistics = fit_key_statistics(tables, _card_snapshots(files), _HOLDOUT, None)

        statistics.stamp.require_fits(
            statistics_stamp_of(tables, _HOLDOUT, tables.games)
        )

    def test_another_holdout_is_refused(self, tmp_path: Path) -> None:
        files, tables = _setup(tmp_path)
        statistics = fit_key_statistics(tables, _card_snapshots(files), _HOLDOUT, None)
        other = dataclasses.replace(_HOLDOUT, seed=4)

        with pytest.raises(ValueError, match="another holdout"):
            statistics.stamp.require_fits(
                statistics_stamp_of(tables, other, tables.games)
            )

    def test_a_run_lacking_a_fitted_game_is_refused(self, tmp_path: Path) -> None:
        files, tables = _setup(tmp_path)
        statistics = fit_key_statistics(tables, _card_snapshots(files), _HOLDOUT, None)

        with pytest.raises(ValueError, match="mtg, which the run lacks"):
            statistics.stamp.require_fits(
                statistics_stamp_of(tables, _HOLDOUT, [GameId.GUNDAM])
            )

    def test_a_rebuilt_snapshot_is_refused(self, tmp_path: Path) -> None:
        files, tables = _setup(tmp_path)
        statistics = fit_key_statistics(tables, _card_snapshots(files), _HOLDOUT, None)
        # Re-ingested: same contents, new cards, so a new binder version
        rebuilt = two_games(tmp_path / "rebuilt", id_salt="rebuilt")
        newer = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in rebuilt.items()}, frozen_encoder(), CPU
        )

        with pytest.raises(ValueError, match="another mtg chunk snapshot"):
            statistics.stamp.require_fits(
                statistics_stamp_of(newer, _HOLDOUT, newer.games)
            )


class TestGlobalMoments:
    def test_the_global_mean_is_over_every_train_tier_chunk(
        self, tmp_path: Path
    ) -> None:
        files, tables = _setup(tmp_path)

        statistics = fit_key_statistics(tables, _card_snapshots(files), _HOLDOUT, None)

        every_key = torch.cat(
            [_train_vectors(files, tables, key) for key in ("cost", "name", "rarity")]
        )
        assert torch.allclose(
            statistics.global_mean, every_key.mean(dim=0).float(), atol=1e-6
        )

    def test_whole_card_chunks_count_only_globally(self, tmp_path: Path) -> None:
        files = two_games(tmp_path, ChunkerKind.WHOLE_CARD)
        tables = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in files.items()}, frozen_encoder(), CPU
        )

        statistics = fit_key_statistics(tables, _card_snapshots(files), _HOLDOUT, 0.01)

        snapshot = files[GameId.MTG].card_snapshot
        chunks = tables.chunks_of(GameId.MTG)
        rows = np.flatnonzero(snapshot.tier_mask(_HOLDOUT, frozenset({CardTier.TRAIN})))
        vectors = chunks.table[
            chunks.card_chunks[torch.from_numpy(rows), 0].long()
        ].double()
        assert statistics.means == {}
        assert torch.allclose(
            statistics.global_mean, vectors.mean(dim=0).float(), atol=1e-6
        )
        assert statistics.scales is not None
        expected_scale = vectors.std(dim=0, unbiased=False).clamp_min(0.01).float()
        assert torch.allclose(statistics.scales.global_scale, expected_scale, atol=1e-5)

    def test_no_chunk_on_a_train_tier_card_is_refused(self, tmp_path: Path) -> None:
        empty = game_files(tmp_path, GameId.MTG, [{}, {}, {}])
        tables = ChunkTables.build(
            {GameId.MTG: empty.chunk_snapshot}, frozen_encoder(), CPU
        )
        holdout = HoldoutSpec(3, (1, 0, 0), frozenset())

        with pytest.raises(ValueError, match="no TRAIN-tier card holds a chunk"):
            fit_key_statistics(tables, {GameId.MTG: empty.card_snapshot}, holdout, None)


class TestForest:
    def test_a_tree_run_fits_its_deeper_keys(self, tmp_path: Path) -> None:
        # Every card holds a nested field, so deeper keys sit on TRAIN cards
        cards = [{"name": f"c{i}", "faces": {"front": f"f{i % 3}"}} for i in range(12)]
        files = {GameId.MTG: game_files(tmp_path, GameId.MTG, cards, ChunkerKind.TREE)}
        tables = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in files.items()}, frozen_encoder(), CPU
        )

        statistics = fit_key_statistics(tables, _card_snapshots(files), _HOLDOUT, None)

        # Each card's faces.front chunk, once per TRAIN card
        snapshot = files[GameId.MTG].card_snapshot
        chunks = tables.chunks_of(GameId.MTG)
        key_id = tables.registry.id_of(GameId.MTG, "faces.front")
        rows = np.flatnonzero(snapshot.tier_mask(_HOLDOUT, frozenset({CardTier.TRAIN})))
        ids = chunks.card_forest[torch.from_numpy(rows)].reshape(-1).long()
        ids = ids[chunks.chunk_key_ids[ids].long() == key_id]
        expected = chunks.table[ids].double().mean(dim=0).float()
        assert torch.allclose(statistics.means[(GameId.MTG, "faces.front")], expected)
