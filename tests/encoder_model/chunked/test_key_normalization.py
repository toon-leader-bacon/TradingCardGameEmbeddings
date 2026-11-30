"""Tests for KeyStatistics and KeyNormalization."""

import dataclasses

import pytest
import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.key_normalization import KeyNormalization
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.chunked.key_statistics import UnseenKeyPolicy
from src.schema.game_id import GameId
from tests.encoder_model.chunked.chunk_fakes import chunk_snapshot_stamp, statistics
from tests.encoder_model.fakes import HIDDEN

_COST = (GameId.MTG, "cost")
_NAME = (GameId.MTG, "name")
_HELD_OUT = (GameId.GUNDAM, "cost")


def _filled(value: float) -> torch.Tensor:
    return torch.full((HIDDEN,), float(value), dtype=torch.float32)


class TestKeyStatistics:
    def test_scales_must_name_the_same_keys(self) -> None:
        with pytest.raises(ValueError, match="other keys"):
            statistics({_COST: _filled(1)}, per_key_scales={_NAME: _filled(1)})

    def test_a_zero_scale_is_refused(self) -> None:
        with pytest.raises(ValueError, match="finite and > 0"):
            statistics({_COST: _filled(1)}, per_key_scales={_COST: _filled(0)})

    def test_a_wrong_width_is_refused(self) -> None:
        with pytest.raises(ValueError, match="want float32"):
            statistics({_COST: torch.zeros(HIDDEN + 1)})

    def test_the_stamp_is_hashable(self) -> None:
        stats = statistics({_COST: _filled(1)})
        assert hash(stats.stamp) == hash(stats.stamp)

    def test_a_key_named_scale_keeps_a_negative_mean(self) -> None:
        stats = statistics({(GameId.MTG, "scale"): _filled(-3)})
        assert torch.equal(stats.means[(GameId.MTG, "scale")], _filled(-3))

    def test_a_bad_global_scale_is_refused(self) -> None:
        with pytest.raises(ValueError, match="global scale"):
            statistics(
                {_COST: _filled(1)},
                per_key_scales={_COST: _filled(1)},
                global_scale=_filled(float("inf")),
            )

    @pytest.mark.parametrize(
        "vector",
        [torch.zeros(HIDDEN, dtype=torch.float64), torch.zeros(HIDDEN, device="meta")],
    )
    def test_a_non_cpu_float32_vector_is_refused(self, vector: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="want float32"):
            statistics({_COST: vector})

    def test_stamp_snapshots_must_be_one_per_game_in_order(self) -> None:
        stamp = statistics({}).stamp
        repeated = stamp.chunk_snapshots * 2
        with pytest.raises(ValueError, match="one per game"):
            dataclasses.replace(stamp, chunk_snapshots=repeated)
        unsorted = (
            (GameId.POKEMON, chunk_snapshot_stamp()),
            (GameId.MTG, chunk_snapshot_stamp()),
        )
        with pytest.raises(ValueError, match="game order"):
            dataclasses.replace(stamp, chunk_snapshots=unsorted)


class TestFromStatistics:
    _REGISTRY = KeyRegistry([_COST, _NAME, _HELD_OUT])

    def test_fitted_keys_take_their_statistics(self) -> None:
        stats = statistics(
            {_COST: _filled(1), _NAME: _filled(2)},
            per_key_scales={_COST: _filled(4), _NAME: _filled(5)},
        )
        normalization = KeyNormalization.from_statistics(
            stats, self._REGISTRY, UnseenKeyPolicy.GLOBAL_FALLBACK
        )

        assert torch.equal(normalization.centres[1], _filled(1))
        assert torch.equal(normalization.scales[2], _filled(5))
        assert normalization.key_count == len(self._REGISTRY)

    def test_global_fallback_covers_no_key_and_unfitted_keys(self) -> None:
        stats = statistics(
            {_COST: _filled(1)},
            per_key_scales={_COST: _filled(4)},
            global_mean=_filled(7),
            global_scale=_filled(3),
        )
        normalization = KeyNormalization.from_statistics(
            stats, self._REGISTRY, UnseenKeyPolicy.GLOBAL_FALLBACK
        )

        for key_id in (KeyRegistry.NO_KEY, 2, 3):
            assert torch.equal(normalization.centres[key_id], _filled(7))
            assert torch.equal(normalization.scales[key_id], _filled(3))

    def test_global_fallback_without_scales_scales_by_one(self) -> None:
        stats = statistics(
            {_COST: _filled(1)}, global_mean=_filled(7), global_scale=_filled(3)
        )
        normalization = KeyNormalization.from_statistics(
            stats, self._REGISTRY, UnseenKeyPolicy.GLOBAL_FALLBACK
        )

        assert torch.equal(normalization.scales, torch.ones(4, HIDDEN))

    def test_raw_leaves_unfitted_keys_alone(self) -> None:
        stats = statistics({_COST: _filled(1)}, global_mean=_filled(7))
        normalization = KeyNormalization.from_statistics(
            stats, self._REGISTRY, UnseenKeyPolicy.RAW
        )

        assert torch.equal(normalization.centres[3], torch.zeros(HIDDEN))
        assert torch.equal(normalization.centres[0], torch.zeros(HIDDEN))
        assert torch.equal(normalization.centres[1], _filled(1))


class TestForward:
    def test_each_chunk_is_normalized_by_its_key(self) -> None:
        normalization = KeyNormalization(
            torch.stack([_filled(0), _filled(1), _filled(2)]),
            torch.stack([_filled(1), _filled(2), _filled(4)]),
        )
        vectors = torch.stack([_filled(3), _filled(6)]).unsqueeze(0)  # 1 card, 2 chunks
        batch = ChunkBatch(
            vectors, torch.ones(1, 2), torch.tensor([[1, 2]], dtype=torch.int32)
        )

        normalized = normalization(batch)

        assert torch.equal(normalized.vectors[0, 0], _filled(1))  # (3 - 1) / 2
        assert torch.equal(normalized.vectors[0, 1], _filled(1))  # (6 - 2) / 4
        assert normalized.weights is batch.weights

    def test_another_width_is_refused(self) -> None:
        normalization = KeyNormalization(torch.zeros(2, HIDDEN), torch.ones(2, HIDDEN))
        batch = ChunkBatch(
            torch.zeros(1, 1, HIDDEN + 1),
            torch.ones(1, 1),
            torch.zeros(1, 1, dtype=torch.int32),
        )
        with pytest.raises(ValueError, match="wide"):
            normalization(batch)

    def test_buffers_are_state_not_parameters(self) -> None:
        normalization = KeyNormalization(torch.zeros(2, HIDDEN), torch.ones(2, HIDDEN))

        assert list(normalization.parameters()) == []
        assert set(normalization.state_dict()) == {"centres", "scales"}
