"""Tests for FrozenChunkEncoder."""

import pytest
import torch

from src.encoder_model.chunked.frozen_chunk_encoder import (
    CHUNK_VECTOR_DTYPE,
    FrozenChunkEncoder,
)
from src.encoder_model.feature_cache.cut_point import TokenCutPoint
from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.encoder_model.feature_cache.frozen_stage_fingerprint import (
    FrozenStageFingerprint,
)
from src.encoder_model.feature_cache.frozen_feature_cache import FrozenFeatureCache
from src.encoder_model.feature_cache.tiered_feature_store import TieredFeatureStore
from src.encoder_model.enrichment.token_enrichment import TokenEnrichment
from src.encoder_model.pooling.mean_pooling import MeanPooling
from src.encoder_model.text_encoder import TokenEncoding
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.encoder_model.feature_cache.cache_fakes import (
    PINNED_SOURCE,
    fingerprint,
    vram_slab,
)
from tests.encoder_model.fakes import HIDDEN, FakeTextEncoder

_TEXTS = ['"cost":1', '"name":"Bolt"', '"cost":1']


class TestEncode:
    def test_one_fp16_row_per_text_in_order(self) -> None:
        vectors = frozen_encoder().encode(_TEXTS, CPU)

        assert vectors.shape == (3, HIDDEN)
        assert vectors.dtype == CHUNK_VECTOR_DTYPE
        assert torch.equal(vectors[0], vectors[2])
        assert not torch.equal(vectors[0], vectors[1])

    def test_cached_and_uncached_give_the_same_vectors(self) -> None:
        cached = frozen_encoder(with_cache=True)

        first = cached.encode(_TEXTS, CPU)
        hits = cached.encode(_TEXTS, CPU)
        uncached = frozen_encoder().encode(_TEXTS, CPU)

        assert torch.equal(first, uncached)
        assert torch.equal(hits, uncached)

    def test_fp32_compute_holds_inside_an_outer_autocast(self) -> None:
        encoder = frozen_encoder(with_cache=True)
        outside = encoder.encode(_TEXTS, CPU)

        with torch.autocast("cpu", dtype=torch.bfloat16):
            inside = encoder.encode(_TEXTS, CPU)

        assert torch.equal(inside, outside)

    def test_blocks_give_the_same_rows_as_one_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.encoder_model.chunked import frozen_chunk_encoder as module

        whole = frozen_encoder().encode(_TEXTS, CPU)
        monkeypatch.setattr(module, "_ENCODE_BLOCK_TEXTS", 1)

        assert torch.equal(frozen_encoder().encode(_TEXTS, CPU), whole)

    def test_no_texts_give_an_empty_table(self) -> None:
        assert frozen_encoder().encode([], CPU).shape == (0, HIDDEN)

    def test_cacheable_flags_must_match_the_texts(self) -> None:
        with pytest.raises(ValueError, match="2 flags for 3 texts"):
            frozen_encoder(with_cache=True).encode(_TEXTS, CPU, cacheable=[True, False])

    def test_an_uncacheable_text_is_not_stored(self) -> None:
        stages = fingerprint(HIDDEN, FeatureStorageDtype.FP16, "fp32", source=None)
        cache = FrozenFeatureCache(
            TieredFeatureStore([vram_slab(10, FeatureStorageDtype.FP16)]), stages, False
        )
        encoder = FrozenChunkEncoder(
            FakeTextEncoder(), None, MeanPooling(HIDDEN), stages, cache
        )

        encoder.encode(["a", "b"], CPU, cacheable=[False, True])

        assert cache.stats().uncacheable == 1
        assert cache.stats().admitted == 1


class TestDevices:
    def test_stages_run_where_they_are_and_the_result_goes_to_the_caller(self) -> None:
        encoder = frozen_encoder()

        on_cpu = encoder.encode(_TEXTS, CPU)
        on_meta = encoder.encode(_TEXTS, torch.device("meta"))

        assert encoder.stage_device == CPU
        assert on_meta.device.type == "meta"
        assert on_meta.shape == on_cpu.shape

    def test_an_fp16_compute_fingerprint_holds_inside_another_autocast(self) -> None:
        stages = fingerprint(HIDDEN, FeatureStorageDtype.FP16, "fp16", source=None)
        cache = FrozenFeatureCache(
            TieredFeatureStore([vram_slab(10, FeatureStorageDtype.FP16)]), stages, False
        )
        encoder = FrozenChunkEncoder(
            FakeTextEncoder(), None, MeanPooling(HIDDEN), stages, cache
        )
        uncached = FrozenChunkEncoder(
            FakeTextEncoder(), None, MeanPooling(HIDDEN), stages, None
        )

        with torch.autocast("cpu", dtype=torch.bfloat16):
            inside = encoder.encode(_TEXTS, CPU)
        outside = uncached.encode(_TEXTS, CPU)

        assert torch.equal(inside, outside)


class _Identity(TokenEnrichment):
    """An enrichment that changes nothing."""

    def __init__(self) -> None:
        super().__init__(input_dim=HIDDEN, output_dim=HIDDEN)

    def forward(self, encoding: TokenEncoding) -> TokenEncoding:
        return encoding


class TestRefuses:
    def _parts(self, stages: FrozenStageFingerprint) -> FrozenChunkEncoder:
        return FrozenChunkEncoder(
            FakeTextEncoder(), None, MeanPooling(HIDDEN), stages, None
        )

    def test_a_token_cut(self) -> None:
        stages = FrozenStageFingerprint(
            None,
            "none",
            "none",
            "fp32",
            HIDDEN,
            FeatureStorageDtype.FP16,
            TokenCutPoint(None),
        )
        with pytest.raises(ValueError, match="pooled cut"):
            self._parts(stages)

    @pytest.mark.parametrize(
        "storage", [FeatureStorageDtype.BF16, FeatureStorageDtype.FP32]
    )
    def test_storage_other_than_fp16(self, storage: FeatureStorageDtype) -> None:
        with pytest.raises(ValueError, match="use fp16"):
            self._parts(fingerprint(HIDDEN, storage, "fp32", source=None))

    def test_an_enrichment_the_fingerprint_does_not_name(self) -> None:
        stages = fingerprint(HIDDEN, FeatureStorageDtype.FP16, "fp32", source=None)
        with pytest.raises(ValueError, match="enrichment is present"):
            FrozenChunkEncoder(
                FakeTextEncoder(), _Identity(), MeanPooling(HIDDEN), stages, None
            )

    def test_a_cache_for_another_fingerprint(self) -> None:
        stages = fingerprint(HIDDEN, FeatureStorageDtype.FP16, "fp32", source=None)
        other = fingerprint(HIDDEN, FeatureStorageDtype.FP16, "fp16", source=None)
        cache = FrozenFeatureCache(
            TieredFeatureStore([vram_slab(10, FeatureStorageDtype.FP16)]), other, False
        )
        with pytest.raises(ValueError, match="another fingerprint"):
            FrozenChunkEncoder(
                FakeTextEncoder(), None, MeanPooling(HIDDEN), stages, cache
            )

    def test_another_source(self) -> None:
        with pytest.raises(ValueError, match="source"):
            self._parts(
                fingerprint(HIDDEN, FeatureStorageDtype.FP16, "fp32", PINNED_SOURCE)
            )

    def test_a_missing_enrichment(self) -> None:
        stages = FrozenStageFingerprint(
            None, "abc123sha", "mean", "fp32", HIDDEN, FeatureStorageDtype.FP16
        )
        with pytest.raises(ValueError, match="enrichment is absent"):
            self._parts(stages)

    def test_another_width(self) -> None:
        with pytest.raises(ValueError, match="width"):
            self._parts(
                fingerprint(HIDDEN + 1, FeatureStorageDtype.FP16, "fp32", source=None)
            )

    def test_a_trainable_stage(self) -> None:
        text_encoder = FakeTextEncoder()
        text_encoder.extra = torch.nn.Parameter(torch.zeros(1))
        stages = fingerprint(HIDDEN, FeatureStorageDtype.FP16, "fp32", source=None)
        with pytest.raises(ValueError):
            FrozenChunkEncoder(text_encoder, None, MeanPooling(HIDDEN), stages, None)


class _WeightedEncoder(FakeTextEncoder):
    """FakeTextEncoder holding a frozen parameter and a buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(3, 4), requires_grad=False)
        self.register_buffer("scale", torch.zeros(5, dtype=torch.float16))


def test_stage_bytes_count_every_frozen_parameter_and_buffer() -> None:
    stages = fingerprint(HIDDEN, FeatureStorageDtype.FP16, "fp32", source=None)
    encoder = FrozenChunkEncoder(
        _WeightedEncoder(), None, MeanPooling(HIDDEN), stages, None
    )

    assert encoder.stage_bytes == 3 * 4 * 4 + 5 * 2
    assert frozen_encoder().stage_bytes == 0
