"""Tests for the resident model's specs and their builders."""

import dataclasses
from pathlib import Path
from typing import Callable

import pytest
import torch

from src.encoder_model.chunked.chunk_readers import MeanChunkReader, QueryChunkReader
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.encoder_model.chunked.context_stages import NoContext
from src.encoder_model.chunked.key_statistics import KeyStatistics, UnseenKeyPolicy
from src.encoder_model.embedding_head import (
    LinearEmbeddingHead,
    ResidualMlpEmbeddingHead,
)
from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.encoder_model.text_encoder import TokenEncoding
from src.training.model_spec import FeatureCacheSpec, FeatureCut
from src.training.resident.chunked_model_spec import (
    ChunkedModelSpec,
    KeyNormalizationSpec,
    LinearHeadSpec,
    MeanReaderSpec,
    QueryReaderSpec,
    ResidualMlpHeadSpec,
    build_chunked_model,
    build_frozen_chunk_encoder,
)
from tests.encoder_model.chunked.chunk_fakes import CPU, card, statistics
from tests.encoder_model.fakes import HIDDEN, FakeTextEncoder
from tests.encoder_model.feature_cache.cache_fakes import fingerprint
from tests.training.resident.model_fakes import (
    FAKE_CHECKPOINT,
    REGISTRY,
    WHITENED,
    model_spec,
    whitening_stats_file,
)

_STATISTICS = KeyNormalizationSpec(statistics=Path("s.pt"))


class TestSpecs:
    def test_a_query_reader_needs_a_query(self) -> None:
        with pytest.raises(ValueError, match="num_queries"):
            QueryReaderSpec(0)

    @pytest.mark.parametrize(
        "build",
        [
            lambda: LinearHeadSpec(0),
            lambda: ResidualMlpHeadSpec(0),
            lambda: ResidualMlpHeadSpec(4, hidden_dim=0),
            lambda: ResidualMlpHeadSpec(4, num_blocks=-1),
        ],
    )
    def test_invalid_heads_are_refused(self, build: Callable[[], object]) -> None:
        with pytest.raises(ValueError):
            build()

    def test_unseen_keys_default_to_the_global_fallback(self) -> None:
        assert _STATISTICS.unseen_keys is UnseenKeyPolicy.GLOBAL_FALLBACK


@pytest.mark.usefixtures("fake_text_encoders")
class TestBuildFrozenChunkEncoder:
    def test_its_fingerprint_names_the_frozen_stages(self) -> None:
        encoder = build_frozen_chunk_encoder(model_spec().frozen, CPU)

        assert encoder.fingerprint == fingerprint(
            HIDDEN, FeatureStorageDtype.FP16, "fp32", source=None
        )
        assert encoder.output_dim == HIDDEN

    def test_it_loads_the_named_checkpoint(self, fake_text_encoders: list[str]) -> None:
        build_frozen_chunk_encoder(model_spec().frozen, CPU)

        assert fake_text_encoders == [FAKE_CHECKPOINT]

    def test_a_pooled_fp16_cache_is_used(self, monkeypatch: pytest.MonkeyPatch) -> None:
        encoded: list[str] = []
        original = FakeTextEncoder.encode

        def counting(encoder: FakeTextEncoder, texts: list[str]) -> TokenEncoding:
            encoded.extend(texts)
            return original(encoder, texts)

        monkeypatch.setattr(FakeTextEncoder, "encode", counting)
        cache = FeatureCacheSpec(storage_dtype=FeatureStorageDtype.FP16)
        encoder = build_frozen_chunk_encoder(model_spec().frozen, CPU, cache)

        encoder.encode(["a", "b"], CPU)
        encoder.encode(["a"], CPU)

        assert encoded == ["a", "b"]

    def test_whitening_comes_before_the_pooling(self, tmp_path: Path) -> None:
        stats = whitening_stats_file(tmp_path / "w.pt")
        frozen = dataclasses.replace(model_spec().frozen, whitening_stats=stats)

        encoder = build_frozen_chunk_encoder(frozen, CPU)

        assert encoder.output_dim == WHITENED
        assert encoder.fingerprint.enrichment != "none"

    def test_whitening_fitted_on_another_encoder_is_refused(
        self, tmp_path: Path
    ) -> None:
        stats = whitening_stats_file(tmp_path / "w.pt", checkpoint="other/encoder")
        frozen = dataclasses.replace(model_spec().frozen, whitening_stats=stats)

        with pytest.raises(ValueError, match="fitted on 'other/encoder'"):
            build_frozen_chunk_encoder(frozen, CPU)

    @pytest.mark.parametrize(
        "cache, problem",
        [
            (FeatureCacheSpec(), "store fp16, got cut pooled, storage fp32"),
            (
                FeatureCacheSpec(
                    cut=FeatureCut.TOKENS, storage_dtype=FeatureStorageDtype.FP16
                ),
                "got cut tokens",
            ),
        ],
    )
    def test_other_caches_are_refused(
        self, cache: FeatureCacheSpec, problem: str
    ) -> None:
        with pytest.raises(ValueError, match=problem):
            build_frozen_chunk_encoder(model_spec().frozen, CPU, cache)


@pytest.mark.usefixtures("fake_text_encoders")
class TestBuildChunkedModel:
    def _build(
        self, spec: ChunkedModelSpec | None = None, stats: KeyStatistics | None = None
    ) -> ChunkedCardModel:
        spec = model_spec() if spec is None else spec
        encoder = build_frozen_chunk_encoder(spec.frozen, CPU)
        return build_chunked_model(spec, encoder, REGISTRY, stats, CPU)

    def test_the_stages_follow_the_spec(self) -> None:
        model = self._build()

        assert isinstance(model.reader, QueryChunkReader)
        assert isinstance(model.head, ResidualMlpEmbeddingHead)
        assert isinstance(model.context, NoContext)
        assert model.normalization is None
        assert model.registry == REGISTRY
        assert model.embed([card({"name": "Bolt"})]).shape == (1, 4)

    def test_a_mean_reader_and_a_linear_head(self) -> None:
        model = self._build(model_spec(reader=MeanReaderSpec(), head=LinearHeadSpec(3)))

        assert isinstance(model.reader, MeanChunkReader)
        assert isinstance(model.head, LinearEmbeddingHead)
        assert model.output_dim == 3

    def test_key_normalization_from_fitting_statistics(self) -> None:
        stats = statistics({REGISTRY.names()[0]: torch.zeros(HIDDEN)})
        model = self._build(model_spec(key_normalization=_STATISTICS), stats)

        assert model.normalization is not None
        assert model.normalization.key_count == len(REGISTRY)

    def test_the_same_seed_builds_the_same_model(self) -> None:
        torch.manual_seed(3)
        first = self._build().state_dict()
        torch.manual_seed(3)
        second = self._build().state_dict()

        assert all(torch.equal(first[name], second[name]) for name in first)

    def test_another_chunker_version_is_refused(self) -> None:
        with pytest.raises(ValueError, match="this code chunks at version 1"):
            self._build(model_spec(chunker_version=2))

    def test_statistics_without_key_normalization_are_refused(self) -> None:
        with pytest.raises(ValueError, match="exactly when"):
            self._build(model_spec(), statistics({}))

    def test_key_normalization_without_statistics_is_refused(self) -> None:
        with pytest.raises(ValueError, match="exactly when"):
            self._build(model_spec(key_normalization=_STATISTICS))

    def test_statistics_from_other_frozen_stages_are_refused(self) -> None:
        stats = statistics({})
        other = dataclasses.replace(
            stats.stamp,
            frozen_stages=fingerprint(
                HIDDEN, FeatureStorageDtype.FP16, "fp16", source=None
            ),
        )
        stale = dataclasses.replace(stats, stamp=other)

        with pytest.raises(ValueError, match="frozen stages"):
            self._build(model_spec(key_normalization=_STATISTICS), stale)
