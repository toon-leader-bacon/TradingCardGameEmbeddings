from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from src.encoder_model.card_encoder_model import CardEncoderModel
from src.encoder_model.enrichment.token_whitening import TokenWhitening
from src.encoder_model.feature_cache.cut_point import TokenCutPoint
from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.encoder_model.pooling.attention_pooling import AttentionPooling
from src.encoder_model.pooling.mean_pooling import MeanPooling
from src.encoder_model.pooling.transformer_pooling import TransformerPooling
from src.encoder_model.whitening.whitening_stats import WhiteningStats
from src.schema.holdout import HeldOutGames, HoldoutSpec
from src.training.common import model_building
from src.training.common.model_building import (
    WHITENING_STATS_COPY_NAME,
    build_card_pipeline,
    build_model,
    copy_whitening_stats,
    require_whitening_fits_run,
    with_run_whitening_stats,
)
from src.training.common.model_spec import (
    AttentionPoolingSpec,
    DiskTierSpec,
    EmbeddingHeadKind,
    FeatureCacheSpec,
    FeatureCut,
    MeanPoolingSpec,
    MemoryTierSpec,
    ModelSpec,
    TokenWhiteningSpec,
    TransformerPoolingSpec,
)
from tests.encoder_model.fakes import HIDDEN, FakeTextEncoder


@pytest.mark.parametrize("head", list(EmbeddingHeadKind))
def test_every_embedding_head_kind_builds_a_card_pipeline(
    head: EmbeddingHeadKind,
) -> None:
    built = build_card_pipeline(ModelSpec(head, "ckpt", 16), FakeTextEncoder())
    assert built.output_dim == 16
    assert built.pooling.input_dim == HIDDEN


def test_mean_pooling_feeds_the_linear_and_residual_heads() -> None:
    for head in (EmbeddingHeadKind.LINEAR_PROJECTION, EmbeddingHeadKind.RESIDUAL_MLP):
        built = build_card_pipeline(ModelSpec(head, "ckpt", 16), FakeTextEncoder())
        assert isinstance(built.pooling, MeanPooling)


@pytest.mark.parametrize(
    ("pooling", "pooling_class", "pooled_width"),
    [
        (MeanPoolingSpec(), MeanPooling, HIDDEN),
        (AttentionPoolingSpec(3), AttentionPooling, 3 * HIDDEN),
        (
            TransformerPoolingSpec(AttentionPoolingSpec(2), num_heads=2),
            TransformerPooling,
            2 * HIDDEN,
        ),
    ],
)
def test_the_pooling_spec_picks_the_pooling_and_sizes_the_head(
    pooling: Any, pooling_class: type, pooled_width: int
) -> None:
    spec = ModelSpec(EmbeddingHeadKind.LINEAR_PROJECTION, "ckpt", 16, pooling=pooling)
    built = build_card_pipeline(spec, FakeTextEncoder())
    assert isinstance(built.pooling, pooling_class)
    assert built.embedding_head.input_dim == pooled_width
    assert built.enrichment is None


def _whitening_spec(tmp_path: Path, holdout: HoldoutSpec) -> ModelSpec:
    stats = WhiteningStats(
        checkpoint="ckpt",
        holdout=holdout,
        card_count=4,
        mean=torch.zeros(HIDDEN),
        projection=torch.eye(HIDDEN)[:, :4],
    )
    path = tmp_path / "stats.pt"
    stats.save(path)
    return ModelSpec(
        EmbeddingHeadKind.LINEAR_PROJECTION,
        "ckpt",
        16,
        enrichment=TokenWhiteningSpec(path),
    )


def test_token_whitening_runs_before_the_pooling(tmp_path: Path) -> None:
    spec = _whitening_spec(tmp_path, HoldoutSpec.no_holdout())
    built = build_card_pipeline(spec, FakeTextEncoder())
    assert isinstance(built.enrichment, TokenWhitening)
    assert built.pooling.input_dim == 4


def test_stats_from_another_checkpoint_are_refused(tmp_path: Path) -> None:
    spec = replace(_whitening_spec(tmp_path, HoldoutSpec.no_holdout()), checkpoint="x")
    with pytest.raises(ValueError, match="fitted on 'ckpt'"):
        build_card_pipeline(spec, FakeTextEncoder())
    with pytest.raises(ValueError, match="fitted on 'ckpt'"):
        require_whitening_fits_run(spec, HoldoutSpec.no_holdout())


def test_stats_from_another_holdout_are_refused(tmp_path: Path) -> None:
    spec = _whitening_spec(tmp_path, HoldoutSpec.no_holdout(seed=1))
    require_whitening_fits_run(spec, HoldoutSpec.no_holdout(seed=1))
    with pytest.raises(ValueError, match="card tiers"):
        require_whitening_fits_run(spec, HoldoutSpec.no_holdout(seed=2))


def test_stats_under_another_deck_split_are_accepted(tmp_path: Path) -> None:
    # Whitening samples cards, never decks: only card tiers must match
    fitted_under = HoldoutSpec(1, (8, 1, 1), HeldOutGames(), deck_split_ratios=None)
    spec = _whitening_spec(tmp_path, fitted_under)
    run_holdout = HoldoutSpec(1, (8, 1, 1), HeldOutGames(), deck_split_ratios=(6, 2, 2))
    require_whitening_fits_run(spec, run_holdout)


def test_a_run_without_whitening_needs_no_stats() -> None:
    spec = ModelSpec(EmbeddingHeadKind.LINEAR_PROJECTION, "ckpt", 16)
    require_whitening_fits_run(spec, HoldoutSpec.no_holdout())


def test_the_residual_mlp_head_takes_its_sizes() -> None:
    spec = ModelSpec(EmbeddingHeadKind.RESIDUAL_MLP, "ckpt", 16, 32, 5)
    built = build_card_pipeline(spec, FakeTextEncoder()).embedding_head
    assert len(built.blocks) == 5
    assert built.input_projection.out_features == 32


def _seeded_weights(monkeypatch: pytest.MonkeyPatch, seed: int) -> list[torch.Tensor]:
    monkeypatch.setattr(
        model_building, "load_text_encoder", lambda *_: FakeTextEncoder()
    )
    spec = ModelSpec(EmbeddingHeadKind.RESIDUAL_MLP, "ckpt", 16)
    model = build_model(spec, seed=seed)
    return [p.detach().clone() for p in model.parameters() if p.requires_grad]


def test_a_seeded_model_starts_from_the_same_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _seeded_weights(monkeypatch, seed=3)
    torch.rand(100)  # whatever ran in between does not matter
    second = _seeded_weights(monkeypatch, seed=3)
    other = _seeded_weights(monkeypatch, seed=4)

    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    assert not all(torch.equal(a, b) for a, b in zip(first, other, strict=True))


def test_a_seeded_build_leaves_the_global_rng_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    _seeded_weights(monkeypatch, seed=3)
    assert torch.equal(torch.rand(3), expected)


def test_a_whitening_run_records_and_copies_its_own_stats(tmp_path: Path) -> None:
    spec = _whitening_spec(tmp_path, HoldoutSpec.no_holdout())
    run_directory = tmp_path / "run"

    run_spec = with_run_whitening_stats(spec, run_directory)

    copy_path = run_directory / WHITENING_STATS_COPY_NAME
    assert run_spec.enrichment == TokenWhiteningSpec(copy_path)
    assert replace(run_spec, enrichment=spec.enrichment) == spec
    run_directory.mkdir()
    copy_whitening_stats(spec, run_directory)
    assert WhiteningStats.load(copy_path).checkpoint == "ckpt"


def test_a_run_without_whitening_keeps_its_spec_and_copies_nothing(
    tmp_path: Path,
) -> None:
    spec = ModelSpec(EmbeddingHeadKind.LINEAR_PROJECTION, "ckpt", 16)
    assert with_run_whitening_stats(spec, tmp_path) is spec
    copy_whitening_stats(spec, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_feature_cache_spec_attaches_a_sized_cache() -> None:
    cache_spec = FeatureCacheSpec(
        storage_dtype=FeatureStorageDtype.FP16, vram=MemoryTierSpec(1)
    )
    spec = ModelSpec(
        EmbeddingHeadKind.LINEAR_PROJECTION, "ckpt", 16, feature_cache=cache_spec
    )
    cache = build_card_pipeline(spec, FakeTextEncoder()).feature_cache
    assert cache is not None
    # 1 MiB of HIDDEN-wide fp16 rows
    assert cache.stats().tiers[0].capacity_rows == 2**20 // (HIDDEN * 2)
    assert cache.fingerprint.pooling == "mean"


def test_a_token_cut_caches_the_encoder_output_before_a_trainable_pooling() -> None:
    cache_spec = FeatureCacheSpec(cut=FeatureCut.TOKENS, vram=MemoryTierSpec(1))
    spec = ModelSpec(
        EmbeddingHeadKind.LINEAR_PROJECTION,
        "ckpt",
        16,
        pooling=AttentionPoolingSpec(),
        feature_cache=cache_spec,
    )
    cache = build_card_pipeline(spec, FakeTextEncoder()).feature_cache
    assert cache is not None
    assert cache.fingerprint.cut == TokenCutPoint(None)
    assert (cache.fingerprint.pooling, cache.fingerprint.width) == ("none", HIDDEN)


def test_no_feature_cache_spec_builds_no_cache() -> None:
    spec = ModelSpec(EmbeddingHeadKind.LINEAR_PROJECTION, "ckpt", 16)
    assert build_card_pipeline(spec, FakeTextEncoder()).feature_cache is None


def test_a_disk_tier_needs_a_text_encoder_with_a_revision(tmp_path: Path) -> None:
    disk = DiskTierSpec(tmp_path / "f.sqlite", 1)
    spec = ModelSpec(
        EmbeddingHeadKind.LINEAR_PROJECTION,
        "ckpt",
        16,
        feature_cache=FeatureCacheSpec(disk=disk),
    )
    # FakeTextEncoder has no source, so its rows may not persist
    with pytest.raises(ValueError, match="known revision"):
        build_card_pipeline(spec, FakeTextEncoder())


def test_closing_feature_cache_closes_even_when_the_body_raises() -> None:
    closed: list[bool] = []
    model = cast(
        CardEncoderModel,
        SimpleNamespace(close_feature_cache=lambda: closed.append(True)),
    )
    with pytest.raises(RuntimeError):
        with model_building.closing_feature_cache(model):
            raise RuntimeError("boom")
    assert closed == [True]
