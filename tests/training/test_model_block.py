from pathlib import Path

import pytest
import yaml

from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.common.config_parsing.model_parsing import (
    model_block,
    parse_model,
    with_model_block,
)
from src.training.common.model_spec import (
    AdmissionKind,
    AttentionPoolingSpec,
    DiskTierSpec,
    DiskWrite,
    EmbeddingHeadKind,
    FeatureCacheSpec,
    FeatureCut,
    GroupAttentionSpec,
    MeanPoolingSpec,
    MemoryTierSpec,
    ModelSpec,
    SlotPolicyKind,
    TokenWhiteningSpec,
    TransformerPoolingSpec,
)


def _round_trip(spec: ModelSpec) -> ModelSpec:
    # Through YAML too, as model_spec.yaml and run_config.yaml store it
    block = yaml.safe_load(yaml.safe_dump(model_block(spec)))
    return parse_model(ConfigSection(block, "model"))


@pytest.mark.parametrize(
    "spec",
    [
        ModelSpec(EmbeddingHeadKind.LINEAR_PROJECTION, "ckpt", 16),
        ModelSpec(EmbeddingHeadKind.RESIDUAL_MLP, "ckpt", 16, 32, 5),
        ModelSpec(
            EmbeddingHeadKind.RESIDUAL_MLP,
            "ckpt",
            16,
            group_attention=GroupAttentionSpec(1, 2, 64, 0.0, False),
            pooling=AttentionPoolingSpec(4),
            enrichment=TokenWhiteningSpec(Path("data/runs/a/whitening_stats.pt")),
            trainable_text_layers=0,
        ),
        ModelSpec(
            EmbeddingHeadKind.LINEAR_PROJECTION,
            "ckpt",
            16,
            pooling=TransformerPoolingSpec(MeanPoolingSpec(), 2, 4, 128, 0.2),
        ),
        ModelSpec(
            EmbeddingHeadKind.LINEAR_PROJECTION,
            "ckpt",
            16,
            pooling=TransformerPoolingSpec(),
            feature_cache=FeatureCacheSpec(
                cut=FeatureCut.TOKENS,
                storage_dtype=FeatureStorageDtype.BF16,
                vram=None,
                ram=MemoryTierSpec(64, SlotPolicyKind.LFU, AdmissionKind.SECOND_OFFER),
                disk=DiskTierSpec(Path("data/cache.sqlite"), 128, DiskWrite.ALL),
                cut_layer=20,
            ),
            trainable_text_layers=2,
        ),
        ModelSpec(
            EmbeddingHeadKind.LINEAR_PROJECTION,
            "ckpt",
            16,
            feature_cache=FeatureCacheSpec(),
        ),
    ],
    ids=[
        "linear",
        "residual_mlp",
        "attention_whitening_group",
        "transformer_mean",
        "token_cache",
        "default_cache",
    ],
)
def test_parse_model_reads_back_what_model_block_writes(spec: ModelSpec) -> None:
    assert _round_trip(spec) == spec


def test_relative_to_writes_stats_path_inside_the_run_directory() -> None:
    run_directory = Path("data/runs/a")
    spec = ModelSpec(
        EmbeddingHeadKind.LINEAR_PROJECTION,
        "ckpt",
        16,
        enrichment=TokenWhiteningSpec(run_directory / "whitening_stats.pt"),
    )
    block = model_block(spec, relative_to=run_directory)
    assert block["enrichment"] == {
        "kind": "whitening",
        "stats_path": "whitening_stats.pt",
    }


def test_relative_to_refuses_stats_outside_the_run_directory() -> None:
    spec = ModelSpec(
        EmbeddingHeadKind.LINEAR_PROJECTION,
        "ckpt",
        16,
        enrichment=TokenWhiteningSpec(Path("data/whitening/stats.pt")),
    )
    with pytest.raises(ValueError, match="with_run_whitening_stats"):
        model_block(spec, relative_to=Path("data/runs/a"))


def test_with_model_block_replaces_only_the_model_section() -> None:
    document = {"seed": 1, "model": {"embedding_head": "residual_mlp"}}
    spec = ModelSpec(EmbeddingHeadKind.LINEAR_PROJECTION, "ckpt", 16)

    written = with_model_block(document, spec)

    assert written["seed"] == 1
    assert written["model"] == model_block(spec)
    assert document["model"] == {"embedding_head": "residual_mlp"}
