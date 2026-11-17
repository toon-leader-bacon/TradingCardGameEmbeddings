"""Build the encoder a ModelSpec describes, and keep a run's token-whitening
stats beside its checkpoints.

Both trainers build their model here. A run with token whitening copies
its stats file into the run directory (`copy_whitening_stats`) and
records that copy in its spec (`with_run_whitening_stats`), so a run
directory stays self-contained.
"""

import contextlib
import dataclasses
import shutil
from pathlib import Path
from typing import Iterator

import torch

from src.encoder_model.card_embedding_pipeline import CardEmbeddingPipeline
from src.encoder_model.card_encoder_model import CardEncoderModel
from src.encoder_model.embedding_head import (
    EmbeddingHead,
    LinearEmbeddingHead,
    ResidualMlpEmbeddingHead,
)
from src.encoder_model.enrichment.token_whitening import TokenWhitening
from src.encoder_model.feature_cache.cut_point import PooledCutPoint
from src.encoder_model.modernbert_text_encoder import load_text_encoder
from src.encoder_model.multi_card_model import MultiCardModel
from src.encoder_model.pooling.attention_pooling import AttentionPooling
from src.encoder_model.pooling.mean_pooling import MeanPooling
from src.encoder_model.pooling.token_pooling import TokenPooling
from src.encoder_model.pooling.transformer_pooling import TransformerPooling
from src.encoder_model.precision import Precision
from src.encoder_model.single_card_model import SingleCardModel
from src.encoder_model.text_encoder import TextEncoder
from src.encoder_model.whitening.whitening_stats import WhiteningStats
from src.schema.holdout import HoldoutSpec
from src.training.common.feature_cache_assembly import (
    assemble_feature_cache,
    build_fingerprint,
)
from src.training.common.model_spec import (
    AttentionPoolingSpec,
    EmbeddingHeadKind,
    MeanPoolingSpec,
    ModelSpec,
    PoolingSpec,
    TokenWhiteningSpec,
    TransformerPoolingSpec,
    pooling_label,
)

# The run directory's copy of the run's token-whitening stats
WHITENING_STATS_COPY_NAME = "whitening_stats.pt"


def build_model(
    spec: ModelSpec, seed: int | None = None, compute_precision: Precision = "fp32"
) -> CardEncoderModel:
    """Construct the model spec describes (on the CPU): a CardEmbeddingPipeline
    (frozen pretrained text encoder, pooling, embedding head) as a
    SingleCardModel, or as a MultiCardModel when spec has group attention.

    Inputs: spec (ModelSpec); seed (int, or None for torch's current RNG
        state). With a seed, the initial weights depend on spec and seed
        alone, so an untrained control rebuilds a run's starting weights
        by passing the run's plan.seed. compute_precision: the autocast
        the model will run under; a feature cache is built for it and
        refuses any other (training passes config.limits.precision).
    Output: CardEncoderModel.
    Side effects: may download the pretrained checkpoint. A seeded build
        leaves torch's global CPU RNG as it found it.
    Exceptions: whatever the text encoder or model constructors raise.

    Example:
        >>> build_model(ModelSpec(EmbeddingHeadKind.RESIDUAL_MLP, "ckpt", 256), seed=0)
    """
    if seed is None:
        return _build_unseeded_model(spec, compute_precision)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return _build_unseeded_model(spec, compute_precision)


def _build_unseeded_model(
    spec: ModelSpec, compute_precision: Precision
) -> CardEncoderModel:
    """Private helper - single caller is build_model.

    Inputs: spec (ModelSpec), compute_precision. Output: CardEncoderModel, initialized from
        torch's current RNG state.
    Side effects: may download the pretrained checkpoint; draws from
        torch's global RNG. Exceptions: see build_model.
    """
    text_encoder = load_text_encoder(spec.checkpoint, spec.trainable_text_layers)
    card_pipeline = build_card_pipeline(spec, text_encoder, compute_precision)
    attention = spec.group_attention
    if attention is None:
        return SingleCardModel(card_pipeline)
    return MultiCardModel(
        card_pipeline,
        num_heads=attention.num_heads,
        num_layers=attention.num_layers,
        ffn_dim=attention.ffn_dim,
        dropout=attention.dropout,
        norm_first=attention.norm_first,
    )


def build_card_pipeline(
    spec: ModelSpec, text_encoder: TextEncoder, compute_precision: Precision = "fp32"
) -> CardEmbeddingPipeline:
    """The CardEmbeddingPipeline spec describes, around the given text
    encoder: spec.enrichment (if any), spec.pooling, then the head
    spec.embedding_head names, each built from the previous stage's
    output_dim, ending at spec.card_embedding_size.

    Inputs: spec, text_encoder (built by the caller, so tests can inject a
        fake), compute_precision (the feature cache's, when spec has one).
        Output: CardEmbeddingPipeline.
    Side effects: reads the whitening stats file when spec has token
        whitening (twice with a feature cache: it is also hashed).
    Exceptions: ValueError if the whitening stats were fitted on another
        checkpoint than spec.checkpoint, or a stage rejects its width
        (e.g. transformer heads that do not divide it), or spec has a
        feature cache and a stage before the head is trainable, a tier's
        capacity holds no row, or a disk tier's text encoder has no
        source or revision; FileNotFoundError for a missing stats file.

    Example:
        >>> build_card_pipeline(spec, text_encoder).output_dim
        256
    """
    # Each stage reads the width the previous one produces
    enrichment = None
    token_width = text_encoder.output_dim
    if spec.enrichment is not None:
        enrichment = _build_token_whitening(spec.enrichment, spec.checkpoint)
        token_width = enrichment.output_dim
    pooling = _build_pooling(spec.pooling, token_width)
    head = _build_head(spec, pooling.output_dim)
    # A pooled cut stores the pooling's output, a token cut the encoder's
    cache = None
    if spec.feature_cache is not None:
        cut = spec.feature_cache.cut_point
        width = (
            pooling.output_dim
            if isinstance(cut, PooledCutPoint)
            else text_encoder.output_dim
        )
        fingerprint = build_fingerprint(
            text_encoder.source(),
            spec.enrichment,
            pooling_label(spec.pooling),
            compute_precision,
            width,
            spec.feature_cache.storage_dtype,
            cut,
        )
        cache = assemble_feature_cache(spec.feature_cache, fingerprint)
    return CardEmbeddingPipeline(text_encoder, enrichment, pooling, head, cache)


def _build_token_whitening(spec: TokenWhiteningSpec, checkpoint: str) -> TokenWhitening:
    """Private helper - single consumer is build_card_pipeline.

    Inputs: spec, checkpoint (the run's text encoder).
    Output: TokenWhitening from the stats at spec.stats_path.
    Side effects: reads the stats file.
    Exceptions: FileNotFoundError; ValueError if the stats were fitted on
        another checkpoint.
    """
    stats = WhiteningStats.load(spec.stats_path)
    stats.require_fitted_on(checkpoint)
    return TokenWhitening(stats)


def _build_pooling(spec: PoolingSpec, token_width: int) -> TokenPooling:
    """Private helper - single consumer is build_card_pipeline. A
    transformer's inner pooling is built by _build_simple_pooling, so
    there is no recursion (the spec type forbids nesting).

    Inputs: spec, token_width. Output: the TokenPooling spec names.
    Side effects: none. Exceptions: ValueError from the pooling.
    """
    if isinstance(spec, TransformerPoolingSpec):
        return TransformerPooling(
            token_width,
            inner=_build_simple_pooling(spec.inner, token_width),
            num_layers=spec.num_layers,
            num_heads=spec.num_heads,
            ffn_dim=spec.ffn_dim,
            dropout=spec.dropout,
        )
    return _build_simple_pooling(spec, token_width)


def _build_simple_pooling(
    spec: MeanPoolingSpec | AttentionPoolingSpec, token_width: int
) -> MeanPooling | AttentionPooling:
    """Private helper - consumers are _build_pooling (a top-level pooling
    and a transformer's inner one).

    Inputs: spec, token_width. Output: MeanPooling or AttentionPooling.
    Side effects: none. Exceptions: ValueError from the pooling.
    """
    if isinstance(spec, AttentionPoolingSpec):
        return AttentionPooling(token_width, num_queries=spec.num_queries)
    return MeanPooling(token_width)


def _build_head(spec: ModelSpec, pooled_width: int) -> EmbeddingHead:
    """Private helper - single consumer is build_card_pipeline.

    Inputs: spec (embedding_head, card_embedding_size, mlp_*),
        pooled_width. Output: the EmbeddingHead spec.embedding_head names.
    Side effects: none. Exceptions: none.
    """
    match spec.embedding_head:
        case EmbeddingHeadKind.LINEAR_PROJECTION:
            return LinearEmbeddingHead(pooled_width, spec.card_embedding_size)
        case EmbeddingHeadKind.RESIDUAL_MLP:
            return ResidualMlpEmbeddingHead(
                pooled_width,
                spec.card_embedding_size,
                hidden_dim=spec.mlp_hidden_dim,
                num_blocks=spec.mlp_num_blocks,
            )


def require_whitening_fits_run(spec: ModelSpec, holdout: HoldoutSpec) -> None:
    """Refuse token-whitening stats the run cannot use, before any data is
    built: fitted on another text encoder than spec.checkpoint, or under
    other card tiers than the run's (their sample may include this run's
    TEST or VALIDATION cards; the deck split does not matter). No-op
    without token whitening.

    Inputs: spec (the run's model), holdout (the run's).
    Output: none.
    Side effects: reads the stats file when spec has token whitening.
    Exceptions: ValueError on either mismatch; FileNotFoundError for a
        missing stats file.

    Example:
        >>> require_whitening_fits_run(config.model, config.plan.holdout)
    """
    if spec.enrichment is None:
        return
    stats = WhiteningStats.load(spec.enrichment.stats_path)
    stats.require_fitted_on(spec.checkpoint)
    # Only card tiers matter: the fit sampled TRAIN-tier cards, never decks
    if stats.holdout.card_tier_key() != holdout.card_tier_key():
        raise ValueError(
            f"{spec.enrichment.stats_path} was fitted under card tiers "
            f"{stats.holdout.card_tier_key()}, but this run uses "
            f"{holdout.card_tier_key()}; refit it with "
            "scripts/fit_whitening.py --holdout-from <this config>"
        )


def with_run_whitening_stats(spec: ModelSpec, run_directory: Path) -> ModelSpec:
    """spec with enrichment.stats_path pointing at the run directory's own
    copy (WHITENING_STATS_COPY_NAME), when spec has token whitening;
    otherwise spec itself. Pair with copy_whitening_stats, which must be
    given the original spec.

    Inputs: spec (not modified), run_directory.
    Output: ModelSpec.
    Side effects: none. Exceptions: none.

    Example:
        >>> with_run_whitening_stats(spec, Path("data/runs/a")).enrichment.stats_path
        PosixPath('data/runs/a/whitening_stats.pt')
    """
    if spec.enrichment is None:
        return spec
    copy_path = run_directory / WHITENING_STATS_COPY_NAME
    return dataclasses.replace(spec, enrichment=TokenWhiteningSpec(copy_path))


def copy_whitening_stats(spec: ModelSpec, run_directory: Path) -> None:
    """Copy spec's whitening stats file into run_directory as
    WHITENING_STATS_COPY_NAME, when spec has token whitening.

    Inputs: spec (the ORIGINAL spec, whose stats_path is the source, not
        with_run_whitening_stats's), run_directory (must exist).
    Output: none.
    Side effects: writes one file into run_directory.
    Exceptions: OSError from the filesystem.

    Example:
        >>> copy_whitening_stats(config.model, config.run_directory)
    """
    if spec.enrichment is not None:
        shutil.copyfile(
            spec.enrichment.stats_path, run_directory / WHITENING_STATS_COPY_NAME
        )


@contextlib.contextmanager
def closing_feature_cache(model: CardEncoderModel) -> Iterator[CardEncoderModel]:
    """Close the model's feature cache (its database connection) when the
    body ends, however it ends; nothing without a cache.

    Inputs: model. Output: a context manager yielding model.
    Side effects: closes the cache on exit. Exceptions: whatever the body
        raises (the cache is still closed).

    Example:
        >>> with closing_feature_cache(build_model(spec)) as model:
        ...     model.warm(cards, "fp32")
    """
    try:
        yield model
    finally:
        model.close_feature_cache()
