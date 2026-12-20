"""The chunked model a resident run builds, as frozen specs, and the two
builders: the frozen chunk encoder and the ChunkedCardModel.

ChunkedModelSpec is what a run config's `model:` section parses into and
what a checkpoint records in model_spec.yaml, in that same shape
(config_parsing/chunked_model_parsing.py reads and writes it). It names
the model's identity only: the feature cache is a runtime setting,
passed to build_frozen_chunk_encoder beside the spec, and the
KeyRegistry is derived from the run's chunk snapshots, so a checkpoint
records it in its own file (chunked_checkpoint.py).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import assert_never, cast

import torch

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    FrontierDepth,
)
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.encoder_model.chunked.chunk_readers import (
    ChunkReader,
    MeanChunkReader,
    QueryChunkReader,
)
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.encoder_model.chunked.context_stages import (
    ContextStageSpec,
    context_stage_of,
)
from src.encoder_model.chunked.frozen_chunk_encoder import FrozenChunkEncoder
from src.encoder_model.chunked.key_normalization import KeyNormalization
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.chunked.key_statistics import KeyStatistics, UnseenKeyPolicy
from src.encoder_model.embedding_head import (
    EmbeddingHead,
    LinearEmbeddingHead,
    ResidualMlpEmbeddingHead,
)
from src.encoder_model.enrichment.token_whitening import TokenWhitening
from src.encoder_model.feature_cache.cut_point import PooledCutPoint
from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.encoder_model.feature_cache.frozen_feature_cache import FrozenFeatureCache
from src.encoder_model.feature_cache.frozen_stage_fingerprint import (
    FrozenStageFingerprint,
)
from src.encoder_model.group_attention_spec import GroupAttentionSpec
from src.encoder_model.modernbert_text_encoder import load_text_encoder
from src.encoder_model.pooling.mean_pooling import MeanPooling
from src.encoder_model.precision import Precision
from src.encoder_model.text_encoder import TextEncoder
from src.training.feature_cache_assembly import (
    assemble_feature_cache,
    build_fingerprint,
)
from src.training.model_spec import FeatureCacheSpec, FeatureCut, TokenWhiteningSpec

# The one pooling a frozen stage can have (every other one is trainable)
_FROZEN_POOLING = "mean"

# What FrozenChunkEncoder stores its vectors as
_STORAGE_DTYPE = FeatureStorageDtype.FP16


@dataclass(frozen=True)
class FrozenEncoderSpec:
    """The frozen stages before the reader, in a form that rebuilds them:
    a pretrained text encoder, optional token whitening, mean pooling.

    text_encoder: the Hugging Face model id or local path (loaded frozen;
        the revision it loads is pinned in the built encoder's
        fingerprint, which checkpoints record and compare).
    whitening_stats: a WhiteningStats file fitted on text_encoder, or None.
    compute_precision: the autocast the frozen stages run under.
    """

    text_encoder: str
    whitening_stats: Path | None
    compute_precision: Precision


@dataclass(frozen=True)
class KeyNormalizationSpec:
    """Key normalization from a KeyStatistics file.

    statistics: the file (fitted by scripts/fit_key_statistics.py).
    unseen_keys: what a key without statistics gets.
    """

    statistics: Path
    unseen_keys: UnseenKeyPolicy = UnseenKeyPolicy.GLOBAL_FALLBACK


@dataclass(frozen=True)
class MeanReaderSpec:
    """The MeanChunkReader: no settings."""


@dataclass(frozen=True)
class QueryReaderSpec:
    """The QueryChunkReader with num_queries (>= 1) learned queries."""

    num_queries: int

    def __post_init__(self) -> None:
        """Exceptions: ValueError if num_queries < 1."""
        if self.num_queries < 1:
            raise ValueError(f"num_queries must be >= 1, got {self.num_queries}")


# Every chunk reader's settings; a spec holds one
ReaderSpec = MeanReaderSpec | QueryReaderSpec


@dataclass(frozen=True)
class LinearHeadSpec:
    """The LinearEmbeddingHead to size (D, >= 1) wide embeddings."""

    size: int

    def __post_init__(self) -> None:
        """Exceptions: ValueError if size < 1."""
        _require_head_size(self.size)


@dataclass(frozen=True)
class ResidualMlpHeadSpec:
    """The ResidualMlpEmbeddingHead to size (D, >= 1) wide embeddings,
    with num_blocks (>= 0) residual blocks hidden_dim (>= 1) wide."""

    size: int
    hidden_dim: int = 512
    num_blocks: int = 3

    def __post_init__(self) -> None:
        """Exceptions: ValueError for a size or hidden width below 1 or a
        negative block count."""
        _require_head_size(self.size)
        if self.hidden_dim < 1 or self.num_blocks < 0:
            raise ValueError(
                f"hidden_dim must be >= 1 and num_blocks >= 0, got "
                f"{self.hidden_dim} and {self.num_blocks}"
            )


# Every embedding head's settings; a spec holds one
EmbeddingHeadSpec = LinearHeadSpec | ResidualMlpHeadSpec


@dataclass(frozen=True)
class ChunkedModelSpec:
    """Everything that fixes a chunked model's architecture and inputs,
    given the run's key registry.

    chunker, chunker_version: how cards are chunked; the version is the
        code's at parse time unless a file pins it, and a build refuses
        any other.
    frozen: the frozen stages.
    key_normalization: the key statistics and unseen-key policy, or None
        (no key normalization).
    reader, head, context: the trained stages' settings.
    canonical_depth: the base depth the canonical readers read cards at
        (the live embed path, round scoring, the final check, the
        evaluation module); FIELD_DEPTH by default.
    """

    chunker: ChunkerKind
    chunker_version: int
    frozen: FrozenEncoderSpec
    key_normalization: KeyNormalizationSpec | None
    reader: ReaderSpec
    head: EmbeddingHeadSpec
    context: ContextStageSpec
    canonical_depth: FrontierDepth = FIELD_DEPTH

    def __post_init__(self) -> None:
        """Refuse a context stage that cannot be built at the head's
        width, and a canonical depth of 0 under a chunker with no roots,
        at config load rather than at build time.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for a GroupAttentionSpec whose num_heads
            does not divide head.size, or canonical_depth 0 under
            FieldChunker.
        """
        if isinstance(self.context, GroupAttentionSpec):
            self.context.require_fits_width(self.head.size)
        if (
            self.canonical_depth == ROOT_DEPTH
            and not chunker_of(self.chunker).has_roots
        ):
            raise ValueError(
                f"canonical_depth 0 reads whole cards, but the {self.chunker.value} "
                f"chunker's cards have no root"
            )


def build_frozen_chunk_encoder(
    spec: FrozenEncoderSpec,
    device: torch.device,
    feature_cache: FeatureCacheSpec | None = None,
) -> FrozenChunkEncoder:
    """The FrozenChunkEncoder spec names, its stages on device: the text
    encoder (loaded frozen), the whitening (when named), mean pooling, the
    fingerprint naming them (fp16 storage, the pooled cut), and the
    feature cache feature_cache describes (or none).

    Inputs: spec, device (where the frozen stages run), feature_cache (a
        pooled cut stored as fp16, or None).
    Output: FrozenChunkEncoder.
    Side effects: loads the text encoder (may download it) and the
        whitening stats file (read twice: loaded and hashed).
    Exceptions: ValueError if the whitening stats were fitted on another
        text encoder, or feature_cache is not a pooled fp16 cache;
        FileNotFoundError for a missing stats file; whatever loading the
        text encoder raises.

    Example:
        >>> encoder = build_frozen_chunk_encoder(spec.frozen, torch.device("cuda"))
    """
    # Validate inputs: only a pooled fp16 cache holds what the encoder returns
    _require_pooled_fp16_cache(feature_cache)

    # The frozen stages, each reading the width the previous one gives
    text_encoder = load_text_encoder(spec.text_encoder).to(device)
    whitening = None
    token_width = text_encoder.output_dim
    if spec.whitening_stats is not None:
        whitening = TokenWhitening.from_stats_file(
            spec.whitening_stats, spec.text_encoder
        ).to(device)
        token_width = whitening.output_dim
    pooling = MeanPooling(token_width)

    # The fingerprint naming them, and the cache it keys (if any)
    fingerprint = _fingerprint_of(spec, text_encoder, pooling.output_dim)
    cache = None
    if feature_cache is not None:
        cache = cast(
            FrozenFeatureCache[torch.Tensor],
            assemble_feature_cache(feature_cache, fingerprint),
        )
    return FrozenChunkEncoder(text_encoder, whitening, pooling, fingerprint, cache)


def build_chunked_model(
    spec: ChunkedModelSpec,
    encoder: FrozenChunkEncoder,
    registry: KeyRegistry,
    statistics: KeyStatistics | None,
    device: torch.device,
) -> ChunkedCardModel:
    """The ChunkedCardModel spec describes, around encoder and registry,
    its trained stages freshly initialized from torch's global RNG (the
    caller seeds it).

    Inputs: spec, encoder (built from spec.frozen), registry (the run's,
        or a checkpoint's), statistics (loaded from
        spec.key_normalization.statistics; None exactly when
        key_normalization is None), device (where the trained stages go).
    Output: ChunkedCardModel with its state on device.
    Side effects: draws from torch's global RNG.
    Exceptions: ValueError if spec.chunker_version is not the code's
        chunker version, statistics is given without key normalization
        or missing with it, the statistics were fitted under another
        chunker or other frozen stages than encoder's, or a stage rejects
        its width.

    Example:
        >>> model = build_chunked_model(spec, encoder, tables.registry, statistics, device)
    """
    # Validate inputs: the code's chunker, and statistics that fit
    _require_current_chunker(spec)
    fitted = _fitting_statistics(spec, encoder, statistics)

    # Each trained stage reads the width the previous one gives
    normalization = None
    if fitted is not None:
        settings, checked = fitted
        normalization = KeyNormalization.from_statistics(
            checked, registry, settings.unseen_keys
        )
    reader = _reader_of(spec.reader, encoder.output_dim)
    head = _head_of(spec.head, reader.output_dim)
    context = context_stage_of(spec.context, head.output_dim)
    result = ChunkedCardModel(
        chunker_of(spec.chunker),
        encoder,
        registry,
        normalization,
        reader,
        head,
        context,
        canonical_depth=spec.canonical_depth,
    )
    return result.to(device)


def _require_head_size(size: int) -> None:
    """Raise unless size >= 1.

    Private helper - consumers are the head specs' __post_init__.
    Inputs: size. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    if size < 1:
        raise ValueError(f"the head's size must be >= 1, got {size}")


def _require_pooled_fp16_cache(feature_cache: FeatureCacheSpec | None) -> None:
    """Raise unless feature_cache is None or a pooled cut stored as fp16
    (what FrozenChunkEncoder accepts), so the error names the setting.

    Private helper - single caller is build_frozen_chunk_encoder.
    Inputs: feature_cache. Output: none. Side effects: none.
    Exceptions: ValueError naming the cut or storage dtype.
    """
    if feature_cache is None:
        return
    if (
        feature_cache.cut is not FeatureCut.POOLED
        or feature_cache.storage_dtype is not _STORAGE_DTYPE
    ):
        raise ValueError(
            "the chunked model's feature cache must cut at the pooling and store "
            f"fp16, got cut {feature_cache.cut.value}, storage "
            f"{feature_cache.storage_dtype.value}"
        )


def _fingerprint_of(
    spec: FrozenEncoderSpec, text_encoder: TextEncoder, width: int
) -> FrozenStageFingerprint:
    """The fingerprint of the frozen stages: the text encoder's source,
    the whitening file's digest, mean pooling, the compute precision, the
    pooled width, fp16 storage and the pooled cut (build_fingerprint).

    Private helper - single caller is build_frozen_chunk_encoder.
    Inputs: spec, text_encoder, width (the pooling's output_dim).
    Output: FrozenStageFingerprint.
    Side effects: hashes the whitening stats file, when there is one.
    Exceptions: FileNotFoundError for a missing stats file.
    """
    enrichment = (
        None
        if spec.whitening_stats is None
        else TokenWhiteningSpec(spec.whitening_stats)
    )
    return build_fingerprint(
        text_encoder.source(),
        enrichment,
        _FROZEN_POOLING,
        spec.compute_precision,
        width,
        _STORAGE_DTYPE,
        PooledCutPoint(),
    )


def _require_current_chunker(spec: ChunkedModelSpec) -> None:
    """Raise unless spec.chunker_version is the code's version of
    spec.chunker (a checkpoint from another version chunks cards
    differently).

    Private helper - single caller is build_chunked_model.
    Inputs: spec. Output: none. Side effects: none.
    Exceptions: ValueError naming both versions.
    """
    current = chunker_of(spec.chunker).version
    if spec.chunker_version != current:
        raise ValueError(
            f"the model was specified for {spec.chunker.value} chunker version "
            f"{spec.chunker_version}; this code chunks at version {current}"
        )


def _fitting_statistics(
    spec: ChunkedModelSpec,
    encoder: FrozenChunkEncoder,
    statistics: KeyStatistics | None,
) -> tuple[KeyNormalizationSpec, KeyStatistics] | None:
    """spec's key normalization with statistics, checked: present
    exactly when spec has key normalization, and (when present) fitted
    under spec's chunker and version and encoder's frozen stages. The
    run's full check (holdout, snapshots) is
    KeyStatisticsStamp.require_fits, at assembly.

    Private helper - single caller is build_chunked_model.
    Inputs: spec, encoder, statistics.
    Output: (the normalization settings, the statistics), or None when
        the model has no key normalization.
    Side effects: none.
    Exceptions: ValueError naming every mismatch.
    """
    settings = spec.key_normalization
    if settings is None and statistics is None:
        return None
    if settings is None or statistics is None:
        raise ValueError(
            "key statistics must be given exactly when the model has key "
            "normalization"
        )

    # The statistics' stamp must name this model's chunker and stages
    stamp = statistics.stamp
    problems: list[str] = []
    if (stamp.chunker, stamp.chunker_version) != (spec.chunker, spec.chunker_version):
        problems.append(f"chunker {stamp.chunker.value} v{stamp.chunker_version}")
    if stamp.frozen_stages != encoder.fingerprint:
        problems.append(f"frozen stages {stamp.frozen_stages.describe()}")
    if problems:
        raise ValueError("the key statistics were fitted under " + "; ".join(problems))
    return settings, statistics


def _reader_of(spec: ReaderSpec, chunk_width: int) -> ChunkReader:
    """The ChunkReader spec names, reading chunk_width-wide chunks.

    Private helper - single caller is build_chunked_model.
    Inputs: spec, chunk_width. Output: ChunkReader (fresh parameters).
    Side effects: draws from torch's global RNG (the query reader).
    Exceptions: ValueError from the reader.
    """
    if isinstance(spec, MeanReaderSpec):
        return MeanChunkReader(chunk_width)
    if isinstance(spec, QueryReaderSpec):
        return QueryChunkReader(chunk_width, spec.num_queries)
    assert_never(spec)


def _head_of(spec: EmbeddingHeadSpec, input_dim: int) -> EmbeddingHead:
    """The EmbeddingHead spec names, from input_dim to spec.size. (The
    object path's scripts/run_training.py builds its heads from ModelSpec
    on its own; the two meet only in the head classes.)

    Private helper - single caller is build_chunked_model.
    Inputs: spec, input_dim. Output: EmbeddingHead (fresh parameters).
    Side effects: draws from torch's global RNG.
    Exceptions: ValueError from the head.
    """
    if isinstance(spec, LinearHeadSpec):
        return LinearEmbeddingHead(input_dim, spec.size)
    if isinstance(spec, ResidualMlpHeadSpec):
        return ResidualMlpEmbeddingHead(
            input_dim, spec.size, hidden_dim=spec.hidden_dim, num_blocks=spec.num_blocks
        )
    assert_never(spec)
