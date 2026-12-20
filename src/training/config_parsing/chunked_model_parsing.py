"""A resident run config's `model:` section <-> ChunkedModelSpec
(../resident/chunked_model_spec.py). The one home of that shape: the
parser reads a run config's section and a checkpoint's model_spec.yaml,
and model_config_of writes the same shape back.

    model:
      chunker: field                       # a ChunkerKind
      chunker_version: 1                   # optional: the code's when absent
      canonical_depth: 1                   # optional: 1 (fields, the default) or 0 (whole card)
      frozen:
        text_encoder: answerdotai/ModernBERT-base
        whitening_stats: data/whitening/modernbert_tokens.pt   # optional
        compute_precision: fp16
      key_normalization:                   # optional: none when absent
        statistics: data/key_statistics/run.pt
        unseen_keys: global_fallback       # optional (the default)
      reader: {kind: query, num_queries: 8}                    # or {kind: mean}
      head: {kind: residual_mlp, size: 256, hidden_dim: 512, num_blocks: 3}
                                           # or {kind: linear_projection, size: 256}
      context: {kind: none}                # or {kind: group_attention, num_layers: 2, num_heads: 4,
                                           #     ffn_dim: 1024, dropout: 0.1, norm_first: true}
"""

from dataclasses import asdict
from pathlib import Path
from typing import Callable, assert_never

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    depth_value_of,
    frontier_depth_of,
)
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.encoder_model.chunked.context_stages import ContextStageSpec, NoContextSpec
from src.encoder_model.chunked.key_statistics import UnseenKeyPolicy
from src.encoder_model.group_attention_spec import GroupAttentionSpec
from src.encoder_model.precision import precision_of
from src.training.config_parsing.config_section import (
    ConfigSection,
    choice_of,
    construct_at,
    parse_by_kind,
)
from src.training.config_parsing.model_parsing import parse_group_attention
from src.training.model_spec import EmbeddingHeadKind
from src.training.resident.chunked_model_spec import (
    ChunkedModelSpec,
    EmbeddingHeadSpec,
    FrozenEncoderSpec,
    KeyNormalizationSpec,
    LinearHeadSpec,
    MeanReaderSpec,
    QueryReaderSpec,
    ReaderSpec,
    ResidualMlpHeadSpec,
)

# The reader and context kinds' config names (the heads use EmbeddingHeadKind)
_MEAN_READER = "mean"
_QUERY_READER = "query"
_NO_CONTEXT = "none"
_GROUP_ATTENTION = "group_attention"


def parse_chunked_model(section: ConfigSection) -> ChunkedModelSpec:
    """{"chunker", ["chunker_version"], ["canonical_depth"], "frozen",
    ["key_normalization"],
    "reader", "head", "context"} -> ChunkedModelSpec.

    Inputs: section ("model", or a model_spec.yaml's whole mapping).
    Output: ChunkedModelSpec (chunker_version the code's when absent).
    Side effects: none (paths are not opened).
    Exceptions: ValueError, naming the key's location, for an unknown or
        unread key, an unknown chunker, precision, policy, reader, head or
        context kind, or an invalid value.

    Example:
        >>> parse_chunked_model(ConfigSection(raw["model"], "model")).chunker
        <ChunkerKind.FIELD: 'field'>
    """
    # Chunking: the kind, and the version the code chunks it at unless pinned
    chunker = choice_of(
        section.required("chunker", str), ChunkerKind, section.location_of("chunker")
    )
    chunker_version = section.optional(
        "chunker_version", int, chunker_of(chunker).version
    )
    canonical_depth = construct_at(
        section.location_of("canonical_depth"),
        lambda: frontier_depth_of(
            section.optional("canonical_depth", int, depth_value_of(FIELD_DEPTH))
        ),
    )

    # The frozen stages and the optional key normalization
    frozen = _parse_frozen(section.required_section("frozen"))
    key_normalization = None
    if section.has("key_normalization"):
        key_normalization = _parse_key_normalization(
            section.required_section("key_normalization")
        )

    # The trained stages, each a {kind: ...} section
    reader = parse_by_kind(section.required_section("reader"), _READER_PARSERS)
    head = parse_by_kind(section.required_section("head"), _HEAD_PARSERS)
    context = parse_by_kind(section.required_section("context"), _CONTEXT_PARSERS)
    section.reject_unread_keys()
    # The spec's own check pairs the context with the head's width
    return construct_at(
        section.location_of("context"),
        lambda: ChunkedModelSpec(
            chunker,
            chunker_version,
            frozen,
            key_normalization,
            reader,
            head,
            context,
            canonical_depth,
        ),
    )


def model_config_of(spec: ChunkedModelSpec) -> dict[str, object]:
    """spec as plain values in the `model:` shape (chunker_version
    included), which parse_chunked_model reads back to an equal spec.

    Inputs: spec. Output: dict of str, int, float, bool, lists and dicts
        only (YAML-ready). Side effects: none. Exceptions: none.

    Example:
        >>> parse_chunked_model(ConfigSection(model_config_of(spec), "model")) == spec
        True
    """
    result: dict[str, object] = {
        "chunker": spec.chunker.value,
        "chunker_version": spec.chunker_version,
        "canonical_depth": depth_value_of(spec.canonical_depth),
        "frozen": _frozen_config(spec.frozen),
        "reader": _reader_config(spec.reader),
        "head": _head_config(spec.head),
        "context": _context_config(spec.context),
    }
    # Key normalization is written only when the model has it
    normalization = spec.key_normalization
    if normalization is not None:
        result["key_normalization"] = {
            "statistics": normalization.statistics.as_posix(),
            "unseen_keys": normalization.unseen_keys.value,
        }
    return result


def _parse_frozen(section: ConfigSection) -> FrozenEncoderSpec:
    """`model.frozen: {text_encoder, [whitening_stats], compute_precision}`
    -> FrozenEncoderSpec.

    Private helper - single caller is parse_chunked_model.
    Inputs: section. Output: FrozenEncoderSpec. Side effects: none.
    Exceptions: ValueError for a missing, unknown or unread key, or a
        precision other than fp32, fp16 or bf16.
    """
    text_encoder = section.required("text_encoder", str)
    whitening_stats = None
    if section.has("whitening_stats"):
        whitening_stats = Path(section.required("whitening_stats", str))
    precision_text = section.required("compute_precision", str)
    precision = construct_at(
        section.location_of("compute_precision"), lambda: precision_of(precision_text)
    )
    section.reject_unread_keys()
    return FrozenEncoderSpec(text_encoder, whitening_stats, precision)


def _parse_key_normalization(section: ConfigSection) -> KeyNormalizationSpec:
    """`model.key_normalization: {statistics, [unseen_keys]}` ->
    KeyNormalizationSpec.

    Private helper - single caller is parse_chunked_model.
    Inputs: section. Output: KeyNormalizationSpec. Side effects: none.
    Exceptions: ValueError for a missing or unread key or an unknown
        policy.
    """
    statistics = Path(section.required("statistics", str))
    unseen_keys = section.optional_choice(
        "unseen_keys", UnseenKeyPolicy, KeyNormalizationSpec.unseen_keys
    )
    section.reject_unread_keys()
    return KeyNormalizationSpec(statistics, unseen_keys)


def _parse_query_reader(section: ConfigSection) -> QueryReaderSpec:
    """`{kind: query, num_queries}` -> QueryReaderSpec (parse_by_kind
    rejects other keys).

    Private helper - consumer is _READER_PARSERS.
    Inputs: section (kind already read). Output: QueryReaderSpec.
    Side effects: none. Exceptions: ValueError for a missing or invalid
        num_queries.
    """
    num_queries = section.required("num_queries", int)
    return construct_at(section.where, lambda: QueryReaderSpec(num_queries))


def _parse_linear_head(section: ConfigSection) -> LinearHeadSpec:
    """`{kind: linear_projection, size}` -> LinearHeadSpec.

    Private helper - consumer is _HEAD_PARSERS.
    Inputs: section (kind already read). Output: LinearHeadSpec.
    Side effects: none. Exceptions: ValueError for a missing or invalid
        size.
    """
    size = section.required("size", int)
    return construct_at(section.where, lambda: LinearHeadSpec(size))


def _parse_residual_mlp_head(section: ConfigSection) -> ResidualMlpHeadSpec:
    """`{kind: residual_mlp, size, [hidden_dim], [num_blocks]}` ->
    ResidualMlpHeadSpec.

    Private helper - consumer is _HEAD_PARSERS.
    Inputs: section (kind already read). Output: ResidualMlpHeadSpec.
    Side effects: none. Exceptions: ValueError for a missing or invalid
        value.
    """
    size = section.required("size", int)
    hidden_dim = section.optional("hidden_dim", int, ResidualMlpHeadSpec.hidden_dim)
    num_blocks = section.optional("num_blocks", int, ResidualMlpHeadSpec.num_blocks)
    return construct_at(
        section.where, lambda: ResidualMlpHeadSpec(size, hidden_dim, num_blocks)
    )


def _frozen_config(spec: FrozenEncoderSpec) -> dict[str, object]:
    """spec in the `model.frozen:` shape (whitening_stats only when set).

    Private helper - single consumer is model_config_of.
    Inputs: spec. Output: dict. Side effects: none. Exceptions: none.
    """
    result: dict[str, object] = {
        "text_encoder": spec.text_encoder,
        "compute_precision": spec.compute_precision,
    }
    if spec.whitening_stats is not None:
        result["whitening_stats"] = spec.whitening_stats.as_posix()
    return result


def _reader_config(spec: ReaderSpec) -> dict[str, object]:
    """spec in the `model.reader:` shape.

    Private helper - single consumer is model_config_of.
    Inputs: spec. Output: dict. Side effects: none. Exceptions: none.
    """
    if isinstance(spec, MeanReaderSpec):
        return {"kind": _MEAN_READER}
    if isinstance(spec, QueryReaderSpec):
        return {"kind": _QUERY_READER, "num_queries": spec.num_queries}
    assert_never(spec)


def _head_config(spec: EmbeddingHeadSpec) -> dict[str, object]:
    """spec in the `model.head:` shape.

    Private helper - single consumer is model_config_of.
    Inputs: spec. Output: dict. Side effects: none. Exceptions: none.
    """
    if isinstance(spec, LinearHeadSpec):
        return {"kind": EmbeddingHeadKind.LINEAR_PROJECTION.value, "size": spec.size}
    if isinstance(spec, ResidualMlpHeadSpec):
        return {
            "kind": EmbeddingHeadKind.RESIDUAL_MLP.value,
            "size": spec.size,
            "hidden_dim": spec.hidden_dim,
            "num_blocks": spec.num_blocks,
        }
    assert_never(spec)


def _context_config(spec: ContextStageSpec) -> dict[str, object]:
    """spec in the `model.context:` shape.

    Private helper - single consumer is model_config_of.
    Inputs: spec. Output: dict. Side effects: none. Exceptions: none.
    """
    if isinstance(spec, NoContextSpec):
        return {"kind": _NO_CONTEXT}
    if isinstance(spec, GroupAttentionSpec):
        return {"kind": _GROUP_ATTENTION, **asdict(spec)}
    assert_never(spec)


# Each kind's parser, by its config name (parse_by_kind refuses other keys)
_READER_PARSERS: dict[str, Callable[[ConfigSection], ReaderSpec]] = {
    _MEAN_READER: lambda section: MeanReaderSpec(),
    _QUERY_READER: _parse_query_reader,
}
_HEAD_PARSERS: dict[str, Callable[[ConfigSection], EmbeddingHeadSpec]] = {
    EmbeddingHeadKind.LINEAR_PROJECTION.value: _parse_linear_head,
    EmbeddingHeadKind.RESIDUAL_MLP.value: _parse_residual_mlp_head,
}
_CONTEXT_PARSERS: dict[str, Callable[[ConfigSection], ContextStageSpec]] = {
    _NO_CONTEXT: lambda section: NoContextSpec(),
    _GROUP_ATTENTION: parse_group_attention,
}
