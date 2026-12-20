"""Tests for the resident run config's `model:` section."""

import copy
from pathlib import Path
from typing import Any

import pytest

from src.data_refinement.card_chunking.frontier_depth import FIELD_DEPTH, ROOT_DEPTH

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.encoder_model.chunked.context_stages import NoContextSpec
from src.encoder_model.chunked.key_statistics import UnseenKeyPolicy
from src.encoder_model.group_attention_spec import GroupAttentionSpec
from src.training.config_parsing.chunked_model_parsing import (
    model_config_of,
    parse_chunked_model,
)
from src.training.config_parsing.config_section import ConfigSection
from src.training.resident.chunked_model_spec import (
    ChunkedModelSpec,
    FrozenEncoderSpec,
    KeyNormalizationSpec,
    LinearHeadSpec,
    MeanReaderSpec,
    QueryReaderSpec,
    ResidualMlpHeadSpec,
)

# A value meaning "remove this key" for _with
_ABSENT = object()

_SECTION: dict[str, Any] = {
    "chunker": "field",
    "frozen": {
        "text_encoder": "answerdotai/ModernBERT-base",
        "whitening_stats": "data/whitening/tokens.pt",
        "compute_precision": "fp16",
    },
    "key_normalization": {"statistics": "data/key_statistics/run.pt"},
    "reader": {"kind": "query", "num_queries": 8},
    "head": {"kind": "residual_mlp", "size": 256},
    "context": {"kind": "none"},
}


def _parse(raw: dict[str, Any]) -> ChunkedModelSpec:
    return parse_chunked_model(ConfigSection(raw, "model"))


def _with(path: list[str], value: Any) -> dict[str, Any]:
    raw = copy.deepcopy(_SECTION)
    target = raw
    for key in path[:-1]:
        target = target[key]
    if value is _ABSENT:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return raw


class TestParse:
    def test_a_full_section(self) -> None:
        assert _parse(_SECTION) == ChunkedModelSpec(
            chunker=ChunkerKind.FIELD,
            chunker_version=1,
            frozen=FrozenEncoderSpec(
                "answerdotai/ModernBERT-base", Path("data/whitening/tokens.pt"), "fp16"
            ),
            key_normalization=KeyNormalizationSpec(
                Path("data/key_statistics/run.pt"), UnseenKeyPolicy.GLOBAL_FALLBACK
            ),
            reader=QueryReaderSpec(8),
            head=ResidualMlpHeadSpec(256, 512, 3),
            context=NoContextSpec(),
        )

    def test_optional_parts_absent(self) -> None:
        raw = _with(["key_normalization"], _ABSENT)
        del raw["frozen"]["whitening_stats"]

        spec = _parse(raw)

        assert spec.key_normalization is None
        assert spec.frozen.whitening_stats is None

    def test_a_mean_reader_and_a_linear_head(self) -> None:
        raw = _with(["reader"], {"kind": "mean"})
        raw["head"] = {"kind": "linear_projection", "size": 64}

        spec = _parse(raw)

        assert (spec.reader, spec.head) == (MeanReaderSpec(), LinearHeadSpec(64))

    def test_a_pinned_chunker_version_is_kept(self) -> None:
        assert _parse(_with(["chunker_version"], 7)).chunker_version == 7

    def test_the_canonical_depth_defaults_to_the_fields(self) -> None:
        assert _parse(_SECTION).canonical_depth == FIELD_DEPTH

    def test_a_canonical_depth_is_read(self) -> None:
        raw = _with(["canonical_depth"], 0)
        raw["chunker"] = "tree"

        assert _parse(raw).canonical_depth == ROOT_DEPTH

    def test_whole_cards_under_the_field_chunker_are_refused(self) -> None:
        with pytest.raises(ValueError, match="canonical_depth 0.*no root"):
            _parse(_with(["canonical_depth"], 0))


class TestRefuses:
    @pytest.mark.parametrize(
        "path, value, problem",
        [
            (["chunker"], "sentence", "model.chunker"),
            (["frozen", "compute_precision"], "fp8", "model.frozen.compute_precision"),
            (["frozen", "typo"], 1, "typo"),
            (["key_normalization", "unseen_keys"], "zero", "unseen_keys"),
            (["reader"], {"kind": "query"}, "num_queries"),
            (["reader"], {"kind": "query", "num_queries": 0}, "num_queries"),
            (
                ["head"],
                {"kind": "linear_projection", "size": 8, "hidden_dim": 4},
                "hidden_dim",
            ),
            (["head"], {"kind": "tiny", "size": 8}, "tiny"),
            (
                ["context"],
                {"kind": "group_attention", "num_heads": 3},
                "model.context.*divides",
            ),
            (["context"], {"kind": "group_attention", "num_heads": 0}, "num_heads"),
            (["context"], {"kind": "none", "num_heads": 2}, "num_heads"),
            (["extra"], 1, "extra"),
            (["context"], _ABSENT, "context"),
            (["canonical_depth"], -2, "model.canonical_depth"),
        ],
    )
    def test_a_bad_section(self, path: list[str], value: Any, problem: str) -> None:
        with pytest.raises(ValueError, match=problem):
            _parse(_with(path, value))


class TestModelConfigOf:
    @pytest.mark.parametrize(
        "raw",
        [
            _SECTION,
            _with(["key_normalization"], {"statistics": "s.pt", "unseen_keys": "raw"}),
            _with(["reader"], {"kind": "mean"}),
            _with(["head"], {"kind": "linear_projection", "size": 3}),
            _with(["context"], {"kind": "group_attention", "num_heads": 8}),
            _with(["context"], {"kind": "group_attention"}),
        ],
    )
    def test_it_parses_back_to_an_equal_spec(self, raw: dict[str, Any]) -> None:
        spec = _parse(raw)

        assert _parse(model_config_of(spec)) == spec

    def test_a_group_attention_spec_is_written_with_its_fields(self) -> None:
        spec = _parse(_SECTION)
        written = model_config_of(
            ChunkedModelSpec(
                spec.chunker,
                spec.chunker_version,
                spec.frozen,
                None,
                spec.reader,
                spec.head,
                GroupAttentionSpec(num_heads=8),
            )
        )

        assert written["context"] == {
            "kind": "group_attention",
            "num_layers": 2,
            "num_heads": 8,
            "ffn_dim": 1024,
            "dropout": 0.1,
            "norm_first": True,
        }
