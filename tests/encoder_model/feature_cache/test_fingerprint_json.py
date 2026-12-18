"""Tests for FrozenStageFingerprint's JSON form."""

import json
from typing import Any, Callable

import pytest

from src.encoder_model.feature_cache.cut_point import TokenCutPoint
from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.encoder_model.feature_cache.frozen_stage_fingerprint import (
    FrozenStageFingerprint,
)
from src.encoder_model.text_encoder import TextEncoderSource
from tests.encoder_model.feature_cache.cache_fakes import fingerprint

_SOURCE = TextEncoderSource("org/model", "abc123", 384, (("dtype", "'fp16'"),))


@pytest.mark.parametrize(
    "stages",
    [
        fingerprint(768, FeatureStorageDtype.FP16, "fp16", source=_SOURCE),
        fingerprint(8, source=None),
        FrozenStageFingerprint(
            _SOURCE,
            "none",
            "none",
            "bf16",
            768,
            FeatureStorageDtype.FP32,
            TokenCutPoint(20),
        ),
        FrozenStageFingerprint(
            None, "none", "none", "fp32", 4, FeatureStorageDtype.FP32, TokenCutPoint()
        ),
    ],
)
def test_json_round_trips_to_an_equal_fingerprint(
    stages: FrozenStageFingerprint,
) -> None:
    again = FrozenStageFingerprint.from_json(stages.to_json())

    assert again == stages
    assert again.digest() == stages.digest()


@pytest.mark.parametrize(
    "change, problem",
    [
        (lambda fields: fields.pop("width"), "width"),
        (lambda fields: fields.update(width="8"), "width"),
        (lambda fields: fields.update(compute_precision="fp8"), "precision"),
        (lambda fields: fields.update(storage_dtype="int4"), "int4"),
        (lambda fields: fields.update(cut={"kind": "sideways"}), "cut kind"),
    ],
)
def test_malformed_json_is_refused(
    change: Callable[[dict[str, Any]], object], problem: str
) -> None:
    fields = json.loads(fingerprint(8, source=_SOURCE).to_json())
    change(fields)

    with pytest.raises(ValueError, match=problem):
        FrozenStageFingerprint.from_json(json.dumps(fields))


def test_text_that_is_not_json_is_refused() -> None:
    with pytest.raises(ValueError, match="not a frozen stage fingerprint"):
        FrozenStageFingerprint.from_json("{")
