"""FrozenStageFingerprint: what produced a set of cached feature rows.

Two caches may share rows only when every stage before the cut, and the
precision it ran at, are the same. The fingerprint's digest names a row
set in the disk tier, and the cache checks its compute precision on every
call.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from src.encoder_model.feature_cache.cut_point import (
    CutPoint,
    PooledCutPoint,
    TokenCutPoint,
)
from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.encoder_model.precision import Precision, precision_of
from src.encoder_model.text_encoder import TextEncoderSource


@dataclass(frozen=True)
class FrozenStageFingerprint:
    """Everything that fixes a cached row's numbers, given its text.

    text_encoder: the text encoder's source, or None for one with no fixed
        source (no disk tier may use such a fingerprint).
    enrichment: the whitening stats file's sha256, or "none".
    pooling: the pooling kind, e.g. "mean".
    compute_precision: the autocast the frozen stages run under.
    width: the cached rows' width.
    storage_dtype: the dtype rows are stored in.
    cut: where the pipeline is cut (pooled by default). A token cut's rows
        come before the enrichment and pooling, so it must say "none"
        for both. Written into the digest only for a token cut, so every
        pooled row set keeps the digest it had before cuts existed.
    """

    text_encoder: TextEncoderSource | None
    enrichment: str
    pooling: str
    compute_precision: Precision
    width: int
    storage_dtype: FeatureStorageDtype
    cut: CutPoint = PooledCutPoint()

    def __post_init__(self) -> None:
        """Inputs: none (checks self). Output: none. Side effects: none.
        Exceptions: ValueError if a token cut names an enrichment or a
            pooling (its rows do not depend on them)."""
        if isinstance(self.cut, TokenCutPoint) and (
            self.enrichment != "none" or self.pooling != "none"
        ):
            raise ValueError(
                "a token cut's fingerprint has enrichment and pooling 'none': "
                "its rows come before them"
            )

    def digest(self) -> str:
        """The sha256 hex of this fingerprint's canonical JSON: equal
        fingerprints always give equal digests.

        Inputs: none. Output: str (64 hex characters). Side effects: none.
        Exceptions: none.

        Example:
            >>> len(fingerprint.digest())
            64
        """
        canonical = json.dumps(
            self._as_mapping(), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def describe(self) -> str:
        """One readable line, stored beside the row set on disk.

        Inputs: none. Output: str. Side effects: none. Exceptions: none.

        Example:
            >>> fingerprint.describe()
            'answerdotai/ModernBERT-base@8949b90 len=384 mean fp16 -> 768 fp32'
        """
        source = self.text_encoder
        encoder = "no source"
        if source is not None:
            revision = (source.revision or "local")[:7]
            encoder = f"{source.checkpoint}@{revision} len={source.max_length}"
        enrichment = (
            "" if self.enrichment == "none" else f" whitened {self.enrichment[:7]}"
        )
        cut = "" if isinstance(self.cut, PooledCutPoint) else f" {self.cut.describe()}"
        return (
            f"{encoder}{enrichment} {self.pooling} {self.compute_precision} "
            f"-> {self.width} {self.storage_dtype.value}{cut}"
        )

    def to_json(self) -> str:
        """Every field as one JSON object (the cut always included, as
        {"kind": "pooled"} or {"kind": "tokens", "layer": k}), read back by
        from_json to an equal fingerprint.

        Inputs: none. Output: str. Side effects: none. Exceptions: none.

        Example:
            >>> FrozenStageFingerprint.from_json(fingerprint.to_json()) == fingerprint
            True
        """
        # The digest's fields, with the cut always present and structured
        fields = self._as_mapping()
        layer = self.cut.layer if isinstance(self.cut, TokenCutPoint) else None
        fields["cut"] = (
            {"kind": "pooled"}
            if isinstance(self.cut, PooledCutPoint)
            else {"kind": "tokens", "layer": layer}
        )
        return json.dumps(fields, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "FrozenStageFingerprint":
        """A fingerprint to_json wrote.

        Inputs: text. Output: FrozenStageFingerprint.
        Side effects: none.
        Exceptions: ValueError for malformed JSON, a missing or wrongly
            typed field, an unknown precision, storage dtype or cut kind.

        Example:
            >>> FrozenStageFingerprint.from_json(text).pooling
            'mean'
        """
        try:
            fields = json.loads(text)
            result = cls(
                text_encoder=_source_of(fields["text_encoder"]),
                enrichment=_text_field(fields, "enrichment"),
                pooling=_text_field(fields, "pooling"),
                compute_precision=precision_of(fields["compute_precision"]),
                width=_integer_field(fields, "width"),
                storage_dtype=FeatureStorageDtype(fields["storage_dtype"]),
                cut=_cut_of(fields["cut"]),
            )
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"not a frozen stage fingerprint: {error}") from error
        return result

    def _as_mapping(self) -> dict[str, object]:
        """Every field as JSON-ready plain values.

        Private helper - consumers are digest and to_json.
        Inputs: none. Output: dict. Side effects: none. Exceptions: none.
        """
        source = self.text_encoder
        result: dict[str, object] = {
            "text_encoder": (
                None
                if source is None
                else {
                    "checkpoint": source.checkpoint,
                    "revision": source.revision,
                    "max_length": source.max_length,
                    "model_kwargs": [list(pair) for pair in source.model_kwargs],
                }
            ),
            "enrichment": self.enrichment,
            "pooling": self.pooling,
            "compute_precision": self.compute_precision,
            "width": self.width,
            "storage_dtype": self.storage_dtype.value,
        }
        # Only a token cut adds a key, so pooled digests never change
        if not isinstance(self.cut, PooledCutPoint):
            result["cut"] = self.cut.describe()
        return result


def _source_of(value: Any) -> TextEncoderSource | None:
    """A text encoder source from _as_mapping's form (None stays None).

    Private helper - single consumer is FrozenStageFingerprint.from_json.
    Inputs: value. Output: TextEncoderSource or None. Side effects: none.
    Exceptions: KeyError or TypeError for a malformed value.
    """
    if value is None:
        return None
    revision = value["revision"]
    if revision is not None and not isinstance(revision, str):
        raise TypeError(f"revision must be a string or null, got {revision!r}")
    pairs = value["model_kwargs"]
    if not all(
        isinstance(pair, list)
        and len(pair) == 2
        and all(isinstance(part, str) for part in pair)
        for pair in pairs
    ):
        raise TypeError(
            f"model_kwargs must be [name, text] string pairs, got {pairs!r}"
        )
    return TextEncoderSource(
        checkpoint=_text_field(value, "checkpoint"),
        revision=revision,
        max_length=_integer_field(value, "max_length"),
        model_kwargs=tuple((name, text) for name, text in pairs),
    )


def _cut_of(value: Any) -> CutPoint:
    """A cut point from to_json's {"kind": ...} form.

    Private helper - single consumer is FrozenStageFingerprint.from_json.
    Inputs: value. Output: CutPoint. Side effects: none.
    Exceptions: ValueError for an unknown kind; KeyError or TypeError for
        a malformed value.
    """
    kind = value["kind"]
    if kind == "pooled":
        return PooledCutPoint()
    if kind == "tokens":
        layer = value["layer"]
        return TokenCutPoint(None if layer is None else _integer_field(value, "layer"))
    raise ValueError(f"{kind!r} is not a cut kind")


def _text_field(fields: Any, name: str) -> str:
    """fields[name], which must be a string.

    Private helper - consumers are from_json and _source_of.
    Inputs: fields, name. Output: str. Side effects: none.
    Exceptions: KeyError if absent; TypeError if not a string.
    """
    value = fields[name]
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {value!r}")
    return value


def _integer_field(fields: Any, name: str) -> int:
    """fields[name], which must be an int (not a bool).

    Private helper - consumers are from_json, _source_of and _cut_of.
    Inputs: fields, name. Output: int. Side effects: none.
    Exceptions: KeyError if absent; TypeError if not an int.
    """
    value = fields[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return value
