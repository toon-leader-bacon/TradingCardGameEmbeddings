"""FrozenChunkEncoder: chunk texts -> frozen pooled vectors.

The existing frozen stages with no head: the text encoder, the optional
token enrichment (whitening) and the pooling, through a FrozenFeatureCache
at the pooled cut when one is given. X's build and the chunked model's
live path both encode through it: every vector runs at the fingerprint's
compute precision (whatever autocast the caller is in) and is rounded
through its storage dtype.

Same text, same vector holds exactly only through a shared cache. A
padded text encoder's output depends slightly on its batch (ModernBERT
at fp16: about 0.2% relative, from the batch's padding length); the
cache keeps a text's first encode, so every later lookup returns that
row. Without a cache, two calls agree to that tolerance, not bit for
bit.
"""

from typing import Sequence

import torch

from src.encoder_model.enrichment.token_enrichment import TokenEnrichment
from src.encoder_model.feature_cache.cut_point import PooledCutPoint
from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.encoder_model.feature_cache.frozen_feature_cache import FrozenFeatureCache
from src.encoder_model.feature_cache.frozen_stage_fingerprint import (
    FrozenStageFingerprint,
)
from src.encoder_model.pipeline_cut import PooledCut
from src.encoder_model.pooling.token_pooling import TokenPooling
from src.encoder_model.precision import autocast_on, parameter_device
from src.encoder_model.text_encoder import TextEncoder

# Texts per frozen-stage call: bounds one call's token states and the
# cache's miss batch, whatever the number of texts asked for
_ENCODE_BLOCK_TEXTS = 2048

# The dtype encode returns (X's table dtype)
CHUNK_VECTOR_DTYPE = torch.float16

# The one storage dtype whose rows CHUNK_VECTOR_DTYPE holds exactly: any
# other would be rounded (and possibly overflowed) a second time
_STORAGE_DTYPE = FeatureStorageDtype.FP16

# The fingerprint's enrichment label for "no enrichment"
_NO_ENRICHMENT = "none"


class FrozenChunkEncoder:
    """The frozen stages before the head, for chunk texts. Not an
    nn.Module: its stages are frozen, never trained and never saved in a
    checkpoint's weights (a checkpoint rebuilds them from its spec), and
    a model's .to() does not move them. They run wherever they are
    (stage_device); encode copies the result to the caller's device.
    """

    def __init__(
        self,
        text_encoder: TextEncoder,
        enrichment: TokenEnrichment | None,
        pooling: TokenPooling,
        fingerprint: FrozenStageFingerprint,
        cache: FrozenFeatureCache[torch.Tensor] | None,
    ) -> None:
        """Inputs: the frozen stages, the fingerprint naming them (from
            the same model config), and an optional cache of their output.
        Output: none (constructor).
        Side effects: puts the stages in eval mode.
        Exceptions: ValueError if a stage has a parameter that requires
            grad, the fingerprint's cut is not the pooled cut, its storage
            dtype is not fp16, the text encoder's source, the
            enrichment's presence or the pooling's width disagrees with the
            fingerprint, or the cache's fingerprint is not this one.

        Example:
            >>> encoder = FrozenChunkEncoder(text_encoder, whitening, MeanPooling(768),
            ...                              fingerprint, cache)
        """
        # Validate: frozen stages that match the fingerprint and the cache
        _require_matching_parts(text_encoder, enrichment, pooling, fingerprint, cache)
        self._text_encoder = text_encoder
        self._stages = tuple(
            stage for stage in (text_encoder, enrichment, pooling) if stage is not None
        )
        self._cut = PooledCut(text_encoder, enrichment, pooling)
        self._cut.check_frozen()
        self._cut.keep_cached_stages_in_eval()
        self._fingerprint = fingerprint
        self._cache = cache

    @property
    def fingerprint(self) -> FrozenStageFingerprint:
        """What fixes every vector this encoder returns. Inputs: none.
        Output: FrozenStageFingerprint. Side effects: none.
        Exceptions: none."""
        return self._fingerprint

    @property
    def stage_device(self) -> torch.device:
        """Where the frozen stages run: the text encoder's parameters'
        device, read on every call (the CPU for an encoder without
        parameters). Inputs: none. Output: torch.device.
        Side effects: none. Exceptions: none."""
        return parameter_device(self._text_encoder)

    @property
    def stage_bytes(self) -> int:
        """The frozen stages' parameter and buffer bytes, wherever they
        are (the run counts them against its budget when they are on its
        device). Inputs: none. Output: int >= 0. Side effects: none.
        Exceptions: none.

        Example:
            >>> encoder.stage_bytes // 2**20
            285
        """
        return sum(
            tensor.numel() * tensor.element_size()
            for stage in self._stages
            for tensor in (*stage.parameters(), *stage.buffers())
        )

    @property
    def output_dim(self) -> int:
        """d, the vectors' width (the fingerprint's). Inputs: none.
        Output: int. Side effects: none. Exceptions: none."""
        return self._fingerprint.width

    def encode(
        self,
        texts: Sequence[str],
        device: torch.device,
        cacheable: Sequence[bool] | None = None,
        durable: bool | None = None,
    ) -> torch.Tensor:
        """One frozen pooled vector per text, in texts' order.

        Encoded on stage_device in blocks of _ENCODE_BLOCK_TEXTS, under
        no_grad and exactly the fingerprint's compute precision (whatever
        autocast the caller is in); through the cache when there is one
        (its misses are encoded and offered to it).

        Inputs: texts (any number, duplicates allowed); device (where the
            result goes, whatever stage_device is); cacheable (parallel to texts:
            False for a text of a do-not-cache card, encoded but never
            stored; None: all cacheable); durable (whether the cache's
            misses go to its disk tier; None: the cache's default). Both
            are ignored without a cache.
        Output: CHUNK_VECTOR_DTYPE [len(texts), output_dim] on device,
            each row rounded through the fingerprint's storage dtype (fp16,
            so the row is exactly the stored one).
        Side effects: runs the frozen stages on texts the cache lacks; the
            cache may store them.
        Exceptions: ValueError if cacheable's length is not texts';
            whatever the stages or the cache raise.

        Example:
            >>> encoder.encode(['"cost":1', '"name":"Bolt"'], torch.device("cuda")).shape
            torch.Size([2, 768])
        """
        result = torch.empty(
            (len(texts), self.output_dim), dtype=CHUNK_VECTOR_DTYPE, device=device
        )

        # Validate inputs
        if cacheable is not None and len(cacheable) != len(texts):
            raise ValueError(
                f"cacheable has {len(cacheable)} flags for {len(texts)} texts"
            )

        # Encode block by block where the stages are, writing each into
        # the result on the caller's device
        stage_device = self.stage_device
        precision = self._fingerprint.compute_precision
        with torch.no_grad(), autocast_on(stage_device, precision):
            for start in range(0, len(texts), _ENCODE_BLOCK_TEXTS):
                end = start + _ENCODE_BLOCK_TEXTS
                block = list(texts[start:end])
                block_cacheable = None if cacheable is None else cacheable[start:end]
                vectors = self._block_vectors(
                    block, stage_device, block_cacheable, durable
                )
                result[start : start + len(block)] = vectors.to(
                    device=device, dtype=CHUNK_VECTOR_DTYPE
                )
        return result

    def _block_vectors(
        self,
        texts: list[str],
        stage_device: torch.device,
        cacheable: Sequence[bool] | None,
        durable: bool | None,
    ) -> torch.Tensor:
        """One block's vectors: the cache's (hits and rounded misses), or
        the live stages' output rounded through the storage dtype.

        Private helper - single consumer is encode.
        Inputs: texts (non-empty), stage_device (where the stages run),
            cacheable, durable (as encode).
        Output: float32 [len(texts), d] on stage_device.
        Side effects: as encode. Exceptions: as encode.
        """
        if self._cache is None:
            storage = self._fingerprint.storage_dtype.torch_dtype
            live = self._cut.encode_before_cut(texts)
            return live.to(storage).to(torch.float32)
        return self._cache.features(
            texts,
            self._cut.encode_before_cut,
            stage_device,
            durable=durable,
            cacheable=cacheable,
        )


def _require_matching_parts(
    text_encoder: TextEncoder,
    enrichment: TokenEnrichment | None,
    pooling: TokenPooling,
    fingerprint: FrozenStageFingerprint,
    cache: FrozenFeatureCache[torch.Tensor] | None,
) -> None:
    """Raise unless the parts describe the fingerprint: a pooled cut, fp16
    storage, the text encoder's source, enrichment
    present exactly when the fingerprint names one, the pooling's width,
    the cache's fingerprint.

    Private helper - single consumer is FrozenChunkEncoder.__init__.
    Inputs: as the constructor. Output: none. Side effects: none.
    Exceptions: ValueError naming every disagreement.
    """
    problems: list[str] = []
    if not isinstance(fingerprint.cut, PooledCutPoint):
        problems.append(
            f"the fingerprint's cut is {fingerprint.cut}, not the pooled cut"
        )
    if fingerprint.storage_dtype is not _STORAGE_DTYPE:
        problems.append(
            f"storage dtype {fingerprint.storage_dtype.value} would be rounded "
            f"again into {CHUNK_VECTOR_DTYPE} (use {_STORAGE_DTYPE.value})"
        )
    if text_encoder.source() != fingerprint.text_encoder:
        problems.append("the text encoder's source is not the fingerprint's")
    if (enrichment is None) != (fingerprint.enrichment == _NO_ENRICHMENT):
        problems.append(
            f"enrichment is {'absent' if enrichment is None else 'present'}, but the "
            f"fingerprint's is {fingerprint.enrichment!r}"
        )
    if pooling.output_dim != fingerprint.width:
        problems.append(
            f"the pooling's width {pooling.output_dim} is not the fingerprint's "
            f"{fingerprint.width}"
        )
    if cache is not None and cache.fingerprint != fingerprint:
        problems.append("the cache was built for another fingerprint")
    if problems:
        raise ValueError(
            "the frozen chunk encoder's parts disagree: " + "; ".join(problems)
        )
