"""KeyNormalization: chunk vectors centred (and optionally scaled) by
their key, at the front of the chunked model.

It aligns KeyStatistics to a run's KeyRegistry by key name, so the live
path and every checkpoint apply exactly what training applied. One rule
for ids without statistics: every registry id that has none, NO_KEY
included (held-out games' keys, keys unknown at embed time, whole-card
chunks, padding), gets the UnseenKeyPolicy.
"""

from dataclasses import replace

import torch
import torch.nn as nn

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.chunked.key_statistics import KeyStatistics, UnseenKeyPolicy


class KeyNormalization(nn.Module):
    """(vectors - centre[key]) / scale[key] per chunk, from fixed buffers
    indexed by KeyRegistry id. Never trained (buffers, not parameters);
    saved with the model's state."""

    def __init__(self, centres: torch.Tensor, scales: torch.Tensor) -> None:
        """Hold the buffers; use from_statistics to build them.

        Inputs: centres float32 [K, d], scales float32 [K, d] (ones where
            a key is not scaled), K = the registry's length.
        Output: none (constructor).
        Side effects: registers both as buffers.
        Exceptions: ValueError if either is not float32 [K, d] or their
            shapes differ.
        """
        super().__init__()
        if (
            centres.dim() != 2
            or centres.shape != scales.shape
            or centres.dtype != torch.float32
            or scales.dtype != torch.float32
        ):
            raise ValueError(
                f"key normalization needs float32 [K, d] centres and scales, got "
                f"{centres.dtype} {tuple(centres.shape)} and {scales.dtype} "
                f"{tuple(scales.shape)}"
            )
        self.centres: torch.Tensor
        self.scales: torch.Tensor
        self.register_buffer("centres", centres)
        self.register_buffer("scales", scales)

    @property
    def key_count(self) -> int:
        """K, the rows (the registry's length). Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return int(self.centres.shape[0])

    @property
    def width(self) -> int:
        """d. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return int(self.centres.shape[1])

    @classmethod
    def from_statistics(
        cls,
        statistics: KeyStatistics,
        registry: KeyRegistry,
        policy: UnseenKeyPolicy,
    ) -> "KeyNormalization":
        """Align statistics to registry ids by key name, filling every id
        without statistics (NO_KEY included) by policy.

        Inputs: statistics, registry (the run's), policy.
        Output: KeyNormalization with [len(registry), d] buffers (CPU).
        Side effects: none.
        Exceptions: none.

        Example:
            >>> normalization = KeyNormalization.from_statistics(
            ...     statistics, registry, UnseenKeyPolicy.GLOBAL_FALLBACK)
        """
        width = statistics.width
        centres = torch.zeros((len(registry), width), dtype=torch.float32)
        scales = torch.ones((len(registry), width), dtype=torch.float32)
        fallback_centre, fallback_scale = _fallbacks(statistics, policy)

        # NO_KEY (row 0) always takes the fallback; every other id its key's
        # statistics when fitted, else the fallback
        centres[KeyRegistry.NO_KEY] = fallback_centre
        scales[KeyRegistry.NO_KEY] = fallback_scale
        for key_id, name in enumerate(registry.names(), start=1):
            mean = statistics.means.get(name)
            if mean is None:
                centres[key_id] = fallback_centre
                scales[key_id] = fallback_scale
                continue
            centres[key_id] = mean
            if statistics.scales is not None:
                scales[key_id] = statistics.scales.per_key[name]
        return cls(centres, scales)

    def forward(self, batch: ChunkBatch) -> ChunkBatch:
        """batch with every chunk normalized by its key's buffers.

        Inputs: batch (on the buffers' device, width d, key ids < K; an id
            outside the buffers is torch's index error).
        Output: a new ChunkBatch (weights and key_ids unchanged).
        Side effects: none (autograd only).
        Exceptions: ValueError if the batch's width is not d.

        Example:
            >>> normalization(batch).vectors.shape == batch.vectors.shape
            True
        """
        if batch.width != self.width:
            raise ValueError(
                f"the batch's chunks are {batch.width} wide, the normalization's {self.width}"
            )
        key_rows = batch.key_ids.long()
        vectors = (batch.vectors - self.centres[key_rows]) / self.scales[key_rows]
        return replace(batch, vectors=vectors)


def _fallbacks(
    statistics: KeyStatistics, policy: UnseenKeyPolicy
) -> tuple[torch.Tensor, torch.Tensor]:
    """The (centre, scale) an id without statistics gets: the global mean
    and scale (GLOBAL_FALLBACK; scale 1 when statistics has no scales), or
    zeros and ones (RAW).

    Private helper - single consumer is KeyNormalization.from_statistics.
    Inputs: statistics, policy. Output: (float32 [d], float32 [d]).
    Side effects: none. Exceptions: none.
    """
    ones = torch.ones(statistics.width, dtype=torch.float32)
    if policy is UnseenKeyPolicy.RAW:
        return torch.zeros(statistics.width, dtype=torch.float32), ones
    if statistics.scales is None:
        return statistics.global_mean, ones
    return statistics.global_mean, statistics.scales.global_scale
