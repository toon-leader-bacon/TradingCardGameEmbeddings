"""ChunkReader: a card's weighted set of chunk vectors -> one vector, the
embedding head's input. The chunked model's pluggable first layer
(Strategy).

Every reader ignores chunk order, honours the weights (0 excludes a
chunk, between 0 and 1 down-weights it) and gives a finite output for a
card whose weights are all 0.
"""

from abc import ABC, abstractmethod

import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.fixed_width_stage import FixedWidthStage
from src.encoder_model.pooling.query_pooling import pool_by_queries

# The mean reader's divisor floor: a card whose weights sum to 0 reads as
# zeros rather than 0 / 0
_SMALLEST_TOTAL_WEIGHT = 1e-12


class ChunkReader(FixedWidthStage, ABC):
    """input_dim: the chunk vectors' width d. output_dim: the head's
    input width."""

    @abstractmethod
    def forward(self, batch: ChunkBatch) -> torch.Tensor:
        """Inputs: batch (width input_dim).
        Output: [batch.card_count, output_dim], float32 (or the active
            autocast's dtype, for ops autocast lowers).
        Side effects: autograd only. Exceptions: none beyond torch's."""


class MeanChunkReader(ChunkReader):
    """The weight-normalized mean of a card's chunk vectors (zeros for a
    card whose weights are all 0). output_dim = input_dim; no
    parameters."""

    def __init__(self, input_dim: int) -> None:
        """Inputs: input_dim (>= 1). Output: none (constructor).
        Side effects: none. Exceptions: ValueError if input_dim < 1.

        Example:
            >>> MeanChunkReader(768).output_dim
            768
        """
        super().__init__(input_dim=input_dim, output_dim=input_dim)

    def forward(self, batch: ChunkBatch) -> torch.Tensor:
        """See ChunkReader.forward.

        Example:
            >>> MeanChunkReader(4)(batch).shape
            torch.Size([batch_size, 4])
        """
        weights = batch.weights.unsqueeze(-1)
        total = weights.sum(dim=1).clamp_min(_SMALLEST_TOTAL_WEIGHT)
        return (batch.vectors * weights).sum(dim=1) / total


class QueryChunkReader(ChunkReader):
    """K learned queries (pooling by multi-head attention, PMA-K, with one
    plain dot-product head per query; pool_by_queries): each scores every
    chunk, softmaxes over the card's chunks with log(weight) added (weight
    0 excluded, dimming a soft down-weight) and takes the weighted average;
    the K averages are concatenated, output_dim = K * input_dim. A card
    whose weights are all 0 reads as zeros."""

    def __init__(self, input_dim: int, num_queries: int) -> None:
        """Inputs: input_dim (>= 1), num_queries K (>= 1).
        Output: none (constructor).
        Side effects: creates the [K, input_dim] query parameter.
        Exceptions: ValueError if either is < 1.

        Example:
            >>> QueryChunkReader(768, num_queries=8).output_dim
            6144
        """
        if num_queries < 1:
            raise ValueError(f"num_queries must be >= 1, got {num_queries}")
        super().__init__(input_dim=input_dim, output_dim=num_queries * input_dim)
        self.num_queries = num_queries
        self.queries = torch.nn.Parameter(torch.randn(num_queries, input_dim))

    def forward(self, batch: ChunkBatch) -> torch.Tensor:
        """See ChunkReader.forward.

        Example:
            >>> QueryChunkReader(4, num_queries=2)(batch).shape
            torch.Size([batch_size, 8])
        """
        # A card with no weight reads as zeros: give it finite log weights
        # first, so neither its softmax nor its gradient sees NaN
        has_weight = (batch.weights > 0).any(dim=1, keepdim=True)
        log_weights = torch.where(
            has_weight, torch.log(batch.weights), torch.zeros_like(batch.weights)
        )
        pooled = pool_by_queries(batch.vectors, log_weights, self.queries)
        return pooled * has_weight.to(pooled.dtype)
