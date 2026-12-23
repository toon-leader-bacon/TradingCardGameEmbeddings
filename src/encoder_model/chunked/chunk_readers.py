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
from src.encoder_model.pooling.query_pooling import query_scores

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
        """See ChunkReader.forward: each card's weighted sum over its
        slots (ChunkBatch.summed_by_card) over its total weight.

        Example:
            >>> MeanChunkReader(4)(batch).shape
            torch.Size([batch_size, 4])
        """
        weighted = batch.summed_by_card(batch.vectors * batch.weights.unsqueeze(1))
        total = batch.summed_by_card(batch.weights).clamp_min(_SMALLEST_TOTAL_WEIGHT)
        return weighted / total.unsqueeze(1)


class QueryChunkReader(ChunkReader):
    """K learned queries (pooling by multi-head attention, PMA-K, with one
    plain dot-product head per query; pool_by_queries' rule over each
    card's packed slots): each scores every chunk, softmaxes over the
    card's chunks with log(weight) added (weight 0 excluded, dimming a soft
    down-weight) and takes the weighted average;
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
        """See ChunkReader.forward: _pooled_by_card over the batch's
        cards.

        Example:
            >>> QueryChunkReader(4, num_queries=2)(batch).shape
            torch.Size([batch_size, 8])
        """
        # A card with no weight reads as zeros: give its slots finite log
        # weights first, so neither its softmax nor its gradient sees NaN
        has_weight = batch.summed_by_card(batch.weights) > 0
        slot_has_weight = _padded_with(has_weight, True)[batch.slot_cards.long()]
        log_weights = torch.where(
            slot_has_weight, torch.log(batch.weights), torch.zeros_like(batch.weights)
        )
        pooled = _pooled_by_card(batch, log_weights, self.queries)
        return pooled * has_weight.unsqueeze(1).to(pooled.dtype)


def _pooled_by_card(
    batch: ChunkBatch, log_weights: torch.Tensor, queries: torch.Tensor
) -> torch.Tensor:
    """Query pooling (pool_by_queries' rule) over each card's slots: the
    softmax taken per card at fixed shape (a per-card max, the
    exponentials' sums and the averages by ChunkBatch's deterministic
    segment reductions, one query at a time so no [P, Q, d]
    product is held). No device read.

    Private helper - single consumer is QueryChunkReader.forward.
    Inputs: batch (vectors [P, d]); log_weights [P]: -inf excludes a slot;
        every card that owns a slot needs at least one finite entry (or
        its softmax is NaN); a padding slot may be -inf, since
        _card_maxima gives the padding row a finite shift.
        queries [Q, d].
    Output: [B, Q * d], query-major; a card with no slot reads as zeros.
        The softmax is built by hand (exp, divide), so under an outer
        autocast it runs at the scores' dtype, where torch.softmax would
        be promoted to float32 (the resident path reads in float32).
    Side effects: autograd only. Exceptions: none beyond torch's.
    """
    # Score every slot against every query: [P, Q], plus its log weight
    scores = query_scores(batch.vectors, queries)
    scores = scores + log_weights.to(scores.dtype).unsqueeze(1)

    # Softmax within each card: subtract its max, exponentiate, divide by
    # its sum (both gathered back by slot_cards)
    owners = batch.slot_cards.long()
    exponentials = torch.exp(scores - _card_maxima(batch, scores)[owners])
    sums = _padded_with(batch.summed_by_card(exponentials), 1.0)
    attention = exponentials / sums[owners]

    # Each query's weighted average per card: [B, d], concatenated
    averages = [
        batch.summed_by_card(attention[:, query : query + 1] * batch.vectors)
        for query in range(attention.shape[1])
    ]
    return torch.cat(averages, dim=1)


def _card_maxima(batch: ChunkBatch, scores: torch.Tensor) -> torch.Tensor:
    """Each card's largest score per query, [B + 1, Q] (row B, padding,
    and a card with no slot get 0), detached (a softmax's shift has no
    gradient).

    The maxima come from ChunkBatch.reduced_by_segment over the scores
    alone (never seeded with 0, which would clamp them at 0 and could
    underflow every exponential); a row with no finite entry (padding
    with no slot or all -inf, a card with no slot) is replaced by 0.

    Private helper - single consumer is _pooled_by_card.
    Inputs: batch, scores [P, Q]. Output: [B + 1, Q].
    Side effects: device work. Exceptions: none.
    """
    maxima = batch.reduced_by_segment(scores.detach(), "max")
    return torch.where(torch.isfinite(maxima), maxima, torch.zeros_like(maxima))


def _padded_with(rows: torch.Tensor, value: float | bool) -> torch.Tensor:
    """rows [B, ...] with one more row of value: the padding row, so
    indexing by slot_cards (B for padding) stays in range.

    Private helper - consumers QueryChunkReader.forward, _pooled_by_card.
    Inputs: rows, value. Output: [B + 1, ...] in rows' dtype.
    Side effects: none. Exceptions: none.
    """
    pad = torch.full((1, *rows.shape[1:]), value, dtype=rows.dtype, device=rows.device)
    return torch.cat([rows, pad])
