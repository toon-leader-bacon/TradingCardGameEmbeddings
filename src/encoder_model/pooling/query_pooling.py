"""pool_by_queries: the one definition of query pooling (pooling by
attention with learned queries) over padded sets, used by
AttentionPooling (over a card's tokens); query_scores, its scoring,
shared with the chunked model's QueryChunkReader, which pools packed
slots per card (chunk_readers.py)."""

import math

import torch


def pool_by_queries(
    states: torch.Tensor, log_weights: torch.Tensor, queries: torch.Tensor
) -> torch.Tensor:
    """Each query's attention-weighted average of a set of states, the
    averages concatenated query-major: out[:, q * d:(q + 1) * d] is query
    q's average.

    Each query scores every state (dot product scaled by 1 / sqrt(d)),
    log_weights are added to the scores (0 for full weight, -inf to
    exclude a state), and a softmax over the set gives the average's
    weights.

    Inputs: states [B, S, d]; log_weights [B, S] (every row needs at least
        one finite entry, or its softmax is NaN); queries [Q, d].
    Output: [B, Q * d], in the dtype the scores run at.
    Side effects: autograd only. Exceptions: none beyond torch's.

    Example:
        >>> pool_by_queries(states, torch.zeros(states.shape[:2]), queries).shape
        torch.Size([batch, num_queries * d])
    """
    # Score every state against every query: [B, S, Q]
    scores = query_scores(states, queries)
    scores = scores + log_weights.to(scores.dtype).unsqueeze(-1)

    # Softmax over the set, then each query's weighted average: [B, Q, d]
    attention = torch.softmax(scores, dim=1)
    pooled = torch.einsum("bsq,bsd->bqd", attention, states)
    return pooled.flatten(start_dim=1)


def query_scores(states: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Every state scored against every query: the dot product scaled by
    1 / sqrt(d).

    Inputs: states [..., d]; queries [Q, d].
    Output: [..., Q], in states' dtype.
    Side effects: autograd only. Exceptions: none beyond torch's.

    Example:
        >>> query_scores(torch.ones(5, 4), torch.ones(2, 4)).shape
        torch.Size([5, 2])
    """
    return (states @ queries.to(states.dtype).T) / math.sqrt(states.shape[-1])
