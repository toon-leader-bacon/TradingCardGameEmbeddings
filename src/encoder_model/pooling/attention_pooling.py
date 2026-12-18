"""AttentionPooling: learned queries, each a weighted average of the tokens."""

import torch

from src.encoder_model.pooling.query_pooling import pool_by_queries
from src.encoder_model.pooling.token_pooling import TokenPooling, zero_padding
from src.encoder_model.text_encoder import TokenEncoding


class AttentionPooling(TokenPooling):
    """num_queries learned query vectors. Each scores every real token
    (scaled dot product), softmaxes over the tokens, and takes the weighted
    average; the num_queries averages are concatenated, so
    output_dim = num_queries * input_dim. One query is the classic
    single-vector attention pooling; several let different queries pick
    out different parts of a card (cost, type line, rules text)."""

    def __init__(self, input_dim: int, num_queries: int = 1) -> None:
        """Inputs: input_dim (>= 1), the token width; num_queries (>= 1).
        Output: none (constructor).
        Side effects: creates the (num_queries, input_dim) query parameter.
        Exceptions: ValueError if num_queries < 1 or input_dim < 1.

        Example:
            >>> AttentionPooling(768, num_queries=4).output_dim
            3072
        """
        # Validate num_queries before the base computes output_dim from it
        if num_queries < 1:
            raise ValueError(f"num_queries must be >= 1, got {num_queries}")
        super().__init__(input_dim=input_dim, output_dim=num_queries * input_dim)
        self.num_queries = num_queries
        self.queries = torch.nn.Parameter(torch.randn(num_queries, input_dim))

    def forward(self, encoding: TokenEncoding) -> torch.Tensor:
        """See TokenPooling.forward.

        Example:
            >>> AttentionPooling(8, num_queries=2)(encoding).shape
            torch.Size([batch, 16])
        """
        # Padding is zeroed first, so whatever it held cannot leak in
        hidden_states = zero_padding(encoding)
        # Padding can never be attended to: log weight -inf
        log_weights = torch.zeros(
            encoding.attention_mask.shape,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        ).masked_fill(encoding.attention_mask == 0, float("-inf"))
        return pool_by_queries(hidden_states, log_weights, self.queries)
