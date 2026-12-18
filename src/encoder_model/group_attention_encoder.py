"""The self-attention stack both multi-card models run after the embedding
head: the object path's MultiCardModel and the chunked model's
GroupAttention context stage. Built in one place so the two keep the same
submodule structure (one's state_dict loads into the other).
"""

import torch.nn as nn

from src.encoder_model.group_attention_spec import GroupAttentionSpec


def build_group_attention_encoder(
    width: int, spec: GroupAttentionSpec
) -> nn.TransformerEncoder:
    """A Transformer encoder at width: spec.num_layers ReLU layers
    (batch_first) closed by a LayerNorm without gain or bias, no
    positional encoding, nested tensors off.

    Inputs: width (the embedding width, >= 1), spec.
    Output: a new nn.TransformerEncoder (d_model width).
    Side effects: initializes its parameters from torch's global RNG.
    Caution: torch's fused fast path (eval mode, nothing requiring grad)
        reads a float additive mask as a boolean one; a caller passing
        one turns the fast path off, as GroupAttention.forward does.
    Exceptions: ValueError if width < 1 or spec.num_heads does not divide
        it (spec.require_fits_width; rather than torch's AssertionError).

    Example:
        >>> build_group_attention_encoder(256, GroupAttentionSpec()).num_layers
        2
    """
    # Validate: the heads split the width evenly
    spec.require_fits_width(width)

    # One layer, copied num_layers times by the encoder
    layer = nn.TransformerEncoderLayer(
        d_model=width,
        nhead=spec.num_heads,
        dim_feedforward=spec.ffn_dim,
        dropout=spec.dropout,
        norm_first=spec.norm_first,
        batch_first=True,
    )
    # Nested tensors are a padding speed-up that pre-norm layers cannot
    # use (torch warns). The final LayerNorm (no gain or bias, as every
    # embedding head ends) closes the stack: pre-norm layers leave their
    # residual stream unnormalized
    result = nn.TransformerEncoder(
        layer,
        num_layers=spec.num_layers,
        norm=nn.LayerNorm(width, elementwise_affine=False),
        enable_nested_tensor=False,
    )
    return result
