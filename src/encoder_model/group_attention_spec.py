"""GroupAttentionSpec: the settings of a self-attention stack over the
cards of a group.

The one source of its defaults, read by both models that stack attention
on the embedding head: the object path's MultiCardModel (through
src/training/model_spec.py's ModelSpec.group_attention) and the chunked
model's GroupAttention context stage (chunked/context_stages.py, next
slice). The spec does not know the embedding width, so the check that
num_heads divides it belongs to whoever pairs the two.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class GroupAttentionSpec:
    """A Transformer encoder at the embedding width, run after the head so
    the cards of a group see each other.

    num_layers, num_heads: encoder layers and attention heads per layer
        (num_heads must divide the embedding width it is built at).
    ffn_dim: each layer's feed-forward width.
    dropout: dropout inside each layer, in [0, 1).
    norm_first: pre-norm (LayerNorm before attention and feed-forward)
        rather than torch's default post-norm.
    """

    num_layers: int = 2
    num_heads: int = 4
    ffn_dim: int = 1024
    dropout: float = 0.1
    norm_first: bool = True

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for a count below 1 or a dropout outside
            [0, 1)."""
        for name in ("num_layers", "num_heads", "ffn_dim"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if not 0 <= self.dropout < 1:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
