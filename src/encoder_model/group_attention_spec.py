"""GroupAttentionSpec: the settings of a self-attention stack over the
cards of a group.

The one source of its defaults, read by both models that stack attention
on the embedding head: the object path's MultiCardModel (through
src/training/model_spec.py's ModelSpec.group_attention) and the chunked
model's GroupAttention context stage (chunked/context_stages.py). The
stack itself is built in one place, group_attention_encoder.py. The spec
does not know the embedding width; require_fits_width is the one check
that its heads divide one, called by every spec that pairs the two and
by the builder.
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

    def require_fits_width(self, width: int) -> None:
        """Refuse an embedding width this stack cannot be built at: one
        below 1, or one num_heads does not divide.

        Inputs: width (the embedding width). Output: none.
        Side effects: none.
        Exceptions: ValueError naming num_heads and width.

        Example:
            >>> GroupAttentionSpec(num_heads=4).require_fits_width(256)
        """
        if width < 1 or width % self.num_heads:
            raise ValueError(
                f"group attention needs a width >= 1 that its num_heads "
                f"({self.num_heads}) divides, got {width}"
            )
