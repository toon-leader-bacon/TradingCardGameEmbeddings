"""ContextStage: the step after the embedding head that lets a card's
embedding depend on its group (Strategy).

A context stage keeps the width (input_dim == output_dim), so the chunked
model's width check covers it like any other stage. Every stage keeps
one invariant: rows only mix with rows of their own group, so changing
one group's rows leaves every other group's outputs unchanged (for
finite inputs).

- NoContext: the identity; the single-card model.
- GroupAttention (next slice): a Transformer encoder over each group,
  with log(copies) added to every key's score.

A run's settings name the stage through ContextStageSpec, and
context_stage_of builds it at the embedding width.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import assert_never

import torch

from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.fixed_width_stage import FixedWidthStage
from src.encoder_model.group_attention_spec import GroupAttentionSpec


class ContextStage(FixedWidthStage, ABC):
    """input_dim == output_dim: the embedding width D."""

    def __init__(self, width: int) -> None:
        """Inputs: width (D, >= 1). Output: none (constructor).
        Side effects: none. Exceptions: ValueError if width < 1."""
        super().__init__(input_dim=width, output_dim=width)

    @abstractmethod
    def forward(self, embeddings: torch.Tensor, groups: CardGroups) -> torch.Tensor:
        """Inputs: embeddings (float32 [B, D], the head's output), groups
            (B rows, on embeddings' device).
        Output: float32 [B, D]; row i depends only on the rows of its
            own group.
        Side effects: autograd only. Exceptions: none beyond torch's."""


class NoContext(ContextStage):
    """The identity: every card stays on its own, whatever its group. No
    parameters."""

    def forward(self, embeddings: torch.Tensor, groups: CardGroups) -> torch.Tensor:
        """See ContextStage.forward; returns embeddings unchanged (groups
        ignored).

        Example:
            >>> NoContext(4)(embeddings, groups) is embeddings
            True
        """
        return embeddings


@dataclass(frozen=True)
class NoContextSpec:
    """The settings of the NoContext stage: none."""


# The settings of every context stage kind; a run records one
ContextStageSpec = NoContextSpec | GroupAttentionSpec


def context_stage_of(spec: ContextStageSpec, width: int) -> ContextStage:
    """The context stage spec names, at the embedding width.

    Inputs: spec, width (D, >= 1).
    Output: a new ContextStage with input_dim == output_dim == width.
    Side effects: builds the stage's parameters (none for NoContext).
    Exceptions: ValueError for a GroupAttentionSpec (its stage is not
        built yet) or width < 1.

    Example:
        >>> context_stage_of(NoContextSpec(), 256).output_dim
        256
    """
    # Each kind of spec builds its own stage
    if isinstance(spec, NoContextSpec):
        return NoContext(width)
    if isinstance(spec, GroupAttentionSpec):
        raise ValueError(
            "the GroupAttention context stage is not built yet; use NoContextSpec"
        )
    assert_never(spec)
