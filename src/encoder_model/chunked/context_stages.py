"""ContextStage: the step after the embedding head that lets a card's
embedding depend on its group (Strategy).

A context stage keeps the width (input_dim == output_dim), so the chunked
model's width check covers it like any other stage. Every stage keeps
one invariant: rows only mix with rows of their own group, so changing
one group's rows leaves every other group's outputs unchanged (for
finite inputs).

- NoContext: the identity; the single-card model.
- GroupAttention: a Transformer encoder over the whole batch as one
  sequence, with an additive bias that keeps each row to its own group
  and adds log(copies) to every key's score.

A run's settings name the stage through ContextStageSpec, and
context_stage_of builds it at the embedding width.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import assert_never

import torch

from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.fixed_width_stage import FixedWidthStage
from src.encoder_model.group_attention_encoder import build_group_attention_encoder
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


class GroupAttention(ContextStage):
    """Cards attend to the cards of their own group: the object path's
    attention stack (build_group_attention_encoder) run over the whole
    batch as one sequence [1, B, D], kept to groups by an additive bias
    (group_attention_bias) instead of padding.

    One row with copies n attends and is attended to as n identical rows
    with copies 1 (eval mode). Rows only mix through the masked
    attention, so one group's rows never change another group's outputs
    (finite inputs; a non-finite row poisons the batch, as 0 * NaN is
    NaN). The [B, B] bias is built once per forward and shared by every
    layer and head.
    """

    def __init__(self, width: int, spec: GroupAttentionSpec) -> None:
        """Inputs: width (D, >= 1), spec.
        Output: none (constructor).
        Side effects: initializes the stack's parameters from torch's
            global RNG.
        Exceptions: ValueError if width < 1 or spec.num_heads does not
            divide width.

        Example:
            >>> GroupAttention(256, GroupAttentionSpec()).output_dim
            256
        """
        super().__init__(width)
        self.self_attention = build_group_attention_encoder(width, spec)

    def forward(self, embeddings: torch.Tensor, groups: CardGroups) -> torch.Tensor:
        """See ContextStage.forward. Reads no device value: the bias is
        built on the device, and is_causal=False stops torch inspecting
        the mask for causality (a device read every forward, which a
        resident step must not make).

        Example:
            >>> stage(embeddings, CardGroups.singletons(4, device)).shape
            torch.Size([4, 256])
        """
        # Each row may attend only to its own group, keys weighted by copies
        bias = group_attention_bias(groups, embeddings.dtype)

        # The whole batch is one sequence; the bias does the grouping
        sequence = embeddings.unsqueeze(0)
        with _fused_attention_disabled():
            result = self.self_attention(sequence, mask=bias, is_causal=False)
        return result.squeeze(0)


@contextmanager
def _fused_attention_disabled() -> Iterator[None]:
    """Turn torch's fused attention fast path off for the block, then
    restore the setting. That path (eval mode, with no input or parameter
    requiring grad) reads a float mask as a boolean one, dropping the
    finite log(copies) terms the regular path adds to the scores
    (measured on torch 2.10).

    Private helper - single caller is GroupAttention.forward.
    Inputs: none. Output: a context manager.
    Side effects: sets torch.backends.mha's fast path flag for the block
        (process-wide; the trainer runs one thread).
    Exceptions: none of its own.
    """
    enabled = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        yield
    finally:
        torch.backends.mha.set_fastpath_enabled(enabled)


def group_attention_bias(groups: CardGroups, dtype: torch.dtype) -> torch.Tensor:
    """The additive attention bias that keeps rows to their groups:
    entry [i, j] is log(copies[j]) where group_ids[i] == group_ids[j],
    -inf elsewhere. Every row's own entry is finite (copies >= 1), so no
    softmax row is all -inf.

    Inputs: groups (B rows), dtype (the attention's float dtype).
    Output: Tensor dtype [B, B] on groups' device.
    Side effects: allocates the [B, B] tensor; reads no device value.
    Exceptions: none.

    Example:
        >>> group_attention_bias(CardGroups(tensor([0, 0, 1]), tensor([1., 2., 1.])), torch.float32)
        tensor([[0., 0.6931, -inf], [0., 0.6931, -inf], [-inf, -inf, 0.]])
    """
    # log(copies) in float32 (copies' own dtype), cast once at the end
    same_group = groups.group_ids.unsqueeze(1) == groups.group_ids.unsqueeze(0)
    key_weights = groups.copies.log().unsqueeze(0).expand_as(same_group)
    result = torch.where(same_group, key_weights, float("-inf"))
    return result.to(dtype)


@dataclass(frozen=True)
class NoContextSpec:
    """The settings of the NoContext stage: none."""


# The settings of every context stage kind; a run records one
ContextStageSpec = NoContextSpec | GroupAttentionSpec


def context_stage_of(spec: ContextStageSpec, width: int) -> ContextStage:
    """The context stage spec names, at the embedding width.

    Inputs: spec, width (D, >= 1).
    Output: a new ContextStage with input_dim == output_dim == width.
    Side effects: builds the stage's parameters (none for NoContext;
        GroupAttention's from torch's global RNG).
    Exceptions: ValueError if width < 1, or for a GroupAttentionSpec whose
        num_heads does not divide width.

    Example:
        >>> context_stage_of(NoContextSpec(), 256).output_dim
        256
    """
    # Each kind of spec builds its own stage
    if isinstance(spec, NoContextSpec):
        return NoContext(width)
    if isinstance(spec, GroupAttentionSpec):
        return GroupAttention(width, spec)
    assert_never(spec)
