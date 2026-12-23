"""Test helpers: a packed bay's slots read card by card, as a padded
[B_max, W] layout (card i's slots left-aligned in row i; W the bay's
widest card, at least 1)."""

import torch

from src.utils.step_planning.step_buffers import StepBuffers


def _padded(
    bay: StepBuffers, packed: torch.Tensor, fill: float | int | bool
) -> torch.Tensor:
    """packed [..., P_max] as [..., B_max, W], fill past each card."""
    offsets = bay.card_offsets.long()
    lengths = offsets[1:] - offsets[:-1]
    width = max(int(lengths.max()), 1)
    columns = torch.arange(width)
    inside = columns[None, :] < lengths[:, None]
    slots = (offsets[:-1, None] + columns[None, :]).clamp(max=packed.shape[-1] - 1)
    gathered = packed[..., slots]
    return torch.where(inside, gathered, torch.full_like(gathered, fill))


def padded_ids(bay: StepBuffers) -> torch.Tensor:
    """chunk_ids as int32 [B_max, W], 0 past each card's slots (read
    them under padded_weights > 0)."""
    return _padded(bay, bay.chunk_ids, 0)


def padded_weights(bay: StepBuffers) -> torch.Tensor:
    """weights as float32 [B_max, W], 0 past each card's slots."""
    return _padded(bay, bay.weights, 0.0)


def padded_selections(bay: StepBuffers) -> torch.Tensor:
    """vector_selections as bool [V, B_max, W], False past each
    card's slots."""
    return _padded(bay, bay.vector_selections, False)


def card_slots(bay: StepBuffers, first: int, stop: int | None = None) -> slice:
    """The packed slots of cards [first, stop) (stop: first + 1)."""
    end = first + 1 if stop is None else stop
    return slice(int(bay.card_offsets[first]), int(bay.card_offsets[end]))
