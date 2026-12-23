"""Test helpers: packed ChunkBatches from padded-style tensors."""

import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch


def packed(
    vectors: torch.Tensor,
    weights: torch.Tensor,
    key_ids: torch.Tensor | None = None,
) -> ChunkBatch:
    """A packed batch in which card i owns its C slots of the padded
    tensors (row-major: slot i * C + j), weight-0 slots included, no
    padding slot. Autograd flows back to vectors.

    Inputs: vectors float32 [B, C, d], weights float32 [B, C], key_ids
        int32 [B, C] (zeros when None).
    Output: ChunkBatch of B cards over B * C slots.
    """
    cards, slots, width = vectors.shape
    if key_ids is None:
        key_ids = torch.zeros(weights.shape, dtype=torch.int32)
    offsets = torch.arange(cards + 1, dtype=torch.int32) * slots
    return ChunkBatch(
        vectors.reshape(cards * slots, width),
        weights.reshape(-1),
        key_ids.reshape(-1),
        offsets.to(vectors.device),
    )


def ragged(
    cards: list[torch.Tensor], padding: int = 0, width: int | None = None
) -> ChunkBatch:
    """A packed batch of these cards' vectors (each [n_i, d], n_i may be
    0), weight 1 each, key 0, then padding slots (weight 0, vectors of
    1000 so a leak shows).

    Inputs: cards, padding (>= 0), width (d, needed when every card is
        empty). Output: ChunkBatch.
    """
    d = width if width is not None else cards[0].shape[1]
    real = torch.cat([c.reshape(-1, d) for c in cards] + [torch.empty(0, d)])
    vectors = torch.cat([real, torch.full((padding, d), 1000.0)])
    weights = torch.cat([torch.ones(len(real)), torch.zeros(padding)])
    counts = torch.tensor([0] + [len(c) for c in cards])
    return ChunkBatch(
        vectors,
        weights,
        torch.zeros(len(vectors), dtype=torch.int32),
        torch.cumsum(counts, 0).to(torch.int32),
    )
