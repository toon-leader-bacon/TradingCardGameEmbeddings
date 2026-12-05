"""SingleCardStyle: every card is its own unit, compared with every other
card of the order.

Masks, for rows i != j: the same block row -> positive; otherwise the
same card -> ignored; otherwise negative. The diagonal is ignored, and
absent rows (the order's padding) are ignored on both sides, so they are
never anchors. A deck drawn twice gives negative cross pairs except
same-card ones; a self-pair block row's copies are positives, not
ignored duplicates. Each row's block row (-1 for padding) depends only
on (G, k, budget) and is cached per shape as an [n] vector; the [n, n]
masks are built from it and the draw's rows at each order. The
segment's copies are None (every row once).
"""

from typing import NamedTuple

import torch
from torch import Tensor

from src.dojos.loss.info_nce import constant_logit_baseline, info_nce
from src.dojos.resident.contrastive.positive_source import BlockDraw
from src.dojos.resident.orders import (
    CardOrder,
    CardSegment,
    DojoLoss,
    Singletons,
    absent_segment,
)
from src.schema.game_id import GameId
from src.utils.chunk_inputs.card_assembler import ChunkMod
from src.utils.chunk_inputs.game_chunks import GameChunks


class PairMasks(NamedTuple):
    """The single card style's task data, on the device.

    positives: float32 [n, n], 1 for a positive pair, else 0.
    ignored: bool [n, n], pairs neither positive nor negative.
    """

    positives: Tensor
    ignored: Tensor


class SingleCardStyle:
    """Satisfies ContrastiveStyle[PairMasks] for one game's cards."""

    def __init__(self, chunks: GameChunks) -> None:
        """Inputs: chunks (the game's X: its Unknown row pads orders, its
            device holds the masks).
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> SingleCardStyle(tables.chunks_of(GameId.MTG))
        """
        self._chunks = chunks
        self._block_ids: dict[tuple[int, int, int], Tensor] = {}

    @property
    def game(self) -> GameId:
        """See ContrastiveStyle.

        Example:
            >>> SingleCardStyle(chunks).game
            <GameId.MTG: 'mtg'>
        """
        return self._chunks.game

    def groups_for(self, budget: int, per_group: int) -> int:
        """See ContrastiveStyle: budget // per_group.

        Example:
            >>> SingleCardStyle(chunks).groups_for(1025, 2)
            512
        """
        result = budget // per_group
        if result < 1:
            raise ValueError(
                f"a budget of {budget} rows cannot hold one group of {per_group} cards"
            )
        return result

    def order_of(
        self, draw: BlockDraw, budget: int, chain: tuple[ChunkMod, ...]
    ) -> CardOrder[PairMasks]:
        """See ContrastiveStyle: one Singletons segment of the G x k rows
        under chain, then absent rows up to budget.

        Example:
            >>> style.order_of(draw, 1024, ()).segments[0].size
            1024
        """
        groups, per_group = draw.rows.shape
        rows = draw.rows.reshape(-1)

        # The drawn rows, then the padding
        segments: tuple[CardSegment, ...] = (
            CardSegment(self._chunks.game, rows, chain, Singletons()),
        )
        padding = budget - rows.shape[0]
        if padding:
            segments += (absent_segment(self._chunks, padding),)

        # The shape's block rows plus this draw's same-card pairs
        block_ids = self._block_ids_of(groups, per_group, budget)
        all_rows = torch.cat([segment.rows for segment in segments])
        return CardOrder(segments, draw.examples, _masks_of(block_ids, all_rows))

    def loss(
        self, embeddings: Tensor, order: CardOrder[PairMasks], temperature: float
    ) -> DojoLoss:
        """See ContrastiveStyle: InfoNCE over the order's masks.

        Example:
            >>> style.loss(embeddings, order, 0.07).value.shape
            torch.Size([])
        """
        masks = order.task
        return DojoLoss(
            info_nce(embeddings, masks.positives, masks.ignored, temperature),
            constant_logit_baseline(masks.positives, masks.ignored),
        )

    def _block_ids_of(self, groups: int, per_group: int, budget: int) -> Tensor:
        """Each row's block row (-1 for padding) for this shape, cached.

        Private helper - single caller is order_of.
        Inputs: groups (G), per_group (k), budget (n). Output: int64 [n]
        on the chunks' device. Side effects: fills the cache.
        Exceptions: none.
        """
        key = (groups, per_group, budget)
        cached = self._block_ids.get(key)
        if cached is not None:
            return cached
        drawn = groups * per_group
        host = torch.full((budget,), -1, dtype=torch.int64)
        host[:drawn] = torch.arange(drawn, dtype=torch.int64) // per_group
        result = host.to(self._chunks.device, non_blocking=True)
        self._block_ids[key] = result
        return result


def _masks_of(block_ids: Tensor, rows: Tensor) -> PairMasks:
    """The order's masks: positives are off-diagonal pairs of one block
    row; ignored are the diagonal, every pair with a padding row, and
    same-card pairs that are not positive.

    Private helper - single caller is SingleCardStyle.order_of.
    Inputs: block_ids (int64 [n], -1 for padding), rows (int64 [n], the
    order's card rows). Output: PairMasks (fresh tensors).
    Side effects: device work. Exceptions: none.
    """
    count = block_ids.shape[0]
    itself = torch.eye(count, dtype=torch.bool, device=block_ids.device)
    absent = block_ids < 0
    same_block = (block_ids.unsqueeze(1) == block_ids.unsqueeze(0)) & ~itself
    same_block &= ~absent.unsqueeze(1)
    same_card = rows.unsqueeze(1) == rows.unsqueeze(0)
    ignored = (
        itself | absent.unsqueeze(1) | absent.unsqueeze(0) | (same_card & ~same_block)
    )
    return PairMasks(same_block.to(torch.float32), ignored)
