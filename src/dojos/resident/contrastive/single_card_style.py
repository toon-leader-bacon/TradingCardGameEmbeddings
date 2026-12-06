"""SingleCardStyle: every card is its own unit, compared with every other
card of the order.

Masks, for rows i != j: a positive pair of the same block row (by the
source's layout: any pair of a clique; anchor-neighbour pairs of a star)
-> positive, weighted by the product of the two rows' draw weights;
otherwise the same block row (a star's neighbour-neighbour pairs) or the
same card -> ignored; otherwise negative. The diagonal is ignored, and
absent rows (the order's padding) are ignored on both sides, so they are
never anchors. A deck drawn twice gives negative cross pairs except
same-card ones; a self-pair block row's copies are positives, not
ignored duplicates. Each row's block row and slot (-1 for padding)
depend only on (G, k, budget) and are cached per shape as [n] vectors;
the [n, n] masks are built from them and the draw at each order. The
objective (pair_objectives.py: InfoNCE or teacher-KL) turns the laid-out
rows into the order's task data and scores it. The segment's copies are
None (every row once).
"""

from typing import Generic, NamedTuple

import torch
from torch import Tensor

from src.dojos.resident.contrastive.pair_objectives import (
    LaidOutRows,
    PairMasks,
    PairObjective,
)
from src.dojos.resident.contrastive.positive_source import BlockDraw, PositiveLayout
from src.dojos.resident.orders import (
    CardOrder,
    CardSegment,
    DojoLoss,
    Singletons,
    TaskT,
    absent_segment,
)
from src.schema.game_id import GameId
from src.utils.chunk_inputs.card_assembler import ChunkMod
from src.utils.chunk_inputs.game_chunks import GameChunks


class ShapeIds(NamedTuple):
    """Each row's place in a shape (G, k, budget), on the device.

    blocks: int64 [n], the row's block row (-1 for padding).
    slots: int64 [n], the row's column in its block row (-1 for padding;
        0 is a star's anchor).
    """

    blocks: Tensor
    slots: Tensor


class SingleCardStyle(Generic[TaskT]):
    """Satisfies ContrastiveStyle[TaskT] for one game's cards; TaskT is
    its objective's task data."""

    def __init__(
        self,
        chunks: GameChunks,
        layout: PositiveLayout,
        objective: PairObjective[TaskT],
    ) -> None:
        """Inputs: chunks (the game's X: its Unknown row pads orders, its
            device holds the masks), layout (the source's), objective.
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> chunks = tables.chunks_of(GameId.MTG)
            >>> SingleCardStyle(chunks, PositiveLayout.CLIQUE, InfoNceObjective())
        """
        self._chunks = chunks
        self._layout = layout
        self._objective = objective
        self._shape_ids: dict[tuple[int, int, int], ShapeIds] = {}

    @property
    def game(self) -> GameId:
        """See ContrastiveStyle.

        Example:
            >>> SingleCardStyle(chunks, PositiveLayout.CLIQUE, InfoNceObjective()).game
            <GameId.MTG: 'mtg'>
        """
        return self._chunks.game

    def groups_for(self, budget: int, per_group: int) -> int:
        """See ContrastiveStyle: budget // per_group.

        Example:
            >>> style = SingleCardStyle(chunks, PositiveLayout.CLIQUE, InfoNceObjective())
            >>> style.groups_for(1025, 2)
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
    ) -> CardOrder[TaskT]:
        """See ContrastiveStyle: one Singletons segment of the G x k rows
        under chain, then absent rows up to budget; the objective's task
        data over them.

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

        # The shape's ids plus this draw's rows, weights and targets
        shape = self._shape_ids_of(groups, per_group, budget)
        all_rows = torch.cat([segment.rows for segment in segments])
        laid = _laid_out(shape, all_rows, draw, padding, self._layout)
        return CardOrder(segments, draw.examples, self._objective.task_of(laid))

    def loss(
        self, embeddings: Tensor, order: CardOrder[TaskT], temperature: float
    ) -> DojoLoss:
        """See ContrastiveStyle: the objective's loss over the order's
        task data.

        Example:
            >>> style.loss(embeddings, order, 0.07).value.shape
            torch.Size([])
        """
        return self._objective.loss(embeddings, order.task, temperature)

    def _shape_ids_of(self, groups: int, per_group: int, budget: int) -> ShapeIds:
        """Each row's block row and slot (-1 for padding) for this shape,
        cached.

        Private helper - single caller is order_of.
        Inputs: groups (G), per_group (k), budget (n). Output: ShapeIds
        on the chunks' device. Side effects: fills the cache.
        Exceptions: none.
        """
        key = (groups, per_group, budget)
        cached = self._shape_ids.get(key)
        if cached is not None:
            return cached
        drawn = groups * per_group
        blocks = torch.full((budget,), -1, dtype=torch.int64)
        slots = torch.full((budget,), -1, dtype=torch.int64)
        positions = torch.arange(drawn, dtype=torch.int64)
        blocks[:drawn] = positions // per_group
        slots[:drawn] = positions % per_group
        device = self._chunks.device
        result = ShapeIds(
            blocks.to(device, non_blocking=True), slots.to(device, non_blocking=True)
        )
        self._shape_ids[key] = result
        return result


def _laid_out(
    shape: ShapeIds,
    rows: Tensor,
    draw: BlockDraw,
    padding: int,
    layout: PositiveLayout,
) -> LaidOutRows:
    """The order's rows, presence, masks and targets (padding rows get
    weight 0 and zero targets).

    Private helper - single caller is SingleCardStyle.order_of.
    Inputs: shape (its ids), rows (int64 [n]), draw, padding (absent
    rows at the end), layout. Output: LaidOutRows (fresh tensors).
    Side effects: device work. Exceptions: none.
    """
    present = shape.blocks >= 0

    # Each row's weight: the draw's, 1 without them, 0 on padding
    if draw.weights is None:
        weights = present.to(torch.float32)
    else:
        weights = _padded(draw.weights.reshape(-1), padding)

    # Each row's teacher vector, zeros on padding
    targets = None
    if draw.targets is not None:
        targets = _padded(draw.targets.reshape(-1, draw.targets.shape[-1]), padding)
    masks = _masks_of(shape, rows, weights, layout)
    return LaidOutRows(rows, present, masks, targets)


def _padded(values: Tensor, padding: int) -> Tensor:
    """values with padding zero rows appended (along dim 0).

    Private helper - single caller is _laid_out.
    Inputs: values ([m, ...]), padding (>= 0). Output: [m + padding, ...].
    Side effects: device work. Exceptions: none.
    """
    if not padding:
        return values
    zeros = values.new_zeros((padding, *values.shape[1:]))
    return torch.cat([values, zeros])


def _masks_of(
    shape: ShapeIds, rows: Tensor, weights: Tensor, layout: PositiveLayout
) -> PairMasks:
    """The order's masks: positives are the layout's off-diagonal pairs of
    one block row, weighted by weights[i] * weights[j]; ignored are the
    diagonal, every pair with a padding row, the other pairs of one block
    row (a star's neighbour-neighbour pairs), and same-card pairs that are
    not positive.

    Private helper - single caller is _laid_out.
    Inputs: shape, rows (int64 [n]), weights (float32 [n], 1 where the
    draw had none), layout. Output: PairMasks (fresh tensors).
    Side effects: device work. Exceptions: none.
    """
    blocks, slots = shape
    count = blocks.shape[0]
    itself = torch.eye(count, dtype=torch.bool, device=blocks.device)
    absent = blocks < 0
    either_absent = absent.unsqueeze(1) | absent.unsqueeze(0)

    # Pairs of one block row; a star keeps those touching its anchor
    same_block = (blocks.unsqueeze(1) == blocks.unsqueeze(0)) & ~itself & ~either_absent
    positive = same_block
    if layout is PositiveLayout.STAR:
        is_anchor = slots == 0
        positive = same_block & (is_anchor.unsqueeze(1) | is_anchor.unsqueeze(0))

    # Ignored: itself, padding, the rest of a block row, same cards
    same_card = rows.unsqueeze(1) == rows.unsqueeze(0)
    ignored = itself | either_absent | ((same_block | same_card) & ~positive)
    pair_weights = weights.unsqueeze(1) * weights.unsqueeze(0)
    positives = torch.where(positive, pair_weights, torch.zeros_like(pair_weights))
    return PairMasks(positives, ignored)
