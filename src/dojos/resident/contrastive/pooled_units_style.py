"""PooledUnitsStyle: a group style scored by InfoNCE over pooled units.

A UnitLayout (Strategy, group_layouts.py) turns a [G, k] draw into the
order's rows, laid out group after group (Groups sizes, host ints fixed
by G and k), and into units: each unit a weighted sum of some rows'
contextual embeddings (a slice's mean, one card, an anchor's output),
with PairMasks over the units. The style pads the order with absent
rows (never in a unit), pools, and scores the units with the shared
InfoNCE core; its baseline is the constant-logit loss of the same masks.
With NoContext a slice's mean is a mean of single-card embeddings; with
GroupAttention it is the contextual task the layout was designed as.
"""

from typing import NamedTuple, Protocol

import torch
from torch import Tensor

from src.dojos.resident.contrastive.contrastive_style import groups_within
from src.dojos.loss.info_nce import constant_logit_baseline, info_nce
from src.dojos.resident.contrastive.pair_objectives import PairMasks
from src.dojos.resident.contrastive.positive_source import BlockDraw
from src.dojos.resident.orders import (
    CardOrder,
    CardSegment,
    DojoLoss,
    Groups,
    padded_segments,
)
from src.schema.game_id import GameId
from src.utils.chunk_inputs.card_assembler import ChunkMod
from src.utils.chunk_inputs.game_chunks import GameChunks


class UnitTask(NamedTuple):
    """An order's units, on the device.

    members: int64 [m, w], order positions pooled into each unit.
    weights: float32 [m, w], each member's weight (0 for a filler slot;
        a unit's weights sum to 1).
    masks: PairMasks over the m units.
    """

    members: Tensor
    weights: Tensor
    masks: PairMasks


class LaidOutGroups(NamedTuple):
    """A layout's answer for one draw.

    rows: int64 [r], the order's real rows, group after group.
    sizes: the groups' sizes (host ints, summing to r).
    task: the units over those rows (positions index rows).
    """

    rows: Tensor
    sizes: tuple[int, ...]
    task: UnitTask


class UnitLayout(Protocol):
    """Strategy: how one group style lays a draw out and what it compares."""

    def rows_per_block(self, per_group: int) -> int:
        """The order rows one block row of k entries becomes.

        Inputs: per_group (k, valid for this layout). Output: int >= 1.
        Side effects: none. Exceptions: none.

        Example:
            >>> MissingCardLayout().rows_per_block(9)
            9
        """
        ...

    def require_per_group(self, per_group: int) -> None:
        """Raise unless this layout can lay out block rows of k entries.

        Inputs: per_group (k). Output: none. Side effects: none.
        Exceptions: ValueError naming the rule.

        Example:
            >>> CardInContextsLayout().require_per_group(4)
            ValueError: card in contexts needs an odd per_group >= 3, got 4
        """
        ...

    def laid_out(self, rows: Tensor, generator: torch.Generator) -> LaidOutGroups:
        """The draw's rows as groups and units.

        Inputs: rows (int64 [G, k], distinct within a block row),
            generator (the step's device generator).
        Output: LaidOutGroups. Side effects: device work; may advance
            generator. Exceptions: none.

        Example:
            >>> MissingCardLayout().laid_out(draw.rows, generator).sizes[:2]
            (8, 8)
        """
        ...


class PooledUnitsStyle:
    """Satisfies ContrastiveStyle[UnitTask] for one game's cards."""

    def __init__(self, chunks: GameChunks, layout: UnitLayout) -> None:
        """Inputs: chunks (the game's X: its Unknown row pads orders),
            layout.
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> PooledUnitsStyle(tables.chunks_of(GameId.MTG), SliceMatchLayout())
        """
        self._chunks = chunks
        self._layout = layout

    @property
    def game(self) -> GameId:
        """See ContrastiveStyle.

        Example:
            >>> style.game
            <GameId.MTG: 'mtg'>
        """
        return self._chunks.game

    def groups_for(self, budget: int, per_group: int) -> int:
        """See ContrastiveStyle: budget // the layout's rows per block;
        also raises the layout's ValueError for a k it cannot lay out.

        Example:
            >>> PooledUnitsStyle(chunks, MissingCardLayout()).groups_for(1024, 8)
            128
        """
        self._layout.require_per_group(per_group)
        return groups_within(budget, self._layout.rows_per_block(per_group))

    def order_of(
        self,
        draw: BlockDraw,
        budget: int,
        chain: tuple[ChunkMod, ...],
        generator: torch.Generator,
    ) -> CardOrder[UnitTask]:
        """See ContrastiveStyle: one Groups segment of the layout's rows
        under chain, then absent rows up to budget.

        Example:
            >>> style.order_of(draw, 1024, (), draws.device).examples
            128
        """
        laid = self._layout.laid_out(draw.rows, generator)

        # The grouped rows, then the padding (never in a unit)
        grouped = CardSegment(self._chunks.game, laid.rows, chain, Groups(laid.sizes))
        segments = padded_segments(self._chunks, grouped, budget)
        return CardOrder(segments, draw.examples, laid.task)

    def loss(
        self, embeddings: Tensor, order: CardOrder[UnitTask], temperature: float
    ) -> DojoLoss:
        """See ContrastiveStyle: InfoNCE over the pooled units.

        Example:
            >>> style.loss(embeddings, order, 0.07).value.shape
            torch.Size([])
        """
        task = order.task
        units = pooled_units(embeddings, task.members, task.weights)
        value = info_nce(units, task.masks.positives, task.masks.ignored, temperature)
        baseline = constant_logit_baseline(task.masks.positives, task.masks.ignored)
        return DojoLoss(value, baseline)


def pooled_units(embeddings: Tensor, members: Tensor, weights: Tensor) -> Tensor:
    """Each unit's weighted sum of its members' embeddings.

    Inputs: embeddings (float [n, D]), members (int64 [m, w] in [0, n)),
        weights (float32 [m, w]).
    Output: float [m, D] (differentiable). Side effects: none.
    Exceptions: none.

    Example:
        >>> pooled_units(torch.eye(2), torch.tensor([[0, 1]]), torch.tensor([[0.5, 0.5]]))
        tensor([[0.5000, 0.5000]])
    """
    gathered = embeddings[members]
    return (gathered * weights.unsqueeze(-1).to(gathered.dtype)).sum(dim=1)
