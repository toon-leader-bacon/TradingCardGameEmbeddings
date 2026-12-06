"""ContrastiveStyle: how a contrastive dojo lays out a draw and scores it
(a Strategy holding both, so a style's loss reads exactly what its
layout built). Single card (single_card_style.py) embeds every card
alone; the group styles embed slices together (pooled_units_style.py
with group_layouts.py; odd_one_out_style.py).
"""

from typing import Protocol

import torch
from torch import Tensor

from src.dojos.resident.contrastive.positive_source import BlockDraw
from src.dojos.resident.orders import CardOrder, DojoLoss, TaskT
from src.schema.game_id import GameId
from src.utils.chunk_inputs.card_assembler import ChunkMod


class ContrastiveStyle(Protocol[TaskT]):
    """A draw's layout and loss. TaskT is the style's per-order task data."""

    @property
    def game(self) -> GameId:
        """The game whose cards it lays out (its padding rows are that
        game's). Inputs: none. Output: GameId. Side effects: none.
        Exceptions: none.

        Example:
            >>> style.game
            <GameId.MTG: 'mtg'>
        """
        ...

    def groups_for(self, budget: int, per_group: int) -> int:
        """G, the block rows an order of budget rows holds.

        Inputs: budget (rows), per_group (k >= 1). Output: int >= 1.
        Side effects: none.
        Exceptions: ValueError if budget cannot hold one block row.

        Example:
            >>> style.groups_for(1024, 2)
            512
        """
        ...

    def order_of(
        self,
        draw: BlockDraw,
        budget: int,
        chain: tuple[ChunkMod, ...],
        generator: torch.Generator,
    ) -> CardOrder[TaskT]:
        """draw as an order of exactly budget rows (absent rows fill the
        rest), its target cards under chain.

        Inputs: draw (G <= groups_for(budget, k)), budget, chain,
            generator (the step's device generator: a group style
            shuffles slots and draws intruders with it).
        Output: CardOrder (examples = draw.examples).
        Side effects: device work only; may advance generator.
        Exceptions: ValueError for a draw the style cannot lay out
            (odd one out: one without example_ids); none otherwise.

        Example:
            >>> style.order_of(draw, 1024, chain, draws.device).size
            1024
        """
        ...

    def loss(
        self, embeddings: Tensor, order: CardOrder[TaskT], temperature: float
    ) -> DojoLoss:
        """The order's loss and constant-logit baseline.

        Inputs: embeddings (float [order.size, D]), order (one of this
            style's), temperature (> 0).
        Output: DojoLoss. Side effects: none. Exceptions: none.

        Example:
            >>> style.loss(embeddings, order, 0.07).baseline
            tensor(6.93, device='cuda:0')
        """
        ...


def groups_within(budget: int, rows_per_block: int) -> int:
    """The block rows of rows_per_block rows each that fit in budget,
    the shared body of every style's groups_for.

    Inputs: budget (rows), rows_per_block (>= 1).
    Output: int >= 1. Side effects: none.
    Exceptions: ValueError if budget cannot hold one block row.

    Example:
        >>> groups_within(1025, 2)
        512
    """
    result = budget // rows_per_block
    if result < 1:
        raise ValueError(
            f"a budget of {budget} rows cannot hold one block of {rows_per_block} rows"
        )
    return result
