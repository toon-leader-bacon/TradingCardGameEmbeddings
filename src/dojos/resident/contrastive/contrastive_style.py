"""ContrastiveStyle: how a contrastive dojo lays out a draw and scores it
(a Strategy holding both, so a style's loss reads exactly what its
layout built). The first slice has one style, single card
(single_card_style.py); the group styles join once GroupAttention exists
(plans/resident_contrastive_dojos.md).
"""

from typing import Protocol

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
        self, draw: BlockDraw, budget: int, chain: tuple[ChunkMod, ...]
    ) -> CardOrder[TaskT]:
        """draw as an order of exactly budget rows (absent rows fill the
        rest), its target cards under chain.

        Inputs: draw (G <= groups_for(budget, k)), budget, chain.
        Output: CardOrder (examples = draw.examples).
        Side effects: device work only. Exceptions: none.

        Example:
            >>> style.order_of(draw, 1024, chain).size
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
