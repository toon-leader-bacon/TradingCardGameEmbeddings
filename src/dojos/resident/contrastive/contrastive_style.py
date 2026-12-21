"""ContrastiveStyle: how a contrastive dojo lays out a draw and scores it
(a Strategy holding both, so a style's loss reads exactly what its
layout built). Single card (single_card_style.py) embeds every card
alone; the group styles embed slices together (pooled_units_style.py
with group_layouts.py; odd_one_out_style.py).

On the step planner a style has two halves. Its host half (HostLayout,
host data only) lays each example out on the host, example by example:
its rows_per_example card rows in a fixed group shape, drawn with the
cursor's generator (shuffles, intruders) as a ContrastiveOrder. Its
device half (device_task, task_loss) expands the kept examples' compact
order into the step's task on the device: masks and units are derived
from the rows and the layout, never shipped.
"""

from dataclasses import dataclass
from typing import NamedTuple, Protocol, Sequence

import numpy as np
import torch
from torch import Tensor

from src.dojos.resident.contrastive.positive_source import BlockDraw, HostBlock
from src.dojos.resident.orders import CardOrder, DojoLoss, TaskT
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_mods.staged_chain import StagedChain


class IntruderPlaces(NamedTuple):
    """Odd one out's per-example intruders: places (int64 [n], the
    intruder's place in its group) and valid (bool [n], a clean intruder
    found)."""

    places: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True, eq=False)
class ContrastiveOrder:
    """Laid-out examples on the host, example-major (satisfies PassPart).

    example_ids: int64 [n], the source's example ids.
    rows: int64 [n, R], each example's card rows in its layout's order
        (its groups consecutive).
    weights: float32 [n, R] or None (all 1): each row's positive weight.
    intruders: IntruderPlaces or None (odd one out sets them).
    Every order of one layout sets the same optional fields, since one
    layout builds them all.
    """

    example_ids: np.ndarray
    rows: np.ndarray
    weights: np.ndarray | None = None
    intruders: IntruderPlaces | None = None

    @property
    def example_count(self) -> int:
        """See PassPart: n.

        Example:
            >>> order.example_count
            512
        """
        return len(self.example_ids)

    def sliced(self, start: int, stop: int) -> "ContrastiveOrder":
        """See PassPart: examples [start, stop), every field alike.

        Example:
            >>> order.sliced(0, 2).rows.shape
            (2, 2)
        """
        taken = slice(start, stop)
        intruders = None
        if self.intruders is not None:
            intruders = IntruderPlaces(
                self.intruders.places[taken], self.intruders.valid[taken]
            )
        return ContrastiveOrder(
            self.example_ids[taken],
            self.rows[taken],
            None if self.weights is None else self.weights[taken],
            intruders,
        )

    @classmethod
    def joined(cls, parts: Sequence["ContrastiveOrder"]) -> "ContrastiveOrder":
        """parts' examples in order (at least one part: a cursor's peek
        always has one; every part of one layout, so their optional fields
        agree).

        Inputs: parts. Output: ContrastiveOrder. Side effects: none.
        Exceptions: ValueError for no part, or parts whose optional
            fields disagree.

        Example:
            >>> ContrastiveOrder.joined([order.sliced(0, 2), order.sliced(2, 4)])
        """
        # Validate inputs: one part at least, one layout's fields
        if not parts:
            raise ValueError("joining needs at least one part")
        if len({part.weights is None for part in parts}) > 1 or (
            len({part.intruders is None for part in parts}) > 1
        ):
            raise ValueError("parts of different layouts cannot be joined")
        if len(parts) == 1:
            return parts[0]
        weights = [part.weights for part in parts if part.weights is not None]
        places = [part.intruders for part in parts if part.intruders is not None]
        intruders = None
        if places:
            intruders = IntruderPlaces(
                np.concatenate([p.places for p in places]),
                np.concatenate([p.valid for p in places]),
            )
        return ContrastiveOrder(
            np.concatenate([part.example_ids for part in parts]),
            np.concatenate([part.rows for part in parts]),
            np.concatenate(weights) if weights else None,
            intruders,
        )


class ContrastivePeek(NamedTuple):
    """A contrastive cursor's draw (Candidates.draw): the peeked examples
    of split."""

    split: Split
    order: ContrastiveOrder


@dataclass(frozen=True, eq=False)
class ContrastiveDraft:
    """A planned step's host task data: the kept examples of split, laid
    out (the bay's first kept x R rows, then padding to max_cards)."""

    split: Split
    order: ContrastiveOrder
    max_cards: int


class HostLayout(Protocol):
    """A style's host half: lays examples out on the host (host data
    only; picklable)."""

    @property
    def rows_per_example(self) -> int:
        """R, every example's card rows. Inputs: none. Output: int >= 1.
        Side effects: none. Exceptions: none."""
        ...

    @property
    def group_sizes(self) -> tuple[int, ...]:
        """One example's groups, in order, summing to R. Inputs: none.
        Output: tuple. Side effects: none. Exceptions: none."""
        ...

    def laid_out(
        self, block: HostBlock, example_ids: np.ndarray, generator: np.random.Generator
    ) -> ContrastiveOrder:
        """block's examples laid out.

        Inputs: block (one block row per example id), example_ids (int64
            [n]), generator (the block's: shuffles and intruders).
        Output: ContrastiveOrder with rows [n, R].
        Side effects: advances generator. Exceptions: none.

        Example:
            >>> layout.laid_out(block, ids, np.random.default_rng(0)).rows.shape
            (512, 2)
        """
        ...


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
        chain: StagedChain,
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

    def host_layout(self, per_group: int) -> HostLayout:
        """Its host half for block rows of per_group (k) entries.

        Inputs: per_group (k, one the style can lay out).
        Output: HostLayout. Side effects: none.
        Exceptions: ValueError for a k the style cannot lay out.

        Example:
            >>> style.host_layout(2).rows_per_example
            2
        """
        ...

    def device_task(
        self, order: ContrastiveOrder, max_cards: int, targets: Tensor | None
    ) -> TaskT:
        """The step's task on the device for order's examples, laid out
        in the bay's first n x R rows, padding up to max_cards.

        Inputs: order (a draft's kept examples), max_cards (B_max),
            targets (float32 [card rows, D] on the device, the source's
            teacher vectors, or None).
        Output: TaskT. Side effects: host-to-device copies.
        Exceptions: ValueError when the style needs targets and none came.

        Example:
            >>> style.device_task(draft.order, 1024, None)
        """
        ...

    def task_loss(
        self, embeddings: Tensor, task: TaskT, temperature: float
    ) -> DojoLoss:
        """The loss of a step's embeddings (one per bay row) under task.

        Inputs: embeddings (float [B_max, D]), task (device_task's),
            temperature (> 0). Output: DojoLoss. Side effects: autograd.
        Exceptions: none.

        Example:
            >>> style.task_loss(embeddings, task, 0.07).value.shape
            torch.Size([])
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
