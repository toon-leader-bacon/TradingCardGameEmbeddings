"""OddOneOutStyle: per deck, k of its entries plus one intruder from
another deck of the order, attending as one group; the intruder should
fit worst.

Each card's fit is the cosine of its (normalized) contextual embedding
with the mean of its group's other cards; the logits are -fit /
temperature and the loss is the cross-entropy of the intruder's
position (baseline ln(k + 1)), as the object path's odd one out.

The intruder is drawn on the device: INTRUDER_CANDIDATES candidates,
each a random entry of another block row (a random nonzero offset), and
the first one its host deck does not hold at all (the source's
ExampleMembership: the host deck holding the candidate in any entry
rejects it). A block row with no clean candidate stays in the
order but out of the loss (its weight is 0); so does every block row
when G = 1. The intruder takes a random position in its group. A
scoring order of one block row (a pass's tail) therefore scores 0
against a baseline of 0 yet counts as one example: it dilutes that
pass's means by about 1 / max_examples.

On the step planner the intruder is drawn on the host when the example
is laid out (OddOneOutHostLayout), before the step is planned, so its
card is in the bay: the candidates are random entries of other examples
of the same draw block (a cursor's block of a pass, not the step), and
the source's HostMembership checks them. A block of one example has no
candidate: its example stays out of the loss, as a lone block row does.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from src.dojos.resident.contrastive import host_draws
from src.dojos.resident.contrastive.contrastive_style import (
    ContrastiveOrder,
    IntruderPlaces,
    groups_within,
)
from src.dojos.resident.contrastive.distinct_draws import row_shuffles
from src.dojos.resident.contrastive.positive_source import (
    BlockDraw,
    ExampleMembership,
    HostBlock,
    HostMembership,
)
from src.dojos.resident.orders import (
    CardOrder,
    CardSegment,
    DojoLoss,
    Groups,
    padded_segments,
)
from src.schema.game_id import GameId
from src.utils.chunk_mods.staged_chain import StagedChain
from src.utils.chunk_inputs.game_chunks import GameChunks

# Intruder candidates tried per block row
INTRUDER_CANDIDATES = 4


class OddOneOutTask(NamedTuple):
    """An order's targets, on the device.

    intruders: int64 [G], the intruder's position in each group (groups
        fill the order's first G (k + 1) positions).
    valid: float32 [G], 1 where the block row found a clean intruder.
    width: k + 1, each group's rows (host int).
    """

    intruders: Tensor
    valid: Tensor
    width: int


class OddOneOutStyle:
    """Satisfies ContrastiveStyle[OddOneOutTask] for one game's cards."""

    def __init__(self, chunks: GameChunks, membership: ExampleMembership) -> None:
        """Inputs: chunks (the game's X), membership (the dojo's source,
            which fills BlockDraw.example_ids).
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> OddOneOutStyle(tables.chunks_of(GameId.MTG), deck_source)
        """
        self._chunks = chunks
        self._membership = membership

    @property
    def game(self) -> GameId:
        """See ContrastiveStyle.

        Example:
            >>> style.game
            <GameId.MTG: 'mtg'>
        """
        return self._chunks.game

    def groups_for(self, budget: int, per_group: int) -> int:
        """See ContrastiveStyle: budget // (k + 1); k >= 2 (a group of
        three or more, so "the rest" is never one card).

        Example:
            >>> style.groups_for(1024, 7)
            128
        """
        _require_per_group(per_group)
        return groups_within(budget, per_group + 1)

    def order_of(
        self,
        draw: BlockDraw,
        budget: int,
        chain: StagedChain,
        generator: torch.Generator,
    ) -> CardOrder[OddOneOutTask]:
        """See ContrastiveStyle: G groups of k + 1 (the intruder at a
        random position), then absent rows up to budget. Raises
        ValueError for a draw without example_ids (a source breaking
        ExampleMembership's contract).

        Example:
            >>> style.order_of(draw, 1024, (), draws.device).task.intruders.shape
            torch.Size([128])
        """
        if draw.example_ids is None:
            raise ValueError("odd one out needs a draw with example_ids")
        groups, per_group = draw.rows.shape

        # Each block row's intruder, and whether a clean one was found
        intruders, valid = self._intruders(draw.rows, draw.example_ids, generator)

        # The group: k entries and the intruder, shuffled together
        members = torch.cat([draw.rows, intruders.unsqueeze(1)], dim=1)
        shuffled, places = _shuffled_with_place(members, per_group, generator)
        grouped = CardSegment(
            self._chunks.game,
            shuffled.reshape(-1),
            chain,
            Groups((per_group + 1,) * groups),
        )
        segments = padded_segments(self._chunks, grouped, budget)
        task = OddOneOutTask(places, valid, per_group + 1)
        return CardOrder(segments, draw.examples, task)

    def host_layout(self, per_group: int) -> "OddOneOutHostLayout":
        """See ContrastiveStyle: intruders checked by the source's host
        membership (k >= 2).

        Example:
            >>> style.host_layout(7).group_sizes
            (8,)
        """
        _require_per_group(per_group)
        return OddOneOutHostLayout(self._membership.host_membership(), per_group)

    def device_task(
        self, order: ContrastiveOrder, max_cards: int, targets: Tensor | None
    ) -> OddOneOutTask:
        """See ContrastiveStyle: the intruders' places and validity (the
        groups fill the bay's first n (k + 1) rows; targets unused).
        Raises ValueError for an order without intruders.

        Example:
            >>> style.device_task(draft.order, 1024, None).width
            8
        """
        if order.intruders is None:
            raise ValueError("odd one out needs an order with intruders")
        device = self._chunks.device
        return OddOneOutTask(
            torch.from_numpy(order.intruders.places).to(device),
            torch.from_numpy(order.intruders.valid.astype(np.float32)).to(device),
            int(order.rows.shape[1]),
        )

    def task_loss(
        self, embeddings: Tensor, task: OddOneOutTask, temperature: float
    ) -> DojoLoss:
        """See ContrastiveStyle: cross-entropy of the intruder fitting
        worst, averaged over valid groups; baseline ln(k + 1) (0 with no
        valid group).

        Example:
            >>> style.task_loss(embeddings, task, 0.07).baseline
            tensor(2.0794)
        """
        groups, width = int(task.intruders.shape[0]), task.width
        logits = _fit_logits(embeddings[: groups * width].reshape(groups, width, -1))
        losses = torch.nn.functional.cross_entropy(
            logits / temperature, task.intruders, reduction="none"
        )
        valid_count = task.valid.sum()
        value = (losses * task.valid).sum() / valid_count.clamp(min=1.0)
        baseline = (valid_count > 0).to(value.dtype) * math.log(width)
        return DojoLoss(value, baseline.detach())

    def loss(
        self, embeddings: Tensor, order: CardOrder[OddOneOutTask], temperature: float
    ) -> DojoLoss:
        """See ContrastiveStyle: task_loss over the order's task.

        Example:
            >>> style.loss(embeddings, order, 0.07).baseline
            tensor(2.0794)
        """
        return self.task_loss(embeddings, order.task, temperature)

    def _intruders(
        self, rows: Tensor, example_ids: Tensor, generator: torch.Generator
    ) -> tuple[Tensor, Tensor]:
        """Each block row's intruder: the first of INTRUDER_CANDIDATES
        candidates (another block row's random entry) its example does not
        hold.

        Private helper - single caller is order_of.
        Inputs: rows (int64 [G, k]), example_ids (int64 [G]), generator.
        Output: (intruders int64 [G], valid float32 [G]).
        Side effects: advances generator. Exceptions: none.
        """
        groups, per_group = rows.shape
        device = rows.device
        shape = (groups, INTRUDER_CANDIDATES)

        # Candidates: another block row (a nonzero offset), a random entry
        offsets = torch.randint(
            1, max(groups, 2), shape, generator=generator, device=device
        )
        sources = (torch.arange(groups, device=device).unsqueeze(1) + offsets) % groups
        columns = torch.randint(0, per_group, shape, generator=generator, device=device)
        candidates = rows[sources, columns]

        # The first candidate the host deck does not hold
        clean = ~self._membership.holds(example_ids, candidates)
        first = clean.to(torch.int8).argmax(dim=1, keepdim=True)
        intruders = candidates.gather(1, first).squeeze(1)
        return intruders, clean.any(dim=1).to(torch.float32)


@dataclass(frozen=True, eq=False)
class OddOneOutHostLayout:
    """Satisfies HostLayout: k entries and an intruder per example, one
    group of k + 1, shuffled. membership: the source's host half;
    per_group: k."""

    membership: HostMembership
    per_group: int

    @property
    def rows_per_example(self) -> int:
        """See HostLayout: k + 1.

        Example:
            >>> host.rows_per_example
            8
        """
        return self.per_group + 1

    @property
    def group_sizes(self) -> tuple[int, ...]:
        """See HostLayout: one group.

        Example:
            >>> host.group_sizes
            (8,)
        """
        return (self.per_group + 1,)

    def laid_out(
        self, block: HostBlock, example_ids: np.ndarray, generator: np.random.Generator
    ) -> ContrastiveOrder:
        """See HostLayout: each example's intruder (the first of
        INTRUDER_CANDIDATES random entries of other examples of the block
        its deck does not hold), shuffled into its group. Raises
        ValueError for a block without membership_ids.

        Example:
            >>> host.laid_out(block, ids, np.random.default_rng(0)).intruders.shape
            (128,)
        """
        if block.membership_ids is None:
            raise ValueError("odd one out needs a block with membership_ids")
        intruders, valid = _host_intruders(
            block.rows, block.membership_ids, self.membership, generator
        )

        # The group: k entries and the intruder, shuffled together
        members = np.concatenate([block.rows, intruders[:, None]], axis=1)
        shuffled, order = host_draws.shuffled_rows(members, generator)
        places = np.argmax(order == self.per_group, axis=1).astype(np.int64)
        return ContrastiveOrder(
            example_ids, shuffled, intruders=IntruderPlaces(places, valid)
        )


def _require_per_group(per_group: int) -> None:
    """Raise unless k >= 2 (a group of three or more, so "the rest" is
    never one card).

    Private helper - consumers are OddOneOutStyle.groups_for and
    host_layout. Inputs: per_group. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    if per_group < 2:
        raise ValueError(f"odd one out needs per_group >= 2, got {per_group}")


def _host_intruders(
    rows: np.ndarray,
    membership_ids: np.ndarray,
    membership: HostMembership,
    generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Each example's intruder and whether it is clean: candidates at
    random nonzero offsets within the block, a random entry of each.

    Private helper - single caller is OddOneOutHostLayout.laid_out.
    Inputs: rows (int64 [n, k]), membership_ids (int64 [n]), membership,
    generator. Output: (intruders int64 [n], valid bool [n]).
    Side effects: advances generator. Exceptions: none.
    """
    count, per_group = rows.shape
    shape = (count, INTRUDER_CANDIDATES)

    # Candidates: another example (a nonzero offset), a random entry
    offsets = generator.integers(1, max(count, 2), shape)
    sources = (np.arange(count)[:, None] + offsets) % max(count, 1)
    columns = generator.integers(0, per_group, shape)
    candidates = rows[sources, columns]

    # The first candidate the example's deck does not hold
    clean = ~membership.holds(membership_ids, candidates)
    first = clean.argmax(axis=1)
    intruders = candidates[np.arange(count), first].astype(np.int64)
    return intruders, clean.any(axis=1)


def _shuffled_with_place(
    members: Tensor, intruder_column: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """members with each row shuffled, and where the intruder (column
    intruder_column before shuffling) landed.

    Private helper - single caller is OddOneOutStyle.order_of.
    Inputs: members (int64 [G, k + 1]), intruder_column (k), generator.
    Output: (shuffled [G, k + 1], places int64 [G]).
    Side effects: advances generator. Exceptions: none.
    """
    groups, width = members.shape
    order = row_shuffles(groups, width, generator, members.device)
    places = (order == intruder_column).to(torch.int8).argmax(dim=1)
    return members.gather(1, order), places


def _fit_logits(groups: Tensor) -> Tensor:
    """Every card's -fit: the negated cosine of its normalized embedding
    with the mean of its group's other normalized embeddings.

    Private helper - single caller is OddOneOutStyle.loss.
    Inputs: groups (float [G, w, D], w >= 3). Output: float [G, w].
    Side effects: none beyond autograd. Exceptions: none.
    """
    cards = torch.nn.functional.normalize(groups, dim=2)
    others = (cards.sum(dim=1, keepdim=True) - cards) / (groups.shape[1] - 1)
    return -torch.nn.functional.cosine_similarity(cards, others, dim=2)
