"""OddOneOutStyle: per deck, k of its entries plus one intruder from
another deck, attending as one group; the intruder should fit worst.

Each card's fit is the cosine of its (normalized) contextual embedding
with the mean of its group's other cards; the logits are -fit /
temperature and the loss is the cross-entropy of the intruder's
position (baseline ln(k + 1)), as the object path's odd one out.

The intruder is drawn on the host when the example is laid out
(OddOneOutHostLayout), before the step is planned, so its card is in
the bay: INTRUDER_CANDIDATES candidates, each a random entry of another
example of the same draw block (a cursor's block of a pass, at a random
nonzero offset), and the first one its host deck does not hold at all
(the source's HostMembership: the host deck holding the candidate in
any entry rejects it). An example with no clean candidate stays in the
step but out of the loss (its weight is 0); so does a block of one
example. The intruder takes a random place in its group. A scoring step
whose every example lacks a clean intruder scores 0 against a baseline
of 0 yet counts its examples, diluting that pass's means slightly.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from src.dojos.resident.contrastive import host_draws
from src.dojos.resident.contrastive.contrastive_lessons import OddOneOutLessons
from src.dojos.resident.contrastive.contrastive_style import (
    ContrastivePassPart,
    HostTargets,
    IntruderPlaces,
)
from src.dojos.resident.contrastive.positive_source import (
    ExampleMembership,
    HostBlock,
    HostMembership,
)
from src.dojos.resident.dojo_loss import DojoLoss
from src.schema.game_id import GameId
from src.utils.chunk_inputs.game_chunks import GameChunks
from src.utils.task_staging import TaskCopier

# Intruder candidates tried per block row
INTRUDER_CANDIDATES = 4


class OddOneOutTask(NamedTuple):
    """A step's targets, on the device.

    intruders: int64 [G], the intruder's place in each group (groups
        fill the bay's first G (k + 1) rows).
    valid: float32 [G], 1 where the example found a clean intruder.
    width: k + 1, each group's rows (host int).
    """

    intruders: Tensor
    valid: Tensor
    width: int


class OddOneOutStyle:
    """Satisfies ContrastiveStyle[OddOneOutTask] for one game's cards."""

    def __init__(self, chunks: GameChunks, membership: ExampleMembership) -> None:
        """Inputs: chunks (the game's X: its game and device), membership
            (the dojo's source: its host membership checks intruders).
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

    def host_layout(self, per_group: int) -> "OddOneOutHostLayout":
        """See ContrastiveStyle: intruders checked by the source's host
        membership (k >= 2).

        Example:
            >>> style.host_layout(7).group_sizes
            (8,)
        """
        _require_per_group(per_group)
        return OddOneOutHostLayout(self._membership.host_membership(), per_group)

    def lesson_plan(self, per_group: int, targets: HostTargets) -> OddOneOutLessons:
        """See ContrastiveStyle: k >= 2 (targets unused).

        Example:
            >>> style.lesson_plan(7, source).unit_reads[-1]
            UnitRead(deck=False, place=7)
        """
        _require_per_group(per_group)
        return OddOneOutLessons(type(self).__name__, per_group)

    def device_task(
        self,
        order: ContrastivePassPart,
        max_cards: int,
        targets: Tensor | None,
        copier: TaskCopier,
    ) -> OddOneOutTask:
        """See ContrastiveStyle: the intruders' places and validity (the
        groups fill the bay's first n (k + 1) rows; targets unused).
        Raises ValueError for an order without intruders.

        Example:
            >>> style.device_task(draft.order, 1024, None, copier).width
            8
        """
        if order.intruders is None:
            raise ValueError("odd one out needs an order with intruders")
        return OddOneOutTask(
            copier.on_device(order.intruders.places),
            copier.on_device(order.intruders.valid.astype(np.float32)),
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
        logits = fit_logits(embeddings[: groups * width].reshape(groups, width, -1))
        losses = torch.nn.functional.cross_entropy(
            logits / temperature, task.intruders, reduction="none"
        )
        valid_count = task.valid.sum()
        value = (losses * task.valid).sum() / valid_count.clamp(min=1.0)
        baseline = (valid_count > 0).to(value.dtype) * math.log(width)
        return DojoLoss(value, baseline.detach())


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
    ) -> ContrastivePassPart:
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
        return ContrastivePassPart(
            example_ids, shuffled, intruders=IntruderPlaces(places, valid)
        )


def _require_per_group(per_group: int) -> None:
    """Raise unless k >= 2 (a group of three or more, so "the rest" is
    never one card).

    Private helper - single caller is OddOneOutStyle.host_layout.
    Inputs: per_group. Output: none. Side effects: none.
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


def fit_logits(groups: Tensor) -> Tensor:
    """Every card's -fit: the negated cosine of its normalized embedding
    with the mean of its group's other normalized embeddings.

    Shared by OddOneOutStyle.task_loss and OddOneOutGrader
    (contrastive_graders.py).
    Inputs: groups (float [G, w, D], w >= 3). Output: float [G, w].
    Side effects: none beyond autograd. Exceptions: none.
    """
    cards = torch.nn.functional.normalize(groups, dim=2)
    others = (cards.sum(dim=1, keepdim=True) - cards) / (groups.shape[1] - 1)
    return -torch.nn.functional.cosine_similarity(cards, others, dim=2)
