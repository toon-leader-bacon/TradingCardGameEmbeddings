"""PooledUnitsStyle: a group style scored by InfoNCE over pooled units.

Its host half (PooledHostLayout) shuffles every block row and a
UnitLayout (Strategy, group_layouts.py) arranges each shuffled row as
its example's groups (example_columns, example_groups: host ints fixed
by k). device_task builds the units over the kept example-major rows
(units_of): each unit a weighted sum of some rows' contextual
embeddings (a slice's mean, one card, an anchor's output), with
PairMasks over the units; the bay's padding rows are in no unit. The
style pools and scores the units with the shared InfoNCE core; its
baseline is the constant-logit loss of the same masks. With NoContext a
slice's mean is a mean of single-card embeddings; with GroupAttention it
is the contextual task the layout was designed as.
"""

from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np
from torch import Tensor

from src.dojos.resident.contrastive import host_draws
from src.dojos.resident.contrastive.contrastive_style import (
    ContrastivePassPart,
    HostTargets,
    LessonPlan,
)
from src.dojos.loss.info_nce import constant_logit_baseline, info_nce
from src.dojos.resident.contrastive.pair_objectives import PairMasks
from src.dojos.resident.contrastive.positive_source import HostBlock
from src.dojos.resident.dojo_loss import DojoLoss
from src.schema.game_id import GameId
from src.utils.chunk_inputs.game_chunks import GameChunks
from src.utils.task_staging import TaskCopier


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


class UnitLayout(Protocol):
    """Strategy: how one group style lays a draw out and what it compares."""

    def require_per_group(self, per_group: int) -> None:
        """Raise unless this layout can lay out block rows of k entries.

        Inputs: per_group (k). Output: none. Side effects: none.
        Exceptions: ValueError naming the rule.

        Example:
            >>> CardInContextsLayout().require_per_group(4)
            ValueError: card in contexts needs an odd per_group >= 3, got 4
        """
        ...

    def example_columns(self, per_group: int) -> np.ndarray:
        """Which shuffled column fills each of an example's R rows.

        Inputs: per_group (k, valid). Output: int64 [R], entries in
            [0, k). Side effects: none. Exceptions: none.

        Example:
            >>> MissingCardLayout().example_columns(3).tolist()
            [1, 2, 0]
        """
        ...

    def example_groups(self, per_group: int) -> tuple[int, ...]:
        """One example's groups, in order, summing to R.

        Inputs: per_group (k, valid). Output: tuple. Side effects: none.
        Exceptions: none.

        Example:
            >>> MissingCardLayout().example_groups(3)
            (2, 1)
        """
        ...

    def lesson_plan(self, per_group: int, game: GameId) -> LessonPlan:
        """Its lesson half: the units each lesson reads (the units
        units_of builds, as card or deck reads) and their answers.

        Inputs: per_group (k, valid), game (the style's: multiset keys).
        Output: LessonPlan. Side effects: none. Exceptions: none.

        Example:
            >>> MissingCardLayout().lesson_plan(3, GameId.MTG).unit_reads
            (UnitRead(deck=True, place=0), UnitRead(deck=False, place=2))
        """
        ...

    def units_of(self, arranged: Tensor) -> UnitTask:
        """The units over example-major rows: example g's R rows at
        positions g R .. g R + R - 1.

        Inputs: arranged (int64 [G, R] card rows, on the device).
        Output: UnitTask (positions index the G R rows).
        Side effects: device work. Exceptions: none.

        Example:
            >>> MissingCardLayout().units_of(arranged).members.shape
            torch.Size([4, 2])
        """
        ...


class PooledUnitsStyle:
    """Satisfies ContrastiveStyle[UnitTask] for one game's cards."""

    def __init__(self, chunks: GameChunks, layout: UnitLayout) -> None:
        """Inputs: chunks (the game's X: its game, and its device holds
            the units), layout.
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

    def host_layout(self, per_group: int) -> "PooledHostLayout":
        """See ContrastiveStyle: the layout's arrangement on the host.

        Example:
            >>> PooledUnitsStyle(chunks, MissingCardLayout()).host_layout(3).group_sizes
            (2, 1)
        """
        self._layout.require_per_group(per_group)
        return PooledHostLayout(
            self._layout.example_columns(per_group),
            self._layout.example_groups(per_group),
        )

    def lesson_plan(self, per_group: int, targets: HostTargets) -> LessonPlan:
        """See ContrastiveStyle: the layout's (targets unused).

        Example:
            >>> PooledUnitsStyle(chunks, SliceMatchLayout()).lesson_plan(4, source)
            SliceMatchLessons(layout='SliceMatchLayout', per_group=4, ...)
        """
        self._layout.require_per_group(per_group)
        return self._layout.lesson_plan(per_group, self.game)

    def device_task(
        self,
        order: ContrastivePassPart,
        max_cards: int,
        targets: Tensor | None,
        copier: TaskCopier,
    ) -> UnitTask:
        """See ContrastiveStyle: the layout's units over the kept rows
        (padding rows are in no unit; targets unused).

        Example:
            >>> style.device_task(draft.order, 1024, None, copier).members.shape
            torch.Size([256, 8])
        """
        arranged = copier.on_device(order.rows)
        return self._layout.units_of(arranged)

    def task_loss(
        self, embeddings: Tensor, task: UnitTask, temperature: float
    ) -> DojoLoss:
        """See ContrastiveStyle: InfoNCE over the pooled units.

        Example:
            >>> style.task_loss(embeddings, task, 0.07).value.shape
            torch.Size([])
        """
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


@dataclass(frozen=True, eq=False)
class PooledHostLayout:
    """Satisfies HostLayout: each block row shuffled, then arranged by a
    UnitLayout's columns. columns: int64 [R] (example_columns);
    groups: one example's groups (example_groups)."""

    columns: np.ndarray
    groups: tuple[int, ...]

    def __post_init__(self) -> None:
        """Refuse groups that do not cover the columns' R rows (one R).

        Inputs: the fields. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        if sum(self.groups) != len(self.columns):
            raise ValueError(
                f"groups {self.groups} do not cover {len(self.columns)} rows"
            )

    @property
    def rows_per_example(self) -> int:
        """See HostLayout: R.

        Example:
            >>> host.rows_per_example
            3
        """
        return len(self.columns)

    @property
    def group_sizes(self) -> tuple[int, ...]:
        """See HostLayout.

        Example:
            >>> host.group_sizes
            (2, 1)
        """
        return self.groups

    def laid_out(
        self, block: HostBlock, example_ids: np.ndarray, generator: np.random.Generator
    ) -> ContrastivePassPart:
        """See HostLayout: a uniform shuffle of every block row, then the
        arrangement (a deck source's block carries no weights).

        Example:
            >>> host.laid_out(block, ids, np.random.default_rng(0)).rows.shape
            (128, 3)
        """
        shuffled, _ = host_draws.shuffled_rows(block.rows, generator)
        return ContrastivePassPart(example_ids, shuffled[:, self.columns])
