"""ContrastiveStyle: how a contrastive dojo lays out its examples and
scores them (a Strategy holding both, so a style's loss reads exactly
what its layout built). Single card (single_card_style.py) embeds every
card alone; the group styles embed slices together
(pooled_units_style.py with group_layouts.py; odd_one_out_style.py).

A style has two halves. Its host half (HostLayout,
host data only) lays each example out on the host, example by example:
its rows_per_example card rows in a fixed group shape, drawn with the
cursor's generator (shuffles, intruders) as a ContrastivePassPart. Its
device half (device_task, task_loss) expands the kept examples' compact
order into the step's task on the device: masks and units are derived
from the rows and the layout, never shipped. Its lesson half
(LessonPlan, contrastive_lessons.py) writes the step program's lessons
for the same examples: the units each reads, and the answers.
"""

from dataclasses import dataclass
from typing import NamedTuple, Protocol, Sequence

import numpy as np
from torch import Tensor

from src.dojos.resident.contrastive.positive_source import HostBlock
from src.dojos.resident.dojo_loss import DojoLoss
from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.planned_dojo import TaskT
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.task_staging import TaskCopier


class IntruderPlaces(NamedTuple):
    """Odd one out's per-example intruders: places (int64 [n], the
    intruder's place in its group) and valid (bool [n], a clean intruder
    found)."""

    places: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True, eq=False)
class ContrastivePassPart:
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

    def sliced(self, start: int, stop: int) -> "ContrastivePassPart":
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
        return ContrastivePassPart(
            self.example_ids[taken],
            self.rows[taken],
            None if self.weights is None else self.weights[taken],
            intruders,
        )

    @classmethod
    def joined(cls, parts: Sequence["ContrastivePassPart"]) -> "ContrastivePassPart":
        """parts' examples in order (at least one part: a cursor's peek
        always has one; every part of one layout, so their optional fields
        agree).

        Inputs: parts. Output: ContrastivePassPart. Side effects: none.
        Exceptions: ValueError for no part, or parts whose optional
            fields disagree.

        Example:
            >>> ContrastivePassPart.joined([order.sliced(0, 2), order.sliced(2, 4)])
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
        return ContrastivePassPart(
            np.concatenate([part.example_ids for part in parts]),
            np.concatenate([part.rows for part in parts]),
            np.concatenate(weights) if weights else None,
            intruders,
        )


class ContrastivePeek(NamedTuple):
    """A contrastive cursor's draw (Candidates.draw): the peeked examples
    of split."""

    split: Split
    order: ContrastivePassPart


@dataclass(frozen=True, eq=False)
class ContrastiveDraft:
    """A planned step's host task data: the kept examples of split, laid
    out (the bay's first kept x R rows, then padding to max_cards)."""

    split: Split
    order: ContrastivePassPart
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
    ) -> ContrastivePassPart:
        """block's examples laid out.

        Inputs: block (one block row per example id), example_ids (int64
            [n]), generator (the block's: shuffles and intruders).
        Output: ContrastivePassPart with rows [n, R].
        Side effects: advances generator. Exceptions: none.

        Example:
            >>> layout.laid_out(block, ids, np.random.default_rng(0)).rows.shape
            (512, 2)
        """
        ...


class UnitRead(NamedTuple):
    """One unit of an example: a card (place: its row among the example's
    R rows) or a deck (place: its group among the example's groups)."""

    deck: bool
    place: int


class LessonAnswers(NamedTuple):
    """A draft's lesson answers, one per kept example: answers ([n,
    *answer_shape], the head shape's dtype) and weights (float32 [n])."""

    answers: np.ndarray
    weights: np.ndarray


class HostTargets(Protocol):
    """A source's teacher vectors on the host (HostPositives satisfies
    it)."""

    def host_targets(self, split: Split) -> np.ndarray | None:
        """split's teacher vectors by card row (float32 [card rows, D_t]),
        or None for a source without them. Inputs: split. Output: array
        or None. Side effects: none. Exceptions: none.

        Example:
            >>> host.host_targets(Split.TRAIN).shape
            (13, 4)
        """
        ...


class LessonPlan(Protocol):
    """A style's lesson half (Strategy, host only): its head shape, the
    units each lesson reads, and the answers."""

    def head_shape(self) -> HeadShape:
        """The dojo's head shape: grader and reduction names, settings,
        answer layout; no parameters (headless).

        Inputs: none. Output: HeadShape. Side effects: none.
        Exceptions: none.

        Example:
            >>> plan.head_shape().grader
            'InfoNceObjective'
        """
        ...

    @property
    def unit_reads(self) -> tuple[UnitRead, ...]:
        """One example's units, in read order. Inputs: none. Output:
        tuple (at least one). Side effects: none. Exceptions: none."""
        ...

    def answers_of(self, draft: ContrastiveDraft) -> LessonAnswers:
        """draft's examples' answers and weights, in draft order.

        Inputs: draft (its order's rows, weights or intruders).
        Output: LessonAnswers. Side effects: none.
        Exceptions: ValueError when draft lacks what the plan reads (no
            intruders for odd one out, no teacher vectors on its split).

        Example:
            >>> plan.answers_of(draft).answers.shape
            (512, 2)
        """
        ...


class ContrastiveStyle(Protocol[TaskT]):
    """Examples' layout and loss. TaskT is the style's device task data
    (device_task's, one step's)."""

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

    def lesson_plan(self, per_group: int, targets: HostTargets) -> LessonPlan:
        """Its lesson half for block rows of per_group (k) entries.

        Inputs: per_group (k, one the style can lay out), targets (the
            source's host teacher vectors: read by teacher-KL only).
        Output: LessonPlan. Side effects: none.
        Exceptions: ValueError for a k the style cannot lay out, or
            teacher-KL over a source without teacher vectors.

        Example:
            >>> style.lesson_plan(2, source).unit_reads
            (UnitRead(deck=False, place=0), UnitRead(deck=False, place=1))
        """
        ...

    def device_task(
        self,
        order: ContrastivePassPart,
        max_cards: int,
        targets: Tensor | None,
        copier: TaskCopier,
    ) -> TaskT:
        """The step's task on the device for order's examples, laid out
        in the bay's first n x R rows, padding up to max_cards.

        Inputs: order (a draft's kept examples), max_cards (B_max),
            targets (float32 [card rows, D] on the device, the source's
            teacher vectors, or None), copier (the step's: every host
            array goes through it).
        Output: TaskT. Side effects: host-to-device copies.
        Exceptions: ValueError when the style needs targets and none came.

        Example:
            >>> style.device_task(draft.order, 1024, None, copier)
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
