"""The planned dojo contract (plans/step_planner.md, "Planned dojos"): a
dojo whose steps the step planner lays out. Its host half, the
StepDrafter, holds only host data: it builds the dojo's example cursors
(TRAIN passes, scoring passes) and writes each planned step's task data
for the examples the planner kept. The dojo itself turns that host task
data into its device task and computes its loss from the step's
embeddings.

A drafter keeps no view of the dojo's residency: each cursor is built
over the DrafterView it is given (the resident example ids when it was
built), so a later move never changes a cursor's examples. A drafter is
typed by its draw (DrawT: what its cursors' peeks carry, which only it
reads back) and its task data (DraftT).

As built (slice 2f): the task data is a host value the drafter returns
(DraftT), copied to the device by device_task; fixed pinned task
buffers come with the threaded runway (build step 3). drafter() takes
the dojo's chain-table entries and the run's seed. During the
transition a planned dojo is also a ResidentDojo (its old train_order and
scoring_orders stay until slice 2h); the trainer plans it.
"""

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, TypeVar, runtime_checkable

import numpy as np
from torch import Tensor

from src.dojos.resident.orders import DojoLoss
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.step_planning.candidates import Candidates, DrawT, ExampleBounds
from src.utils.step_planning.example_cursors import ExampleCursor
from src.utils.step_planning.step_limits import StepLimits

DraftT = TypeVar("DraftT")
DraftT_co = TypeVar("DraftT_co", covariant=True)
TaskT = TypeVar("TaskT")

# The window number of a scoring pass's cursor (never a training window's)
SCORING_WINDOW = -1

# A dojo's chain-table entry per (segment game, split)
ChainIndices = Mapping[tuple[GameId, Split], int]


@dataclass(frozen=True, eq=False)
class DrafterView:
    """A dojo's residency when a cursor is built: per split, the resident
    example ids (int64, sorted), or None when the split is not a slice
    (whole on the device, or not on it: a cursor is built only over a
    split the window holds)."""

    resident: Mapping[Split, np.ndarray | None]

    def ids_of(self, split: Split, count: int) -> np.ndarray:
        """split's resident example ids: the slice's, or every id of the
        split's count when it is not a slice.

        Inputs: split, count (the split's examples, whole).
        Output: int64 [n], ascending. Side effects: none.
        Exceptions: none.

        Example:
            >>> DrafterView({Split.TRAIN: None}).ids_of(Split.TRAIN, 3)
            array([0, 1, 2])
        """
        resident = self.resident.get(split)
        if resident is None:
            return np.arange(count, dtype=np.int64)
        return resident.astype(np.int64)


class StepDrafter(Protocol[DrawT, DraftT_co]):
    """A planned dojo's host half: host data only (numpy; never a device
    tensor, a head or a device generator)."""

    @property
    def bounds(self) -> ExampleBounds:
        """Examples per step. Inputs: none. Output: ExampleBounds.
        Side effects: none. Exceptions: none."""
        ...

    @property
    def min_rows_per_example(self) -> int:
        """>= 1; a step peeks B_max // this many examples. Inputs: none.
        Output: int. Side effects: none. Exceptions: none."""
        ...

    @property
    def max_rows_per_example(self) -> int:
        """The most card rows one example can take (the assembly check
        against B_max). Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        ...

    def training_cursor(self, view: DrafterView, window: int) -> ExampleCursor[DrawT]:
        """A new TRAIN cursor over view's resident examples, at pass 0.

        Inputs: view, window (the run-wide window number).
        Output: an endless cursor. Side effects: none.
        Exceptions: ValueError when view has no TRAIN example.
        """
        ...

    def scoring_pass(
        self,
        view: DrafterView,
        split: Split,
        pass_examples: int,
        generator: np.random.Generator,
    ) -> ExampleCursor[DrawT]:
        """One scoring pass over split's resident examples: a fixed
        permutation drawn once from generator, cut at pass_examples; the
        cursor ends with the pass. Its window is SCORING_WINDOW.

        Inputs: view, split (not TRAIN), pass_examples (>= 1), generator.
        Output: an ending cursor. Side effects: advances generator.
        Exceptions: ValueError for TRAIN or pass_examples < 1.
        """
        ...

    def write_task(
        self, candidates: Candidates[DrawT], kept: int, limits: StepLimits
    ) -> DraftT_co:
        """The task data of candidates' first kept examples, laid out as
        the planner placed their cards (each segment's kept cards in
        segment order, then padding to B_max).

        Inputs: candidates (one of this drafter's cursors' peeks), kept
            (the planner's examples_kept), limits (the bay's).
        Output: the dojo's host task data. Side effects: none.
        Exceptions: ValueError for candidates of another drafter.
        """
        ...


@runtime_checkable
class PlannedDojo(Protocol[TaskT, DraftT]):
    """A dojo the step planner lays out."""

    @property
    def name(self) -> str:
        """The dojo's unique run name. Inputs: none. Output: str.
        Side effects: none. Exceptions: none."""
        ...

    def drafter(self, chains: ChainIndices, seed: int) -> StepDrafter[Any, DraftT]:
        """A new host half over the dojo's host tables.

        Inputs: chains (the run chain table's entry for each game the dojo
            reads, on every split), seed (the run's; its cursors' passes
            are keyed by it, the dojo's name, the window and the pass).
        Output: StepDrafter. Side effects: none.
        Exceptions: ValueError for a missing (game, split) entry.
        """
        ...

    def drafter_view(self) -> DrafterView:
        """The dojo's residency now (the StageManager's last move).
        Inputs: none. Output: DrafterView. Side effects: none.
        Exceptions: none."""
        ...

    def device_task(self, draft: DraftT) -> TaskT:
        """draft on the dojo's device, under its residency now (the one
        the draft's cursor was built over).

        Inputs: draft (its drafter's write_task). Output: TaskT.
        Side effects: host-to-device copies. Exceptions: none.
        """
        ...

    def task_loss(self, embeddings: Tensor, task: TaskT) -> DojoLoss:
        """The loss of the step's embeddings (one row per bay row, padding
        included) under task.

        Inputs: embeddings (float [B_max, D]), task. Output: DojoLoss.
        Side effects: autograd. Exceptions: none.
        """
        ...
