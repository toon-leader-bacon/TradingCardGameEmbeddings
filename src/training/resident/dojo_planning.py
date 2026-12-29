"""Planned dojo steps on the training thread (plans/step_planner.md,
"From a ready plan to the device", "Dojo scoring"): DojoStepPlanner
plans one dojo step into its own bay (peek, plan, advance, write the
task), PlannedRunner runs a planned step through the model and the
dojo's loss, and PlanningParts is what run assembly builds for them.

Training plans through a runway (runway.py: inline or threaded, each
bay a DojoStepPlanner), scoring through its own DojoStepPlanner (its
own bay), all over one StepPlanner (it keeps no state between plans).
PlannedRunner reads a bay already on the device (DeviceStep): training
copies it through the step copy stream (step_copies.py), scoring
into a set of its own, synchronously.
"""

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch

from src.dojos.resident.dojo_loss import DojoLoss
from src.dojos.resident.planned_dojo import ChainIndices, PlannedDojo, StepDrafter
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.chunk_mods.planned_assembly import PlannedAssembler
from src.utils.step_planning.example_cursors import ExampleCursor
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import StepFill, StepPlanner
from src.utils.task_staging import TaskStaging


@dataclass(frozen=True, eq=False)
class PlanningParts:
    """What run assembly builds for the run's dojos (the dojos themselves
    are the trainer's: TrainerParts.dojos): chains (each dojo's
    ChainIndices into the run's chain table, by name), planner (over the
    table's host forms), limits (B_max and P_max: run.step_budget and
    run.slot_budget), max_segments (the most
    games one planned dojo reads: a step's segments, one per game),
    vector_mods (the vector mod table's entry count), assembler (over X
    and that table)."""

    chains: Mapping[str, ChainIndices]
    planner: StepPlanner
    limits: StepLimits
    max_segments: int
    vector_mods: int
    assembler: PlannedAssembler

    @property
    def device_step_bytes(self) -> int:
        """One DeviceStep's bytes at these limits and vector mod count.
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return DeviceStep.byte_count(self.limits, self.vector_mods)

    def drafters(
        self, dojos: Mapping[str, PlannedDojo[Any, Any]], seed: int
    ) -> dict[str, StepDrafter[Any, Any]]:
        """Every dojo's drafter under the run's seed, over its chain-table
        entries.

        Inputs: dojos (the ones these parts were built for), seed (the
            run's). Output: name -> StepDrafter.
        Side effects: none.
        Exceptions: ValueError for a dojo with no chain entries, or as
            PlannedDojo.drafter.

        Example:
            >>> drafters = parts.drafters(dojos, plan.seed)
        """
        missing = sorted(set(dojos) - set(self.chains))
        if missing:
            raise ValueError(f"no chain-table entries for dojos {missing}")
        return {
            name: dojo.drafter(self.chains[name], seed) for name, dojo in dojos.items()
        }


@dataclass(frozen=True, eq=False)
class PlannedStep:
    """A planned dojo step, as the training thread takes it: fill (what
    the planner kept), step (the bay: the runway's again once released,
    or the planner's at its next step), draft (the dojo's host task
    data)."""

    fill: StepFill
    step: StepBuffers
    draft: object


class DojoStepPlanner:
    """Plans dojo steps into one bay of its own. step_composers.py's
    SingleDojoComposer repeats its flow on the step program's StepInput
    (held equal by a golden test); this class is retired when the feeder
    moves to StepInput (plans/archive/step_program.md, build step 4)."""

    def __init__(self, parts: PlanningParts, pinned: bool = False) -> None:
        """Inputs: parts, pinned (a page-locked bay, for non-blocking
            copies; needs a GPU). Output: none.
        Side effects: allocates one bay. Exceptions: none.

        Example:
            >>> planner = DojoStepPlanner(parts, pinned=True)
        """
        self._planner = parts.planner
        self._limits = parts.limits
        self._bay = StepBuffers.allocate(
            parts.limits,
            parts.max_segments,
            pinned=pinned,
            vector_mods=parts.vector_mods,
        )

    def planned(
        self,
        drafter: StepDrafter[Any, Any],
        cursor: ExampleCursor[Any],
        seeds: np.random.SeedSequence,
    ) -> PlannedStep | None:
        """cursor's next step: peeked, planned into the bay, the cursor
        advanced past the kept examples, their task written.

        Inputs: drafter (the cursor's), cursor, seeds (the step's).
        Output: PlannedStep, or None when cursor peeks no example (an
            ended pass).
        Side effects: overwrites the bay; advances cursor.
        Exceptions: ValueError from the planner (fewer than min_examples
            fit, a card out of its game) or the drafter.

        Example:
            >>> step = planner.planned(drafter, cursor, seeds)
        """
        # The next examples; none once a pass ended
        candidates = cursor.peek(
            self._planner.examples_to_peek(drafter.min_rows_per_example)
        )
        if candidates.example_count == 0:
            return None

        # Plan and write the task, then move past what was kept (a failure
        # leaves the cursor where it was)
        fill = self._planner.plan(candidates, seeds, self._bay)
        draft = drafter.write_task(candidates, fill.examples_kept, self._limits)
        cursor.advance(fill.examples_kept)
        return PlannedStep(fill, self._bay, draft)


class PlannedRunner:
    """A planned step through the model and its dojo's loss: the part a
    training step and a scoring pass share."""

    def __init__(
        self, model: ChunkedCardModel, assembler: PlannedAssembler, staging: TaskStaging
    ) -> None:
        """Inputs: model, assembler (over the run's X and vector mod table),
            staging (the task copies: one staging step per loss_of; a
            caller queues the step's backward before its next loss_of, so
            the staged tensors autograd saved are read before their slot
            is written again).
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> runner = PlannedRunner(model, parts.assembler, staging)
        """
        self._model = model
        self._assembler = assembler
        self._staging = staging

    def loss_of(
        self,
        dojo: PlannedDojo[Any, Any],
        step: DeviceStep,
        draft: object,
        generator: torch.Generator,
    ) -> DojoLoss:
        """dojo's loss on a planned step: assembled from its device set,
        embedded, the task copied and the loss taken. Gradients flow
        unless the caller disables them; the model's mode is the caller's.

        Inputs: dojo (the step's), step (its bay on the device, readable
            on the current stream), draft (its PlannedStep.draft),
            generator (the vector edits' value draws, on X's device).
        Output: DojoLoss. Side effects: the task's host-to-device copies
            (one staging step); advances generator; autograd.
        Exceptions: whatever the assembler, model or dojo raises.

        Example:
            >>> runner.loss_of(dojo, copied.step, taken.planned.draft, generator)
        """
        batch = self._assembler.assembled(step, generator)
        embeddings = self._model(batch.batch, batch.groups)
        with self._staging.step() as copier:
            task = dojo.device_task(draft, copier)
        return dojo.task_loss(embeddings, task)
