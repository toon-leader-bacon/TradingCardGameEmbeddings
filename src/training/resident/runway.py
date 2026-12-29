"""The runway seam (plans/step_planner.md, "Runway"): the training thread
requests each planned step, then takes it when it trains it; plans wait
in bays in between. StepRequest, RunwayStep, RunwayCounts, RunwayFault and
the Runway protocol are shared by every runway: the inline one (inline_runway.py),
which plans each step on the training thread when it is taken, and the
threaded one (threaded_runway.py), which plans ahead on a thread of its
own.

A taken step's bay is the training thread's until it releases it with
the bay's copy event (step_copies.py): the bay is refilled only
once that copy is over. Every take must be released before the next.
"""

from dataclasses import dataclass
from typing import Mapping, Protocol

import numpy as np

from src.dojos.resident.planned_dojo import DrafterView
from src.training.resident.dojo_planning import PlannedStep
from src.training.resident.step_copies import CopyEvent

# Steps planned ahead of the training step, unless the run says otherwise
DEFAULT_PLANNER_RUNWAY = 2


@dataclass(frozen=True)
class StepRequest:
    """One step to plan: phase_index (the plan's), step (the phase's
    step_attempts index it is taken at), dojo (the scheduled one), window
    (the run-wide window number it trains in)."""

    phase_index: int
    step: int
    dojo: str
    window: int

    @property
    def place(self) -> tuple[int, int]:
        """(phase_index, step): requests are planned in this order.
        Inputs: none. Output: tuple. Side effects: none. Exceptions: none."""
        return (self.phase_index, self.step)


def training_seeds(seed: int, phase_index: int, step: int) -> np.random.SeedSequence:
    """A training step's mod seeds: (the run's seed, the phase's index in
    the plan, the step's index in the phase), whichever engine builds it.

    Inputs: seed, phase_index, step. Output: SeedSequence.
    Side effects: none. Exceptions: none.

    Example:
        >>> training_seeds(0, 1, 17).entropy
        (0, 1, 17)
    """
    return np.random.SeedSequence((seed, phase_index, step))


class RunwayFault(RuntimeError):
    """The runway itself failed, not one step's plan: it is stopped, its
    planner thread died (the cause chained), or it was asked out of order.
    No later step can be planned, so a trainer stops rather than counting
    it against the step's dojo."""


@dataclass(frozen=True, eq=False)
class RunwayStep:
    """A taken step: its request and its plan."""

    request: StepRequest
    planned: PlannedStep


@dataclass(frozen=True)
class RunwayCounts:
    """A runway's takes since the counts were last read: taken (steps
    taken), starved (takes whose plan was not ready yet: the training
    thread waited for the planner), ready_plans (plans ready at each
    take, summed). A take whose plan raised still counts."""

    taken: int
    starved: int
    ready_plans: int

    @property
    def mean_ready(self) -> float:
        """ready_plans per take (0.0 for none). Inputs: none.
        Output: float. Side effects: none. Exceptions: none."""
        return self.ready_plans / self.taken if self.taken else 0.0


class Runway(Protocol):
    """Plans requested steps of planned dojos, in request order."""

    def request(self, request: StepRequest) -> None:
        """Queue request (its place after every queued one's and the last
        taken one's). Inputs: request. Output: none. Side effects: the
        queue. Exceptions: RunwayFault for a place out of order or a
        stopped runway."""
        ...

    def take(self, step: int) -> RunwayStep:
        """The plan of the requested step step, once it is ready.
        Inputs: step (the oldest queued request's). Output: RunwayStep
        (its bay the caller's until release). Side effects: dequeues it.
        Exceptions: the planner's exception for that step (a fault of the
        step alone; nothing to release); RunwayFault for another step or
        none queued, a taken step not yet released, a stopped runway or a
        dead planner."""
        ...

    def release(self, step: int, landed: CopyEvent | None) -> None:
        """Hand back the taken step's bay: refilled once landed is done
        (None: no copy from it can be running, so at once).
        Inputs: step (the taken one's), landed. Output: none.
        Side effects: the bay's state; wakes the planner.
        Exceptions: RunwayFault if step is not the taken, unreleased one."""
        ...

    def cancel_pending(self) -> None:
        """Drop every queued request, planned or not, and rewind each
        dojo's cursor to where its earliest dropped plan started (the
        state after its last taken step), so the dropped steps' examples
        are used again by the steps that replace them. Returns once the
        planner is idle. A dropped request's planner exception is
        discarded. Inputs: none. Output: none. Side effects: the queue,
        the bays, the cursors. Exceptions: ValueError from a cursor's
        rewind (never for the states the runway recorded)."""
        ...

    def send_views(self, views: Mapping[str, DrafterView], window: int) -> None:
        """Replace each named dojo's TRAIN cursor with one over its view at
        pass 0 of window (the window just entered). Inputs: views (planned
        dojo name -> view), window. Output: none. Side effects: the
        cursors. Exceptions: KeyError for a name with no drafter;
        ValueError while a request is queued; RunwayFault once stopped
        or its planner failed."""
        ...

    def read_counts(self) -> RunwayCounts:
        """The counts since the last read (then reset). Inputs: none.
        Output: RunwayCounts. Side effects: resets them.
        Exceptions: none."""
        ...

    def stop(self) -> None:
        """End planning: drop the queue and stop the planner (idempotent).
        Inputs: none. Output: none. Side effects: as cancel_pending,
        without the rewind; joins a planner thread. Exceptions: none."""
        ...
