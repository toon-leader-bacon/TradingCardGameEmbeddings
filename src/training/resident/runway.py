"""The runway seam (plans/step_planner.md, "Runway"): the training thread
requests each planned step, then takes it when it trains it; plans wait
in bays in between. StepRequest, RunwayStep and the Runway protocol are
shared by every runway: the inline one (inline_runway.py) now, the
threaded one (build step 3, which adds cancel_pending and stop) later.
"""

from dataclasses import dataclass
from typing import Mapping, Protocol

from src.dojos.resident.planned_dojo import DrafterView
from src.training.resident.dojo_planning import PlannedStep


@dataclass(frozen=True)
class StepRequest:
    """One step to plan: phase_index (the plan's), step (the phase's
    step_attempts index it is taken at), dojo (the scheduled one), window
    (the run-wide window number it trains in)."""

    phase_index: int
    step: int
    dojo: str
    window: int


@dataclass(frozen=True, eq=False)
class RunwayStep:
    """A taken step: its request and its plan."""

    request: StepRequest
    planned: PlannedStep


class Runway(Protocol):
    """Plans requested steps of planned dojos, in request order."""

    def request(self, request: StepRequest) -> None:
        """Queue request (its step after every queued one).
        Inputs: request. Output: none. Side effects: the queue.
        Exceptions: ValueError for a step out of order."""
        ...

    def take(self, step: int) -> RunwayStep:
        """The plan of the requested step step, once it is ready.
        Inputs: step (the oldest queued request's). Output: RunwayStep
        (its bay valid until the next take). Side effects: dequeues it.
        Exceptions: ValueError for another step or none queued; the
        planner's exception for that step."""
        ...

    def send_views(self, views: Mapping[str, DrafterView], window: int) -> None:
        """Replace each named dojo's TRAIN cursor with one over its view at
        pass 0 of window (the window just entered). Inputs: views (planned
        dojo name -> view), window. Output: none. Side effects: the
        cursors. Exceptions: KeyError for a name with no drafter;
        ValueError while a request is queued."""
        ...
