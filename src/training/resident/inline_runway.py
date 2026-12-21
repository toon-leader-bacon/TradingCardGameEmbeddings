"""InlineRunway: the runway's synchronous form (runway.py; plans/
step_planner.md, "Runway"): a requested step is planned on the training
thread when it is taken, into one bay. It keeps each planned dojo's
TRAIN cursor, built over the dojo's view of the window the training
thread last entered (send_views), and seeds each step from (run seed,
phase index, step), so a plan depends only on the steps taken before
it. At most one request waits at a time.
"""

from typing import Any, Mapping

import numpy as np

from src.dojos.resident.planned_dojo import DrafterView, PlannedDojo, StepDrafter
from src.training.resident.dojo_planning import DojoStepPlanner, PlanningParts
from src.training.resident.runway import RunwayStep, StepRequest
from src.utils.step_planning.example_cursors import ExampleCursor


class InlineRunway:
    """Satisfies Runway: plans each step when it is taken."""

    def __init__(
        self,
        parts: PlanningParts,
        dojos: Mapping[str, PlannedDojo[Any, Any]],
        seed: int,
    ) -> None:
        """Inputs: parts, dojos (the run's), seed (the run's: drafters'
            passes and every step's mod seeds).
        Output: none. Side effects: allocates one bay; builds every
            dojo's drafter. Exceptions: as PlanningParts.drafters.

        Example:
            >>> runway = InlineRunway(parts, dojos, plan.seed)
        """
        self._seed = seed
        self._planner = DojoStepPlanner(parts)
        self._drafters: Mapping[str, StepDrafter[Any, Any]] = parts.drafters(
            dojos, seed
        )
        self._cursors: dict[str, ExampleCursor[Any]] = {}
        self._window: int | None = None
        self._pending: StepRequest | None = None

    def request(self, request: StepRequest) -> None:
        """See Runway: held until take (one at a time).

        Example:
            >>> runway.request(StepRequest(0, 17, "rarity.mtg", 1))
        """
        if self._pending is not None:
            raise ValueError(
                f"step {self._pending.step} is requested and not yet taken"
            )
        self._pending = request

    def take(self, step: int) -> RunwayStep:
        """See Runway: the held request planned now from its dojo's cursor.

        Exceptions: also ValueError for a request of another window than
            the last sent, a dojo with no cursor, or an ended cursor.

        Example:
            >>> runway.take(17).planned.fill.examples_kept
            1024
        """
        # Validate inputs
        request = self._taken_request(step)
        cursor = self._cursor_for(request)

        # The step's own seeds, whatever was peeked before
        seeds = np.random.SeedSequence((self._seed, request.phase_index, request.step))
        planned = self._planner.planned(self._drafters[request.dojo], cursor, seeds)
        if planned is None:
            raise ValueError(f"dojo {request.dojo!r}'s TRAIN cursor ended")
        return RunwayStep(request, planned)

    def send_views(self, views: Mapping[str, DrafterView], window: int) -> None:
        """See Runway: every named dojo's new cursor; the others' are
        dropped (a window that does not train a dojo leaves it none).

        Example:
            >>> runway.send_views({name: dojo.drafter_view()}, 3)
        """
        if self._pending is not None:
            raise ValueError("views changed while a step is requested")
        self._cursors = {
            name: self._drafters[name].training_cursor(view, window)
            for name, view in views.items()
        }
        self._window = window

    def _taken_request(self, step: int) -> StepRequest:
        """The held request, which must be step's; it is no longer held.

        Private helper - single consumer is take. Inputs: step.
        Output: StepRequest. Side effects: clears the held request.
        Exceptions: ValueError for none held or another step.
        """
        request = self._pending
        self._pending = None
        if request is None or request.step != step:
            held = None if request is None else request.step
            raise ValueError(f"step {step} is taken but {held} was requested")
        return request

    def _cursor_for(self, request: StepRequest) -> ExampleCursor[Any]:
        """request's dojo's cursor, refusing a request of another window.

        Private helper - single consumer is take. Inputs: request.
        Output: ExampleCursor. Side effects: none.
        Exceptions: ValueError naming the problem.
        """
        if request.window != self._window:
            raise ValueError(
                f"step {request.step} is for window {request.window}, the "
                f"runway's views are window {self._window}'s"
            )
        cursor = self._cursors.get(request.dojo)
        if cursor is None:
            raise ValueError(
                f"dojo {request.dojo!r} has no TRAIN cursor in window {self._window}"
            )
        return cursor
