"""TrainingCursors: what every runway plans a requested step from
(plans/step_planner.md, "Runway"): each planned dojo's drafter, built once
under the run's seed, and its TRAIN cursor over the dojo's view of the
window the training thread last entered. A step is planned from its
dojo's cursor under its own seeds, SeedSequence((run seed, phase index,
step)), so a plan depends only on the steps planned before it, never on
when it is planned.

Not thread-safe: a runway calls it from one thread at a time (the
threaded runway's planner thread, or the training thread while the
planner is idle).
"""

from typing import Any, Mapping

import numpy as np

from src.dojos.resident.planned_dojo import DrafterView, PlannedDojo, StepDrafter
from src.training.resident.dojo_planning import (
    DojoStepPlanner,
    PlannedStep,
    PlanningParts,
)
from src.training.resident.runway import StepRequest
from src.utils.step_planning.example_cursors import CursorState, ExampleCursor


class TrainingCursors:
    """Every planned dojo's drafter and, per window, TRAIN cursor."""

    def __init__(
        self,
        parts: PlanningParts,
        dojos: Mapping[str, PlannedDojo[Any, Any]],
        seed: int,
    ) -> None:
        """Inputs: parts, dojos (the run's), seed (the run's: drafters'
            passes and every step's mod seeds).
        Output: none. Side effects: builds every dojo's drafter; no
            cursor until the first send.
        Exceptions: as PlanningParts.drafters.

        Example:
            >>> cursors = TrainingCursors(parts, dojos, plan.seed)
        """
        self._seed = seed
        self._drafters: Mapping[str, StepDrafter[Any, Any]] = parts.drafters(
            dojos, seed
        )
        self._cursors: dict[str, ExampleCursor[Any]] = {}
        self._window: int | None = None

    def send(self, views: Mapping[str, DrafterView], window: int) -> None:
        """Every named dojo's new TRAIN cursor over its view, at pass 0 of
        window; the other dojos' cursors are dropped (a window that does
        not train a dojo leaves it none).

        Inputs: views (planned dojo name -> view), window.
        Output: none. Side effects: the cursors and window.
        Exceptions: KeyError for a name with no drafter; as
            StepDrafter.training_cursor.

        Example:
            >>> cursors.send({name: dojo.drafter_view()}, 3)
        """
        self._cursors = {
            name: self._drafters[name].training_cursor(view, window)
            for name, view in views.items()
        }
        self._window = window

    def position_of(self, request: StepRequest) -> CursorState:
        """Where request's dojo's cursor is now (where its plan will start).

        Inputs: request. Output: CursorState. Side effects: none.
        Exceptions: as _cursor_for.

        Example:
            >>> before = cursors.position_of(request)
        """
        return self._cursor_for(request).position()

    def planned(self, request: StepRequest, planner: DojoStepPlanner) -> PlannedStep:
        """request's step planned into planner's bay from its dojo's cursor,
        under the step's own seeds.

        Inputs: request, planner (the bay to fill).
        Output: PlannedStep (valid until planner's next step).
        Side effects: overwrites planner's bay; advances the cursor.
        Exceptions: as _cursor_for; ValueError for an ended cursor; as
            DojoStepPlanner.planned.

        Example:
            >>> runway_step = cursors.planned(request, planner)
        """
        cursor = self._cursor_for(request)
        seeds = np.random.SeedSequence((self._seed, request.phase_index, request.step))
        planned = planner.planned(self._drafters[request.dojo], cursor, seeds)
        if planned is None:
            raise ValueError(f"dojo {request.dojo!r}'s TRAIN cursor ended")
        return planned

    def rewind(self, dojo: str, state: CursorState) -> None:
        """Move dojo's cursor back to state.

        Inputs: dojo (one with a cursor), state (its cursor's, this
            window's). Output: none. Side effects: the cursor.
        Exceptions: KeyError for a dojo with no cursor; as
            ExampleCursor.rewind.

        Example:
            >>> cursors.rewind("rarity.mtg", before)
        """
        self._cursors[dojo].rewind(state)

    def _cursor_for(self, request: StepRequest) -> ExampleCursor[Any]:
        """request's dojo's cursor, refusing a request of another window.

        Private helper - consumers are position_of and planned.
        Inputs: request. Output: ExampleCursor. Side effects: none.
        Exceptions: ValueError for another window than the last sent or a
            dojo with no cursor in it.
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
