"""InlineRunway: the runway's synchronous form (runway.py; plans/
step_planner.md, "Runway"): a requested step is planned on the training
thread when it is taken, into one bay, from TrainingCursors. At most one
request waits at a time; it has not peeked its cursor until it is taken,
so cancelling it needs no rewind. Every take counts as starved (the
training thread plans it).
"""

from typing import Any, Mapping

from src.dojos.resident.planned_dojo import DrafterView, PlannedDojo
from src.training.resident.dojo_planning import DojoStepPlanner, PlanningParts
from src.training.resident.runway import (
    RunwayCounts,
    RunwayFault,
    RunwayStep,
    StepRequest,
)
from src.training.resident.training_cursors import TrainingCursors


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
            dojo's drafter. Exceptions: as TrainingCursors.

        Example:
            >>> runway = InlineRunway(parts, dojos, plan.seed)
        """
        self._planner = DojoStepPlanner(parts)
        self._cursors = TrainingCursors(parts, dojos, seed)
        self._pending: StepRequest | None = None
        self._last_taken: tuple[int, int] | None = None
        self._taken = 0
        self._stopped = False

    def request(self, request: StepRequest) -> None:
        """See Runway: held until take (one at a time; a second, or one
        not after the last taken place, is a RunwayFault).

        Example:
            >>> runway.request(StepRequest(0, 17, "rarity.mtg", 1))
        """
        self._require_running()
        if self._pending is not None:
            raise RunwayFault(
                f"step {self._pending.step} is requested and not yet taken"
            )
        if self._last_taken is not None and request.place <= self._last_taken:
            raise RunwayFault(
                f"step {request.place} (phase, step) is requested after "
                f"{self._last_taken}"
            )
        self._pending = request

    def take(self, step: int) -> RunwayStep:
        """See Runway: the held request planned now from its dojo's cursor.

        Exceptions: also as TrainingCursors.planned.

        Example:
            >>> runway.take(17).planned.fill.examples_kept
            1024
        """
        self._require_running()
        request = self._taken_request(step)
        self._last_taken = request.place
        self._taken += 1
        return RunwayStep(request, self._cursors.planned(request, self._planner))

    def cancel_pending(self) -> None:
        """See Runway: the held request, if any, is dropped (it peeked
        nothing).

        Example:
            >>> runway.cancel_pending()
        """
        self._pending = None

    def send_views(self, views: Mapping[str, DrafterView], window: int) -> None:
        """See Runway.

        Example:
            >>> runway.send_views({name: dojo.drafter_view()}, 3)
        """
        if self._pending is not None:
            raise ValueError("views changed while a step is requested")
        self._cursors.send(views, window)

    def read_counts(self) -> RunwayCounts:
        """See Runway: every take starved, none ready ahead.

        Example:
            >>> runway.read_counts().starved
            200
        """
        result = RunwayCounts(self._taken, self._taken, 0)
        self._taken = 0
        return result

    def stop(self) -> None:
        """See Runway: drops the held request; no thread to join.

        Example:
            >>> runway.stop()
        """
        self._pending = None
        self._stopped = True

    def _require_running(self) -> None:
        """Refuse a stopped runway. Private helper - consumers are request
        and take. Inputs: none. Output: none. Side effects: none.
        Exceptions: RunwayFault once stopped."""
        if self._stopped:
            raise RunwayFault("the runway is stopped")

    def _taken_request(self, step: int) -> StepRequest:
        """The held request, which must be step's; it is no longer held.

        Private helper - single consumer is take. Inputs: step.
        Output: StepRequest. Side effects: clears the held request.
        Exceptions: RunwayFault for none held or another step.
        """
        request = self._pending
        self._pending = None
        if request is None or request.step != step:
            held = None if request is None else request.step
            raise RunwayFault(f"step {step} is taken but {held} was requested")
        return request
