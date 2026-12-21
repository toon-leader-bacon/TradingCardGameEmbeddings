"""InlineRunway: the runway's synchronous form (runway.py; plans/
step_planner.md, "Runway"): a requested step is planned on the training
thread when it is taken, into one bay, from TrainingCursors. At most one
request waits at a time; it has not peeked its cursor until it is taken,
so cancelling it needs no rewind. Every take counts as starved (the
training thread plans it). A take first waits out the copy of the step
released before it (the one bay is refilled only once its copy is over).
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
from src.training.resident.step_copies import CopyEvent
from src.training.resident.training_cursors import TrainingCursors


class InlineRunway:
    """Satisfies Runway: plans each step when it is taken."""

    def __init__(
        self,
        parts: PlanningParts,
        dojos: Mapping[str, PlannedDojo[Any, Any]],
        seed: int,
        pinned: bool = False,
    ) -> None:
        """Inputs: parts, dojos (the run's), seed (the run's: drafters'
            passes and every step's mod seeds), pinned (a page-locked
            bay, for non-blocking copies; needs a GPU).
        Output: none. Side effects: allocates one bay; builds every
            dojo's drafter. Exceptions: as TrainingCursors.

        Example:
            >>> runway = InlineRunway(parts, dojos, plan.seed)
        """
        self._planner = DojoStepPlanner(parts, pinned)
        self._cursors = TrainingCursors(parts, dojos, seed)
        self._pending: StepRequest | None = None
        self._last_taken: tuple[int, int] | None = None
        self._taken = 0
        self._unreleased: int | None = None
        self._landed: CopyEvent | None = None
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
        # Validate inputs; the bay's last copy is over before it is refilled
        self._require_running()
        self._require_released()
        request = self._taken_request(step)
        self._wait_for_copy()

        # Plan it now
        self._last_taken = request.place
        self._taken += 1
        result = RunwayStep(request, self._cursors.planned(request, self._planner))
        self._unreleased = step
        return result

    def release(self, step: int, landed: CopyEvent | None) -> None:
        """See Runway: the next take waits for landed.

        Example:
            >>> runway.release(17, copied.landed)
        """
        if self._unreleased != step:
            raise RunwayFault(
                f"step {step} is released but {self._unreleased} is the taken one"
            )
        self._unreleased = None
        self._landed = landed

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
        """See Runway: drops the held request and waits out the last copy;
        no thread to join.

        Example:
            >>> runway.stop()
        """
        self._pending = None
        self._stopped = True
        self._wait_for_copy()

    def _require_released(self) -> None:
        """Refuse a take while the last taken step is unreleased.

        Private helper - single consumer is take. Inputs: none.
        Output: none. Side effects: none. Exceptions: RunwayFault.
        """
        if self._unreleased is not None:
            raise RunwayFault(f"step {self._unreleased} is taken and not released")

    def _wait_for_copy(self) -> None:
        """Wait out the last released step's copy, then forget it.

        Private helper - consumers are take and stop. Inputs: none.
        Output: none. Side effects: waits.
        Exceptions: RuntimeError from the copy event (a device error).
        """
        if self._landed is not None:
            self._landed.wait()
            self._landed = None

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
