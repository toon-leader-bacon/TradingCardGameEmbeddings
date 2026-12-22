"""ThreadedRunway: the runway that plans ahead (runway.py; plans/
step_planner.md, "Runway"). A planner thread of its own plans each
requested step, strictly in request order, into one of depth + 1 bays
(depth plans ready ahead, plus the taken one), while the training thread
trains the steps before it.

Bays move free -> filling -> ready -> taken -> in flight -> free: the
planner thread fills a free bay with the oldest unplanned request and
publishes the outcome (the plan, or the planner's exception) with the
bay's READY state in one locked block; take hands the plan to the
training thread; release puts the bay in flight with its copy event
(step_copies.py). The planner takes an in-flight bay as free once
its event is done (queried, non-blocking); when every bay is busy and
one is in flight, it waits on that event outside the lock. Pinned bays
(on a GPU) make the copy non-blocking.

Plans equal the inline runway's: each step is planned from its dojo's
cursor where the steps before it left it, under its own seeds
(TrainingCursors), whatever the runway's depth or timing. A planner
exception is kept with its request and raised by take; cancel_pending
drops it with the request. While the thread runs, the interpreter's
switch interval is set to PLANNER_SWITCH_INTERVAL_S (and restored by
stop).

Not thread-safe for its callers: one training thread calls every
method.
"""

import enum
import logging
import sys
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from src.dojos.resident.planned_dojo import DrafterView, PlannedDojo
from src.training.resident.dojo_planning import (
    DojoStepPlanner,
    PlannedStep,
    PlanningParts,
)
from src.training.resident.runway import (
    RunwayCounts,
    RunwayFault,
    RunwayStep,
    StepRequest,
)
from src.training.resident.step_copies import CopyEvent
from src.training.resident.training_cursors import TrainingCursors
from src.utils.step_planning.example_cursors import CursorState

logger = logging.getLogger(__name__)

# Seconds between the interpreter's thread switches while the planner
# runs: Python's default. Shorter intervals cost the training thread
# host time (0.5 ms: about +0.34 ms a step and 8% wall at B 1,024), and
# 1-20 ms all measured alike
# (experiments/2026-12-22_planner_contention).
PLANNER_SWITCH_INTERVAL_S = 0.005


class _BayState(enum.Enum):
    """Where a bay is in its cycle (module docstring)."""

    FREE = enum.auto()
    FILLING = enum.auto()
    READY = enum.auto()
    TAKEN = enum.auto()
    IN_FLIGHT = enum.auto()


@dataclass(eq=False)
class _Bay:
    """One bay: planner (the DojoStepPlanner owning its StepBuffers),
    state, landed (its copy's event while IN_FLIGHT, else None). Mutated
    under the runway's lock only."""

    planner: DojoStepPlanner
    state: _BayState = _BayState.FREE
    landed: CopyEvent | None = None


@dataclass(frozen=True, eq=False)
class _Planned:
    """A plan that succeeded: before (its dojo's cursor state where it
    started), planned."""

    before: CursorState
    planned: PlannedStep


@dataclass(frozen=True, eq=False)
class _Failed:
    """A plan that raised: before (the cursor state where it started;
    None when finding the cursor raised), error."""

    before: CursorState | None
    error: Exception


_PlanOutcome = _Planned | _Failed


@dataclass(eq=False)
class _QueuedStep:
    """A requested step not yet taken: request; bay (None until the
    planner starts it); outcome (None until its bay is READY: both set in
    one locked block)."""

    request: StepRequest
    bay: _Bay | None = None
    outcome: _PlanOutcome | None = None


class ThreadedRunway:
    """Satisfies Runway: a planner thread plans requested steps ahead."""

    def __init__(
        self,
        parts: PlanningParts,
        dojos: Mapping[str, PlannedDojo[Any, Any]],
        seed: int,
        depth: int,
        pinned: bool = False,
    ) -> None:
        """Inputs: parts, dojos (the run's), seed (the run's), depth (>= 1:
            the plans that may be ready ahead of the taken step), pinned
            (page-locked bays, for non-blocking copies; needs a GPU).
        Output: none. Side effects: builds every dojo's drafter; allocates
            depth + 1 bays. The thread starts at the first request.
        Exceptions: ValueError for depth < 1; as TrainingCursors.

        Example:
            >>> runway = ThreadedRunway(parts, dojos, plan.seed, 2)
        """
        if depth < 1:
            raise ValueError(f"a threaded runway's depth is >= 1, not {depth}")
        self._cursors = TrainingCursors(parts, dojos, seed)
        self._bays = [_Bay(DojoStepPlanner(parts, pinned)) for _ in range(depth + 1)]
        self._queue: deque[_QueuedStep] = deque()
        self._lock = threading.Condition()
        self._taken: _Bay | None = None
        self._last_requested: tuple[int, int] | None = None
        self._last_taken: tuple[int, int] | None = None
        self._counts = _Counts()
        self._thread: threading.Thread | None = None
        self._cancelling = False
        self._stopping = False
        self._failure: BaseException | None = None
        self._switch_interval_before: float | None = None

    def request(self, request: StepRequest) -> None:
        """See Runway: queued behind every queued step; the planner thread
        starts at the first.

        Example:
            >>> runway.request(StepRequest(0, 17, "rarity.mtg", 1))
        """
        with self._lock:
            # Validate inputs
            self._require_running()
            self._require_after_last(request)

            # Queue it and wake the planner
            self._queue.append(_QueuedStep(request))
            self._last_requested = request.place
            self._start_thread()
            self._lock.notify_all()

    def take(self, step: int) -> RunwayStep:
        """See Runway: waits for the oldest queued step's plan.

        Example:
            >>> runway.take(17).planned.fill.examples_kept
            1024
        """
        with self._lock:
            # Validate inputs; the previous step was released
            self._require_running()
            self._require_released()
            queued = self._oldest_for(step)

            # Wait for its plan (counted as starved when not ready yet)
            self._counts.record_take(queued.outcome is not None, self._ready_count())
            self._wait_for(lambda: queued.outcome is not None)
            self._require_running()
            self._queue.popleft()
            self._last_taken = queued.request.place
            try:
                return self._handed_over(queued)
            finally:
                # A failed plan's bay is free now: wake the planner
                self._lock.notify_all()

    def release(self, step: int, landed: CopyEvent | None) -> None:
        """See Runway: the bay goes IN_FLIGHT with landed (FREE for None).

        Example:
            >>> runway.release(17, copied.landed)
        """
        with self._lock:
            # Validate inputs
            bay = self._taken_bay_of(step)

            # In flight until its copy is over; wake the planner
            bay.state = _BayState.FREE if landed is None else _BayState.IN_FLIGHT
            bay.landed = landed
            self._taken = None
            self._lock.notify_all()

    def cancel_pending(self) -> None:
        """See Runway: bays in flight stay in flight.

        Example:
            >>> runway.cancel_pending()
        """
        with self._lock:
            # Hold the planner back and wait out a plan in progress
            self._cancelling = True
            try:
                self._wait_for(lambda: not self._filling())

                # Drop the queue; its cursors go back to its first plans'
                # starts
                dropped = list(self._queue)
                self._queue.clear()
                self._free_bays_of(dropped)
                self._last_requested = self._last_taken
                self._rewind_cursors(dropped)
            finally:
                self._cancelling = False
                self._lock.notify_all()

    def send_views(self, views: Mapping[str, DrafterView], window: int) -> None:
        """See Runway: also refused while a plan is in progress, and
        RunwayFault once stopped or its thread failed.

        Example:
            >>> runway.send_views({name: dojo.drafter_view()}, 3)
        """
        with self._lock:
            self._require_running()
            if self._queue or self._filling():
                raise ValueError("views changed while a step is requested")
            self._cursors.send(views, window)

    def read_counts(self) -> RunwayCounts:
        """See Runway.

        Example:
            >>> runway.read_counts().starved
            0
        """
        with self._lock:
            return self._counts.read()

    def stop(self) -> None:
        """See Runway: the thread finishes a plan in progress, then ends;
        every copy in flight is waited out.

        Example:
            >>> runway.stop()
        """
        # Tell the planner, then wait for it outside the lock
        with self._lock:
            self._stopping = True
            self._queue.clear()
            self._lock.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join()
        self._wait_in_flight()

        # Every bay free; the switch interval as it was
        with self._lock:
            self._thread = None
            for bay in self._bays:
                bay.state = _BayState.FREE
                bay.landed = None
            self._taken = None
        self._restore_switch_interval()

    def _plan_requests(self) -> None:
        """The planner thread: plan each queued step in order until stop;
        each outcome is published with its bay's READY state under the
        lock. A failure outside a plan halts the runway (take raises it).

        Private helper - single consumer is the thread _start_thread
        starts. Inputs: none. Output: none.
        Side effects: fills bays; advances cursors.
        Exceptions: none (kept in _failure).
        """
        try:
            # The next step to plan, until stopped
            while True:
                work = self._next_work()
                if work is None:
                    return
                if not isinstance(work, tuple):
                    # Every bay busy: wait out the copy of one in flight
                    work.wait()
                    continue
                queued, bay = work
                outcome = self._outcome_of(queued.request, bay)
                with self._lock:
                    queued.outcome = outcome
                    bay.state = _BayState.READY
                    self._lock.notify_all()
        except BaseException as failure:  # noqa: B902 - kept for take
            with self._lock:
                self._failure = failure
                self._lock.notify_all()

    def _next_work(self) -> tuple[_QueuedStep, _Bay] | CopyEvent | None:
        """Wait for an unplanned queued step and a free bay (not while
        cancelling); the bay becomes FILLING for it. With a step waiting
        and no bay free but one in flight, that bay's copy event instead
        (the caller waits on it outside the lock). None once stopping.

        Private helper - single consumer is _plan_requests.
        Inputs: none. Output: (queued step, bay), CopyEvent or None.
        Side effects: waits on the lock; the bay's state, the step's bay.
        Exceptions: none.
        """
        with self._lock:
            while True:
                if self._stopping:
                    return None
                queued = self._unplanned()
                bay = self._free_bay()
                if not self._cancelling and queued is not None and bay is not None:
                    bay.state = _BayState.FILLING
                    queued.bay = bay
                    return queued, bay
                in_flight = self._in_flight_copy()
                if (
                    not self._cancelling
                    and queued is not None
                    and in_flight is not None
                ):
                    return in_flight
                self._lock.wait()

    def _outcome_of(self, request: StepRequest, bay: _Bay) -> _PlanOutcome:
        """request planned into bay, outside the lock: its cursor state
        first, then the plan, or the exception that stopped either.

        Private helper - single consumer is _plan_requests.
        Inputs: request, bay (FILLING, request's). Output: _PlanOutcome.
        Side effects: the bay's buffers; the cursor.
        Exceptions: none (an Exception becomes _Failed).
        """
        before: CursorState | None = None
        try:
            before = self._cursors.position_of(request)
            return _Planned(before, self._cursors.planned(request, bay.planner))
        except Exception as error:
            return _Failed(before, error)

    def _wait_for(self, done: Callable[[], bool]) -> None:
        """Wait on the lock until done() or the runway halts (stopping, or
        the thread failed). Private helper - consumers are take and
        cancel_pending. Inputs: done (read under the lock). Output: none.
        Side effects: waits. Exceptions: none."""
        self._lock.wait_for(
            lambda: done() or self._stopping or self._failure is not None
        )

    def _require_running(self) -> None:
        """Refuse a stopped runway or one whose thread failed.

        Private helper - consumers are request, take and send_views.
        Inputs: none. Output: none. Side effects: none.
        Exceptions: RunwayFault (from the thread's failure, if any).
        """
        if self._failure is not None:
            raise RunwayFault("the planner thread failed") from self._failure
        if self._stopping:
            raise RunwayFault("the runway is stopped")

    def _require_after_last(self, request: StepRequest) -> None:
        """Refuse a place not after the last requested (or, with none
        queued since a cancel, the last taken) one.

        Private helper - single consumer is request.
        Inputs: request. Output: none. Side effects: none.
        Exceptions: RunwayFault for a place out of order.
        """
        last = self._last_requested
        if last is not None and request.place <= last:
            raise RunwayFault(
                f"step {request.place} (phase, step) is requested after {last}"
            )

    def _oldest_for(self, step: int) -> _QueuedStep:
        """The oldest queued step, which must be step.

        Private helper - single consumer is take.
        Inputs: step. Output: _QueuedStep. Side effects: none.
        Exceptions: RunwayFault for none queued or another step.
        """
        if not self._queue:
            raise RunwayFault(f"step {step} is taken but none is requested")
        oldest = self._queue[0]
        if oldest.request.step != step:
            raise RunwayFault(
                f"step {step} is taken but {oldest.request.step} is requested next"
            )
        return oldest

    def _handed_over(self, queued: _QueuedStep) -> RunwayStep:
        """queued's plan as a taken step (its bay TAKEN), or its planner
        exception raised (its bay FREE).

        Private helper - single consumer is take.
        Inputs: queued (planned, dequeued). Output: RunwayStep.
        Side effects: its bay's state; _taken.
        Exceptions: the planner's exception for that step.
        """
        outcome = queued.outcome
        bay = queued.bay
        assert outcome is not None and bay is not None  # take waited for both
        if isinstance(outcome, _Failed):
            bay.state = _BayState.FREE
            raise outcome.error
        bay.state = _BayState.TAKEN
        self._taken = bay
        return RunwayStep(queued.request, outcome.planned)

    def _require_released(self) -> None:
        """Refuse a take while the last taken step is unreleased.

        Private helper - single consumer is take. Inputs: none.
        Output: none. Side effects: none. Exceptions: RunwayFault.
        """
        if self._taken is not None:
            raise RunwayFault(
                f"step {self._last_taken} (phase, step) is taken and not released"
            )

    def _taken_bay_of(self, step: int) -> _Bay:
        """The bay of the taken, unreleased step, which must be step.

        Private helper - single consumer is release. Inputs: step.
        Output: _Bay (TAKEN). Side effects: none.
        Exceptions: RunwayFault for no such step.
        """
        taken, last = self._taken, self._last_taken
        if taken is None or last is None or last[1] != step:
            held = None if taken is None or last is None else last[1]
            raise RunwayFault(f"step {step} is released but {held} is the taken one")
        return taken

    def _in_flight_copy(self) -> CopyEvent | None:
        """The copy event of a bay IN_FLIGHT, if any (any one: each is
        waited out in turn). Private helper - single consumer is _next_work.
        Inputs: none. Output: CopyEvent or None. Side effects: none.
        Exceptions: none."""
        return next(iter(self._in_flight_events()), None)

    def _in_flight_events(self) -> list[CopyEvent]:
        """Every IN_FLIGHT bay's copy event (release sets the two
        together). Private helper - consumers are _in_flight_copy and
        _wait_in_flight. Inputs: none. Output: list. Side effects: none.
        Exceptions: none."""
        return [
            bay.landed
            for bay in self._bays
            if bay.state is _BayState.IN_FLIGHT and bay.landed is not None
        ]

    def _wait_in_flight(self) -> None:
        """Wait out every IN_FLIGHT bay's copy (outside the lock: the
        planner thread has ended).

        Private helper - single consumer is stop. Inputs: none.
        Output: none. Side effects: waits. Exceptions: none.
        """
        with self._lock:
            landed = self._in_flight_events()
        for event in landed:
            event.wait()

    def _rewind_cursors(self, dropped: list[_QueuedStep]) -> None:
        """Each dropped dojo's cursor back to its earliest dropped plan's
        start (planning is in order, so a later dropped plan of the dojo
        started after it). A step never started, or whose cursor could
        not be found, recorded no start and is skipped; a failed plan
        left its cursor at its start.

        Private helper - single consumer is cancel_pending.
        Inputs: dropped (in request order). Output: none.
        Side effects: the cursors. Exceptions: as TrainingCursors.rewind.
        """
        starts: dict[str, CursorState] = {}
        for queued in dropped:
            outcome = queued.outcome
            if outcome is None or outcome.before is None:
                continue
            starts.setdefault(queued.request.dojo, outcome.before)
        for dojo, state in starts.items():
            self._cursors.rewind(dojo, state)

    def _free_bays_of(self, dropped: list[_QueuedStep]) -> None:
        """Every dropped step's bay FREE. Private helper - single consumer
        is cancel_pending. Inputs: dropped. Output: none.
        Side effects: bay states. Exceptions: none."""
        for queued in dropped:
            if queued.bay is not None:
                queued.bay.state = _BayState.FREE

    def _unplanned(self) -> _QueuedStep | None:
        """The oldest queued step the planner has not started. Private
        helper - single consumer is _next_work. Inputs: none.
        Output: _QueuedStep or None. Side effects: none. Exceptions: none."""
        return next((queued for queued in self._queue if queued.bay is None), None)

    def _free_bay(self) -> _Bay | None:
        """A FREE bay, if any; an IN_FLIGHT one whose copy is done becomes
        FREE first. Private helper - single consumer is _next_work.
        Inputs: none. Output: _Bay or None.
        Side effects: in-flight bays' states.
        Exceptions: RuntimeError from a copy event (a device error)."""
        for bay in self._bays:
            if bay.state is _BayState.IN_FLIGHT and (
                bay.landed is None or bay.landed.done()
            ):
                bay.state = _BayState.FREE
                bay.landed = None
        return next((bay for bay in self._bays if bay.state is _BayState.FREE), None)

    def _filling(self) -> bool:
        """A bay is FILLING. Private helper - consumers are cancel_pending
        and send_views. Inputs: none. Output: bool. Side effects: none.
        Exceptions: none."""
        return any(bay.state is _BayState.FILLING for bay in self._bays)

    def _ready_count(self) -> int:
        """Queued steps whose plan is ready. Private helper - single
        consumer is take. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return sum(queued.outcome is not None for queued in self._queue)

    def _start_thread(self) -> None:
        """Start the planner thread (a daemon) and lower the switch
        interval (logged), once. The interval is process-wide: one
        threaded runway runs at a time.

        Private helper - single consumer is request.
        Inputs: none. Output: none.
        Side effects: a thread; sys.setswitchinterval; logs.
        Exceptions: none.
        """
        if self._thread is not None:
            return
        self._switch_interval_before = sys.getswitchinterval()
        sys.setswitchinterval(PLANNER_SWITCH_INTERVAL_S)
        logger.info(
            "planner runway: %d bays; switch interval %.4f s (was %.4f s)",
            len(self._bays),
            PLANNER_SWITCH_INTERVAL_S,
            self._switch_interval_before,
        )
        self._thread = threading.Thread(
            target=self._plan_requests, name="step-planner", daemon=True
        )
        self._thread.start()

    def _restore_switch_interval(self) -> None:
        """The switch interval back to what _start_thread found, once.
        Private helper - single consumer is stop. Inputs: none.
        Output: none. Side effects: sys.setswitchinterval.
        Exceptions: none."""
        if self._switch_interval_before is not None:
            sys.setswitchinterval(self._switch_interval_before)
            self._switch_interval_before = None


@dataclass
class _Counts:
    """The takes since the last read (mutable, under the runway's lock)."""

    taken: int = 0
    starved: int = 0
    ready_plans: int = 0

    def record_take(self, ready: bool, ready_plans: int) -> None:
        """One take: ready (its plan was), ready_plans (ready at the take).
        Inputs: as named. Output: none. Side effects: the counts.
        Exceptions: none."""
        self.taken += 1
        self.starved += not ready
        self.ready_plans += ready_plans

    def read(self) -> RunwayCounts:
        """The counts, then zeroed. Inputs: none. Output: RunwayCounts.
        Side effects: zeroes them. Exceptions: none."""
        result = RunwayCounts(self.taken, self.starved, self.ready_plans)
        self.taken = self.starved = self.ready_plans = 0
        return result
