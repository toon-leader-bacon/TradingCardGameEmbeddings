"""Staging policies: which training window a phase trains in, and when it
changes (Strategy, owned privately by the StageManager).

The StageManager builds a fresh policy for each phase and consults it at
phase start, after every step and when the candidates change, through a
host-only StagingView: no device value, so a consultation per step costs
no synchronization. Further variants (a training loss plateau, a fixed
step count) go behind the same interface; if trigger and selection
variants multiply independently, split the policy into a window trigger
and a window selection (Bridge), not before.
"""

from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

from src.training.resident.stage_windows import TrainingWindow
from src.training.resident.staging_spec import (
    ExhaustionRotationSpec,
    FixedWindowSpec,
    StagingPolicySpec,
)


@dataclass(frozen=True, eq=False)
class StagingView:
    """What a policy may read: host values only.

    budget_bytes: the VRAM budget.
    current: the window in force (None: the phase's first consultation).
    diet: the phase's diet dojos, phase order (Phase.dojo_names).
    candidates: diet dojos neither SATURATED nor quarantined, phase order.
    held_out: the plan's held-out dojos (every training window scores them).
    drawn: per diet dojo, the TRAIN examples it has drawn this phase (a
        running total, read-only; a policy marks where a dojo entered).
    train_examples: per diet dojo, example_count(Split.TRAIN).
    planned_bytes: the device bytes a training window plans for (the
        fixed part plus its units).
    """

    budget_bytes: int
    current: TrainingWindow | None
    diet: tuple[str, ...]
    candidates: tuple[str, ...]
    held_out: frozenset[str]
    drawn: Mapping[str, int]
    train_examples: Mapping[str, int]
    planned_bytes: Callable[[TrainingWindow], int]

    def fits(self, window: TrainingWindow) -> bool:
        """Whether window's planned bytes are within the budget.
        Inputs: window. Output: bool. Side effects: none.
        Exceptions: as planned_bytes.

        Example:
            >>> view.fits(TrainingWindow(frozenset({"a"}), frozenset()))
            True
        """
        return self.planned_bytes(window) <= self.budget_bytes


class StagingPolicy(Protocol):
    """Chooses a phase's training windows."""

    def next_window(self, view: StagingView) -> TrainingWindow | None:
        """The window to train in next.

        Inputs: view.
        Output: a TrainingWindow, or None to keep view.current (never None
            when view.current is None).
        Side effects: the policy's own bookkeeping (one phase's).
        Exceptions: ValueError when the first window cannot fit.

        Example:
            >>> policy.next_window(view)
            TrainingWindow(trained=frozenset({'decks.mtg'}), scored=frozenset())
        """
        ...


class FixedWindow:
    """Every diet dojo and held-out dojo in one window for the whole
    phase. A saturated dojo stays resident, so its round-end validation
    can reactivate it."""

    def next_window(self, view: StagingView) -> TrainingWindow | None:
        """The phase's one window at the first consultation, None after.

        Inputs: view. Output: TrainingWindow or None. Side effects: none.
        Exceptions: ValueError if the window does not fit (naming the
            bytes planned and the budget).

        Example:
            >>> FixedWindow().next_window(first_view)
            TrainingWindow(trained=frozenset({'a', 'b'}), scored=frozenset({'held'}))
        """
        # Only the first consultation chooses
        if view.current is not None:
            return None

        # Every diet dojo beside the held-out ones, refused unless it fits
        result = TrainingWindow(frozenset(view.diet), view.held_out)
        _require_fits(view, result)
        return result


class ExhaustionRotation:
    """Rotates candidates through windows that fit.

    A trained dojo is exhausted once it has drawn passes x its TRAIN
    examples since it entered (draws are with replacement: passes' worth
    of examples, not a guaranteed cover). The window changes when a
    trained dojo is exhausted or the candidates change: the next window
    keeps the unexhausted candidates, and fills from the waiting queue's
    front, in order, until the next one would not fit. A dojo that leaves
    joins the queue's end; its count restarts when it next enters.
    """

    def __init__(self, spec: ExhaustionRotationSpec) -> None:
        """Inputs: spec (its passes already checked > 0).
        Output: none (constructor). Side effects: none.
        Exceptions: none.

        Example:
            >>> policy = ExhaustionRotation(ExhaustionRotationSpec(2.0))
        """
        self._passes = spec.passes
        # The dojos waiting to train, in rotation order
        self._queue: list[str] = []
        # Each trained dojo's drawn total when it entered
        self._entered_at: dict[str, int] = {}
        self._last_candidates: tuple[str, ...] = ()

    def next_window(self, view: StagingView) -> TrainingWindow | None:
        """The first packed window, then a new one when a trained dojo is
        exhausted or the candidates changed; None when nothing changes
        (also when no candidate is left: the current window stays). An
        exhausted dojo picked again (no other candidate fits in its place)
        restarts its count even when the window comes out identical and
        None is returned.

        Inputs: view. Output: TrainingWindow or None.
        Side effects: updates the queue, the entry marks and the last
            candidates seen.
        Exceptions: ValueError if the first window cannot fit (an
            assembly refusal would have caught it).

        Example:
            >>> rotation.next_window(view_after_exhaustion)
            TrainingWindow(trained=frozenset({'b', 'c'}), scored=frozenset())
        """
        # The first consultation: every diet dojo waits, in phase order
        if view.current is None:
            self._queue = list(view.diet)
            self._last_candidates = view.candidates
            return self._packed(view, kept=())

        # Nothing exhausted and the same candidates: keep the window
        exhausted = self._exhausted(view, view.current)
        if not exhausted and view.candidates == self._last_candidates:
            return None
        self._last_candidates = view.candidates
        # No candidate left (all saturated or quarantined): nothing to rotate in
        if not view.candidates:
            return None

        # Keep the unexhausted candidates; the rest rejoin the queue's end
        kept = tuple(
            name
            for name in view.diet
            if name in view.current.trained
            and name in view.candidates
            and name not in exhausted
        )
        self._requeue(view, view.current.trained.difference(kept))
        result = self._packed(view, kept)
        return None if result == view.current else result

    def _exhausted(self, view: StagingView, window: TrainingWindow) -> frozenset[str]:
        """The trained dojos of window that drew passes x their TRAIN
        examples since they entered.

        Private helper - single caller is next_window.
        Inputs: view, window. Output: frozenset. Side effects: none.
        Exceptions: none.
        """
        return frozenset(
            name
            for name in window.trained
            if view.drawn[name] - self._entered_at[name]
            >= self._passes * view.train_examples[name]
        )

    def _requeue(self, view: StagingView, leaving: frozenset[str]) -> None:
        """Append leaving to the queue's end, in phase order.

        Private helper - single caller is next_window.
        Inputs: view (its diet's order), leaving. Output: none.
        Side effects: the queue. Exceptions: none.
        """
        self._queue.extend(name for name in view.diet if name in leaving)

    def _packed(self, view: StagingView, kept: tuple[str, ...]) -> TrainingWindow:
        """kept plus the queue's candidates in order, beside the held-out
        dojos, until the next would not fit; each newly entered dojo
        leaves the queue and its entry mark is set to its drawn total.

        Private helper - single caller is next_window.
        Inputs: view, kept (the dojos staying, phase order).
        Output: TrainingWindow (at least one trained dojo).
        Side effects: the queue; the entry marks.
        Exceptions: ValueError if not even one dojo fits.
        """
        trained = list(kept)

        # The queue's candidates in order, until the next would not fit
        for name in [n for n in self._queue if n in view.candidates]:
            grown = TrainingWindow(frozenset((*trained, name)), view.held_out)
            if not view.fits(grown):
                break
            trained.append(name)
            self._queue.remove(name)
            self._entered_at[name] = view.drawn[name]
        if not trained:
            raise ValueError(
                f"no candidate of {list(view.candidates)} fits the "
                f"{view.budget_bytes} byte budget beside held-out dojos "
                f"{sorted(view.held_out)}"
            )
        return TrainingWindow(frozenset(trained), view.held_out)


def staging_policy_of(spec: StagingPolicySpec) -> StagingPolicy:
    """A fresh policy for spec (fresh: a policy keeps one phase's state).

    Inputs: spec. Output: StagingPolicy. Side effects: none.
    Exceptions: none.

    Example:
        >>> staging_policy_of(ExhaustionRotationSpec(2.0))
        <ExhaustionRotation ...>
    """
    match spec:
        case FixedWindowSpec():
            return FixedWindow()
        case ExhaustionRotationSpec():
            return ExhaustionRotation(spec)


def _require_fits(view: StagingView, window: TrainingWindow) -> None:
    """Raise unless window fits the budget.

    Private helper - single caller is FixedWindow.next_window.
    Inputs: view, window. Output: none. Side effects: none.
    Exceptions: ValueError naming the window's dojos, its planned bytes
        and the budget.
    """
    planned = view.planned_bytes(window)
    if planned > view.budget_bytes:
        raise ValueError(
            f"training {sorted(window.trained)} beside {sorted(window.scored)} "
            f"plans {planned} bytes, over the {view.budget_bytes} byte budget"
        )
