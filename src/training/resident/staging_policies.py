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

import copy
import logging
import math
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Callable, Mapping, Protocol

from src.dojos.resident.stage_tier import ExampleSlice
from src.training.resident.slice_lengths import longest_fitting_length
from src.training.resident.stage_windows import DojoSlice, TrainingWindow
from src.training.resident.staging_spec import (
    ExhaustionRotationSpec,
    FixedWindowSpec,
    StagingPolicySpec,
)

logger = logging.getLogger(__name__)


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
    train_examples: per built dojo (diet, held-out and the rest),
        example_count(Split.TRAIN).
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

    def lone_window(self, view: StagingView, dojo: str) -> TrainingWindow:
        """The smallest window this policy would train dojo in: dojo
        alone beside the held-out dojos, as the shortest slice the policy
        uses (whole when it never slices). What assembly checks fits; for
        ragged tables it is the first such slice, not the heaviest.

        Inputs: view (its held-out dojos and TRAIN counts), dojo (a diet
            dojo). Output: TrainingWindow. Side effects: none.
        Exceptions: none.

        Example:
            >>> policy.lone_window(view, "decks.mtg").trained
            frozenset({'decks.mtg'})
        """
        ...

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

    def upcoming_window(self, view: StagingView) -> TrainingWindow | None:
        """The window next_window is expected to choose at the next change,
        as far as the policy can tell now (a guess: what to stage ahead,
        never a commitment).

        Inputs: view (view.current not None: within a phase).
        Output: TrainingWindow, or None when no change is expected.
        Side effects: none (the policy's bookkeeping is untouched; no
            log line).
        Exceptions: ValueError when the guessed consultation finds no
            window (the caller treats it as no guess).

        Example:
            >>> policy.upcoming_window(view)
            TrainingWindow(trained=frozenset({'b'}), scored=frozenset())
        """
        ...


class FixedWindow:
    """Every diet dojo and held-out dojo in one window for the whole
    phase. A saturated dojo stays resident, so its round-end validation
    can reactivate it. Never slices."""

    def lone_window(self, view: StagingView, dojo: str) -> TrainingWindow:
        """See StagingPolicy: dojo whole.

        Example:
            >>> FixedWindow().lone_window(view, "a").train_slices
            frozenset()
        """
        return TrainingWindow(frozenset({dojo}), view.held_out)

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

    def upcoming_window(self, view: StagingView) -> TrainingWindow | None:
        """See StagingPolicy: None (the window never changes).

        Example:
            >>> FixedWindow().upcoming_window(view) is None
            True
        """
        return None


class _Whole:
    """The admission of a dojo entering whole (the other case of
    _Admission is the ExampleSlice it enters as)."""


_WHOLE = _Whole()

# How a dojo enters a window: whole, or as a slice
_Admission = _Whole | ExampleSlice


@dataclass
class _Progress:
    """One diet dojo's rotation marks (mutable: the policy's bookkeeping).

    entered_at: its drawn total when it last entered. cursor: where its
    next slice starts. slice_entered_at: its drawn total when its current
    slice entered.
    """

    entered_at: int = 0
    cursor: int = 0
    slice_entered_at: int = 0


class ExhaustionRotation:
    """Rotates candidates through windows that fit.

    A trained dojo is exhausted once it has drawn passes x its TRAIN
    examples since it entered (draws are with replacement: passes' worth
    of examples, not a guaranteed cover). The window changes when a
    trained dojo is exhausted, a slice is spent or the candidates change:
    the next window keeps the unexhausted candidates (each with its slice;
    a spent slice replaced by the dojo's next), and fills from the waiting
    queue's front, in order, until the next one would not fit. A dojo that
    leaves joins the queue's end; its count restarts when it next enters.

    Slices: a dojo enters whole when it fits. Otherwise a dojo that would
    train alone (or any, with fill_with_slices) enters as the longest
    slice of its fixed TRAIN order that fits, from its cursor (where its
    last slice stopped, wrapping to 0; kept across its entries within the
    phase), at least min_slice_examples long or the rest of the order. A
    slice is spent once passes x its examples are drawn since it entered;
    the dojo's next slice replaces it wherever the dojo is (a kept dojo
    whose next slice does not fit leaves for the queue). Slice bytes
    depend on which examples a slice holds (ragged tables), so assembly's
    check of the first slice does not cover every later one: a dojo
    training alone takes a shorter slice than min_slice_examples when
    that is all that fits, with a warning. A slice never covers every
    example (that is the whole dojo).
    """

    def __init__(self, spec: ExhaustionRotationSpec) -> None:
        """Inputs: spec (checked by its constructor).
        Output: none (constructor). Side effects: none.
        Exceptions: none.

        Example:
            >>> policy = ExhaustionRotation(ExhaustionRotationSpec(2.0))
        """
        self._passes = spec.passes
        self._min_slice = spec.min_slice_examples
        self._fill_with_slices = spec.fill_with_slices
        # The dojos waiting to train, in rotation order
        self._queue: list[str] = []
        self._progress: dict[str, _Progress] = {}
        self._last_candidates: tuple[str, ...] = ()
        # Whether a short slice is logged (not on a guess's copy)
        self._warns = True

    def lone_window(self, view: StagingView, dojo: str) -> TrainingWindow:
        """See StagingPolicy: dojo as its first min_slice_examples
        examples (whole when it has no more). Later slices of ragged
        tables may need more bytes (see the class docstring).

        Example:
            >>> rotation.lone_window(view, "a").slice_of("a")
            ExampleSlice(start=0, stop=1024)
        """
        if view.train_examples[dojo] <= self._min_slice:
            return TrainingWindow(frozenset({dojo}), view.held_out)
        return _window([dojo], {dojo: ExampleSlice(0, self._min_slice)}, view.held_out)

    def next_window(self, view: StagingView) -> TrainingWindow | None:
        """The first packed window, then a new one when a trained dojo is
        exhausted, a slice is spent or the candidates changed; None when
        nothing changes (also when no candidate is left: the current
        window stays). An exhausted dojo picked again (no other candidate
        fits in its place) restarts its count even when the window comes
        out identical and None is returned.

        Inputs: view. Output: TrainingWindow or None.
        Side effects: updates the queue, the dojos' marks and cursors and
            the last candidates seen; may log a short-slice warning.
        Exceptions: ValueError if no candidate fits (the first window: an
            assembly refusal would have caught it).

        Example:
            >>> rotation.next_window(view_after_exhaustion)
            TrainingWindow(trained=frozenset({'b', 'c'}), scored=frozenset(), ...)
        """
        # The first consultation: every diet dojo waits, in phase order
        if view.current is None:
            self._queue = list(view.diet)
            self._progress = {name: _Progress() for name in view.diet}
            self._last_candidates = view.candidates
            return self._packed(view, (), None, frozenset())

        # Nothing exhausted or spent and the same candidates: keep the window
        exhausted = self._exhausted(view, view.current)
        spent = self._spent_slices(view, view.current) - exhausted
        if not exhausted and not spent and view.candidates == self._last_candidates:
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
        result = self._packed(view, kept, view.current, spent)
        return None if result == view.current else result

    def upcoming_window(self, view: StagingView) -> TrainingWindow | None:
        """See StagingPolicy: the window a silent copy of this policy
        chooses once the trained dojo nearest its change (exhaustion, or a
        spent slice) has drawn the rest of its examples, every other count
        as now. A guess: it ignores the diet's shares, so with uneven
        weights another dojo may change first.

        Example:
            >>> rotation.upcoming_window(view)
            TrainingWindow(trained=frozenset({'b'}), scored=frozenset())
        """
        # The trained dojo with the fewest draws left before a change
        current = view.current
        if current is None:
            return None
        nearest, remaining = self._nearest_change(view, current)

        # A copy consulted as if those draws were made (this policy untouched)
        drawn = dict(view.drawn)
        drawn[nearest] += remaining
        future = replace(view, drawn=MappingProxyType(drawn))
        return self._silent_copy().next_window(future)

    def _silent_copy(self) -> "ExhaustionRotation":
        """A copy with its own queue and marks (Prototype), logging no
        short-slice warning: consulting it leaves this policy as it was.

        Private helper - single caller is upcoming_window.
        Inputs: none. Output: ExhaustionRotation. Side effects: none.
        Exceptions: none.
        """
        result = copy.copy(self)
        result._queue = list(self._queue)
        result._progress = {
            name: replace(marks) for name, marks in self._progress.items()
        }
        result._warns = False
        return result

    def _nearest_change(
        self, view: StagingView, window: TrainingWindow
    ) -> tuple[str, int]:
        """The trained dojo of window with the fewest draws left before it
        is exhausted or its slice is spent, and that many draws (>= 0).

        Private helper - single caller is upcoming_window.
        Inputs: view, window. Output: (dojo, draws). Side effects: none.
        Exceptions: none.
        """
        # The same forms _exhausted and _spent_slices compare (no rounding gap)
        left: dict[str, float] = {}
        for name in window.trained:
            since = view.drawn[name] - self._progress[name].entered_at
            left[name] = self._passes * view.train_examples[name] - since
        for named in window.train_slices:
            since = view.drawn[named.dojo] - self._progress[named.dojo].slice_entered_at
            slice_left = self._passes * named.example_slice.length - since
            left[named.dojo] = min(left[named.dojo], slice_left)

        # The fewest left first; ties in diet order
        order = {name: index for index, name in enumerate(view.diet)}
        nearest = min(left, key=lambda name: (left[name], order[name]))
        return nearest, max(0, math.ceil(left[nearest]))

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
            if view.drawn[name] - self._progress[name].entered_at
            >= self._passes * view.train_examples[name]
        )

    def _spent_slices(
        self, view: StagingView, window: TrainingWindow
    ) -> frozenset[str]:
        """The sliced trained dojos of window that drew passes x their
        slice's examples since it entered.

        Private helper - single caller is next_window.
        Inputs: view, window. Output: frozenset. Side effects: none.
        Exceptions: none.
        """
        return frozenset(
            named.dojo
            for named in window.train_slices
            if view.drawn[named.dojo] - self._progress[named.dojo].slice_entered_at
            >= self._passes * named.example_slice.length
        )

    def _requeue(self, view: StagingView, leaving: frozenset[str]) -> None:
        """Append leaving to the queue's end, in phase order.

        Private helper - consumers are next_window and _packed.
        Inputs: view (its diet's order), leaving. Output: none.
        Side effects: the queue. Exceptions: none.
        """
        self._queue.extend(name for name in view.diet if name in leaving)

    def _packed(
        self,
        view: StagingView,
        kept: tuple[str, ...],
        current: TrainingWindow | None,
        spent: frozenset[str],
    ) -> TrainingWindow:
        """kept (each with its current slice, a spent one replaced by its
        next), then the queue's candidates in order, beside the held-out
        dojos, until the next would not fit; each newly entered dojo
        leaves the queue and its entry mark is set to its drawn total. A
        kept dojo whose next slice does not fit rejoins the queue (and
        waits: it does not re-enter in this packing).

        Private helper - single caller is next_window.
        Inputs: view, kept (the dojos staying, phase order), current (the
            window in force; None at the first), spent (kept dojos whose
            slice is spent).
        Output: TrainingWindow (at least one trained dojo).
        Side effects: the queue; the dojos' marks and cursors.
        Exceptions: ValueError if not even one dojo fits.
        """
        trained: list[str] = []
        slices: dict[str, ExampleSlice] = {}
        leaving: set[str] = set()

        # Kept dojos with unspent slices (or whole) stay as they are
        for name in kept:
            if name in spent:
                continue
            trained.append(name)
            held = None if current is None else current.slice_of(name)
            if held is not None:
                slices[name] = held

        # Spent slices: each dojo's next, beside the rest
        for name in (n for n in kept if n in spent):
            admission = self._admission(view, trained, slices, name, may_slice=True)
            if admission is None:
                leaving.add(name)
                continue
            self._admit(view, trained, slices, name, admission)
        self._requeue(view, frozenset(leaving))

        # The queue's candidates in order, until the next would not fit
        waiting = [n for n in self._queue if n in view.candidates and n not in leaving]
        for name in waiting:
            may_slice = self._fill_with_slices or not trained
            admission = self._admission(view, trained, slices, name, may_slice)
            if admission is None:
                break
            self._queue.remove(name)
            self._progress[name].entered_at = view.drawn[name]
            self._admit(view, trained, slices, name, admission)
        if not trained:
            raise ValueError(
                f"no candidate of {list(view.candidates)} fits the "
                f"{view.budget_bytes} byte budget beside held-out dojos "
                f"{sorted(view.held_out)}"
            )
        return _window(trained, slices, view.held_out)

    def _admission(
        self,
        view: StagingView,
        trained: list[str],
        slices: dict[str, ExampleSlice],
        name: str,
        may_slice: bool,
    ) -> _Admission | None:
        """How name enters beside trained: whole when that fits; else (when
        may_slice) the longest slice from its cursor that fits; None when
        neither does.

        Private helper - single caller is _packed.
        Inputs: view, trained and slices (the window so far), name,
            may_slice. Output: _WHOLE, an ExampleSlice, or None.
        Side effects: may log a short-slice warning. Exceptions: none.
        """
        if view.fits(_window([*trained, name], slices, view.held_out)):
            return _WHOLE
        if not may_slice:
            return None
        return self._longest_slice(view, trained, slices, name)

    def _longest_slice(
        self,
        view: StagingView,
        trained: list[str],
        slices: dict[str, ExampleSlice],
        name: str,
    ) -> ExampleSlice | None:
        """The longest slice of name from its cursor that fits beside the
        window so far (longest_fitting_length: bytes grow with it),
        never every example: at least min_slice_examples long or the rest
        of its order, or (name alone) as short as fits, with a warning;
        None when nothing allowed fits.

        Private helper - single caller is _admission.
        Inputs: view, trained, slices, name. Output: ExampleSlice or None.
        Side effects: may log a warning. Exceptions: none.
        """
        count = view.train_examples[name]
        cursor = self._progress[name].cursor
        start = cursor if cursor < count else 0
        # The longest allowed slice stops at the order's end, short of every example
        longest = count - start - (1 if start == 0 else 0)
        shortest = min(self._min_slice, longest)
        lowest = 1 if not trained else shortest
        if longest < 1 or lowest < 1:
            return None

        def fits(length: int) -> bool:
            """Whether name's slice of length examples fits beside trained."""
            cut = {**slices, name: ExampleSlice(start, start + length)}
            return view.fits(_window([*trained, name], cut, view.held_out))

        # The longest fitting length in [lowest, longest] (fits is monotone)
        low = longest_fitting_length(lowest, longest, fits)
        if low is None:
            return None
        if low < shortest and self._warns:
            logger.warning(
                "dojo %r trains alone on %d examples, under min_slice_examples "
                "(%d): its slice from %d holds heavier examples",
                name,
                low,
                self._min_slice,
                start,
            )
        return ExampleSlice(start, start + low)

    def _admit(
        self,
        view: StagingView,
        trained: list[str],
        slices: dict[str, ExampleSlice],
        name: str,
        admission: _Admission,
    ) -> None:
        """Add name to the window so far as admission says; a slice sets
        its entry mark and moves the cursor to its stop (0 at the order's
        end).

        Private helper - single caller is _packed.
        Inputs: view, trained, slices (both updated), name, admission.
        Output: none. Side effects: trained, slices, name's marks.
        Exceptions: none.
        """
        trained.append(name)
        if isinstance(admission, _Whole):
            return
        slices[name] = admission
        progress = self._progress[name]
        progress.slice_entered_at = view.drawn[name]
        progress.cursor = admission.stop % view.train_examples[name]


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


def _window(
    trained: list[str], slices: Mapping[str, ExampleSlice], held_out: frozenset[str]
) -> TrainingWindow:
    """trained (slices' dojos as their slice) beside held_out.

    Private helper - consumers are ExhaustionRotation's methods.
    Inputs: trained, slices (of trained dojos), held_out.
    Output: TrainingWindow. Side effects: none. Exceptions: none.
    """
    return TrainingWindow(
        frozenset(trained),
        held_out,
        frozenset(DojoSlice(name, cut) for name, cut in slices.items()),
    )
