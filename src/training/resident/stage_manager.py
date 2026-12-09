"""StageManager: keeps the device within a VRAM budget and decides what
is resident.

Always resident, never units: X, the model, the encoder optimizer and an
activation reserve (the run's fixed bytes). Everything else is a unit
(stage_units.py) moved between StageTier.DEVICE and StageTier.PINNED.

A window (stage_windows.py) is a span of steps in which no unit moves.
A phase's training windows come from its staging policy
(staging_policies.py; Strategy, built fresh per phase), consulted at
phase start, after every step and when the candidates change. Sweeps
pack every dojo's scoring parts into the fewest validation windows that
fit, first-fit in config order (mechanism, not policy).

At a boundary the window's units must be resident. A unit outside the
window stays where it is unless the window does not fit beside the units
already resident; then every unit outside the window is benched before
any of the window's load. A dojo's TRAIN tables resident as another
slice than the window's are dropped before anything loads (a cheap drop:
the pinned copy stays; its head and scoring tables stay too), so the
device never holds both slices.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from src.dojos.resident.resident_dojo import ResidentDojo
from src.dojos.resident.stage_tier import DojoPart, ExampleSlice, StageTier
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable
from src.training.plan import Phase
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.stage_units import (
    DeckTableUnit,
    DojoUnit,
    SlicedTrainUnit,
    StageUnit,
    UnitCatalog,
)
from src.training.resident.stage_windows import (
    StageWindow,
    TrainingWindow,
    ValidationWindow,
)
from src.training.resident.staging_policies import (
    StagingPolicy,
    StagingView,
    staging_policy_of,
)
from src.training.resident.staging_spec import StagingPolicySpec


@dataclass
class _OpenPhase:
    """The phase in progress (mutable: the manager's own bookkeeping).

    policy: the phase's fresh staging policy. current: the training
    window in force. diet: the phase's dojos, phase order (its
    dojo_names). candidates: the diet dojos neither SATURATED nor
    quarantined, phase order.
    held_out: the plan's. drawn: per diet dojo, TRAIN examples drawn this
    phase.
    """

    policy: StagingPolicy
    current: TrainingWindow
    diet: tuple[str, ...]
    candidates: tuple[str, ...]
    held_out: frozenset[str]
    drawn: dict[str, int]


class StageManager:
    """Chooses each phase's windows through its staging policy and moves
    units between tiers."""

    def __init__(
        self,
        budget_bytes: int,
        fixed_bytes: int,
        dojos: Mapping[str, ResidentDojo[Any]],
        heads: HeadOptimizers,
        deck_tables: Mapping[DeckSourceId, DeckTable],
        staging: StagingPolicySpec,
    ) -> None:
        """Inputs: budget_bytes (> 0, the VRAM budget), fixed_bytes (>= 0,
            the always-resident part), dojos (every built dojo, by name, in
            config order, all in PINNED, registered with heads), heads
            (their optimizers: the state multiplier, and the state that
            follows a moved head), deck_tables (every table the dojos
            read, DeckTables.built(), all PINNED), staging (the policy
            each phase gets a fresh instance of).
        Output: none (constructor). Side effects: reads each dojo's
            footprint, deck sources and TRAIN example count.
        Exceptions: ValueError if budget_bytes <= 0, fixed_bytes < 0,
            fixed_bytes exceeds budget_bytes, or UnitCatalog refuses the
            dojos or tables.

        Example:
            >>> stage = StageManager(14 * 2**30, fixed, dojos, heads,
            ...                      deck_tables.built(), FixedWindowSpec())
        """
        # Validate inputs: the fixed part alone must fit
        _require_fixed_fits(budget_bytes, fixed_bytes)
        self._budget = budget_bytes
        self._fixed = fixed_bytes
        self._dojos = dojos
        self._heads = heads
        self._deck_tables = deck_tables
        self._staging = staging
        self._units = UnitCatalog(dojos, heads, deck_tables)
        self._resident: frozenset[StageUnit] = frozenset()
        self._phase: _OpenPhase | None = None

    def check_phase(self, phase: Phase, held_out: frozenset[str]) -> None:
        """Assembly's refusals for one phase: each diet dojo's lone window
        (StagingPolicy.lone_window: alone beside the held-out dojos, as
        the policy's shortest slice) must fit (so every dojo's scoring
        parts fit alone in a validation window too: they are a subset),
        and the policy's first window must fit (FixedWindow: the whole
        phase).

        Inputs: phase, held_out (the plan's held_out_dojos).
        Output: none. Side effects: none (the policy consulted is a
            fresh one, discarded).
        Exceptions: ValueError naming the phase, the dojo and the sizes;
            ValueError for a name that is not a built dojo.

        Example:
            >>> stage.check_phase(plan.phases[0], plan.held_out_dojos)
        """
        view = self._first_view(phase, held_out)
        policy = staging_policy_of(self._staging)

        # Each diet dojo trains alone beside the held-out dojos
        for name in phase.dojo_names:
            self._require_fits(policy.lone_window(view, name), phase)

        # The policy's first window (FixedWindow refuses a phase that does not fit)
        policy.next_window(view)

    def open_phase(self, phase: Phase, held_out: frozenset[str]) -> TrainingWindow:
        """Start phase: a fresh policy, every dojo a candidate, the drawn
        counts at zero; enter the policy's first window.

        Inputs: phase, held_out (the plan's held_out_dojos).
        Output: the first TrainingWindow, entered.
        Side effects: moves units (enter); replaces the open phase.
        Exceptions: as check_phase; torch.OutOfMemoryError from a move.

        Example:
            >>> window = stage.open_phase(phase, plan.held_out_dojos)
        """
        policy = staging_policy_of(self._staging)
        result = policy.next_window(self._first_view(phase, held_out))
        if result is None:
            raise ValueError(
                f"the staging policy chose no first window for {phase.name!r}"
            )
        self.enter(result)
        self._phase = _OpenPhase(
            policy=policy,
            current=result,
            diet=phase.dojo_names,
            candidates=phase.dojo_names,
            held_out=held_out,
            drawn={name: 0 for name in phase.dojo_names},
        )
        return result

    def record_step(self, dojo: str, examples: int) -> TrainingWindow | None:
        """Count a step's TRAIN examples and consult the policy.

        Inputs: dojo (a trained dojo of the current window), examples
            (>= 0, the order's CardOrder.examples).
        Output: the new TrainingWindow, already entered, or None when the
            window stays.
        Side effects: the drawn count; may move units.
        Exceptions: RuntimeError if no phase is open; ValueError if dojo
            is not in the phase's diet or examples < 0;
            torch.OutOfMemoryError from a move.

        Example:
            >>> stage.record_step("decks.mtg", 1024)
        """
        state = self._open()
        if dojo not in state.drawn:
            raise ValueError(f"{dojo!r} is not in the phase's diet {list(state.diet)}")
        if examples < 0:
            raise ValueError(f"a step draws >= 0 examples, got {examples}")
        state.drawn[dojo] += examples
        return self._consulted(state)

    def set_candidates(self, candidates: frozenset[str]) -> TrainingWindow | None:
        """Round end: the diet dojos neither SATURATED nor quarantined;
        consult the policy.

        Inputs: candidates (a subset of the phase's diet).
        Output: as record_step.
        Side effects: the candidates; may move units.
        Exceptions: RuntimeError if no phase is open; ValueError for a
            candidate outside the diet; torch.OutOfMemoryError.

        Example:
            >>> stage.set_candidates(frozenset({"decks.mtg"}))
        """
        state = self._open()
        outside = sorted(candidates - set(state.diet))
        if outside:
            raise ValueError(f"candidates {outside} are not in the phase's diet")
        state.candidates = tuple(name for name in state.diet if name in candidates)
        return self._consulted(state)

    def sweep_windows(self, dojos: frozenset[str]) -> tuple[ValidationWindow, ...]:
        """dojos' scoring parts packed first-fit, in config order, into
        the fewest validation windows that fit (one when all fit). Not
        entered.

        Inputs: dojos (built dojo names; empty gives none).
        Output: tuple of ValidationWindows covering dojos once each.
        Side effects: none.
        Exceptions: ValueError for an unknown dojo, or one whose scoring
            parts do not fit alone.

        Example:
            >>> stage.sweep_windows(frozenset({"a", "b"}))
            (ValidationWindow(validated=frozenset({'a', 'b'})),)
        """
        packed: list[frozenset[str]] = []

        # Validate inputs
        unknown = sorted(dojos - set(self._dojos))
        if unknown:
            raise ValueError(f"cannot sweep dojos that were not built: {unknown}")

        # Each dojo in config order: into the first window it fits beside
        for name in (n for n in self._dojos if n in dojos):
            fitted = self._first_fit(packed, name)
            if fitted is None:
                self._require_fits(ValidationWindow(frozenset({name})), None)
                packed.append(frozenset({name}))
            else:
                packed[fitted] = packed[fitted] | {name}
        return tuple(ValidationWindow(names) for names in packed)

    def enter(self, window: StageWindow) -> None:
        """Make window resident. A dojo's TRAIN tables resident as another
        slice than window's are dropped first. When window's units fit
        beside those still resident, only the missing ones load;
        otherwise every unit outside window is benched first (across all
        dojos, freeing the device), then the missing ones load. A moved
        head's optimizer state follows it.

        Inputs: window.
        Output: none.
        Side effects: moves dojos' parts (ResidentDojo.move_to) and deck
            tables (DeckTable.move_to) on the current stream; updates the
            resident set.
        Exceptions: ValueError if window names an unknown dojo;
            torch.OutOfMemoryError from a move.

        Example:
            >>> stage.enter(ValidationWindow(frozenset({"decks.mtg"})))

        The resident set follows each dojo's and table's move as it
        completes, so after a raise it still says where every unit is;
        since move_to is idempotent, entering any window again redoes only
        what is left. A raise inside open_phase, record_step or
        set_candidates leaves the phase's policy ahead of its window: the
        trainer lets it end the run.
        """
        needed = self._units.units_of(window)

        # A resident unit the window replaces (another slice) goes before any load
        staying = _not_replaced(self._resident, needed)
        self._move(self._resident - staying, StageTier.PINNED)

        # Keep what fits beside the window; else bench everything outside it
        if self._fixed + self._units.bytes_of(staying | needed) > self._budget:
            self._move(staying - needed, StageTier.PINNED)
        self._move(needed - self._resident, StageTier.DEVICE)

    def planned_bytes(self, window: StageWindow) -> int:
        """The device bytes window plans for: the fixed part plus every
        unit it makes resident (from shapes; what the budget is checked
        against).

        Inputs: window (of built dojos).
        Output: int bytes.
        Side effects: none.
        Exceptions: ValueError if window names a dojo that is not built.

        Example:
            >>> stage.planned_bytes(window) <= stage.budget_bytes
            True
        """
        return self._fixed + self._units.bytes_of(self._units.units_of(window))

    def resident_bytes(self) -> int:
        """The fixed part plus every unit now on the device (at least the
        current window's planned bytes: units outside it may stay).

        Inputs: none. Output: int bytes. Side effects: none.
        Exceptions: none.

        Example:
            >>> stage.resident_bytes() >= stage.planned_bytes(window)
            True
        """
        return self._fixed + self._units.bytes_of(self._resident)

    def tiers(self) -> Mapping[StageUnit, StageTier]:
        """Where every place is now (for the round record), keyed by the
        whole unit: a TRAIN unit resident as a slice is DEVICE (the round
        record's windows name the slice).

        Inputs: none. Output: Mapping (a copy). Side effects: none.
        Exceptions: none.

        Example:
            >>> stage.tiers()[DojoUnit("decks.mtg", DojoPart.TRAIN_TABLES)]
            <StageTier.DEVICE: 'device'>
        """
        resident = {unit.place() for unit in self._resident}
        return {
            unit: StageTier.DEVICE if unit in resident else StageTier.PINNED
            for unit in self._units.units()
        }

    @property
    def budget_bytes(self) -> int:
        """The VRAM budget. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return self._budget

    @property
    def training_window(self) -> TrainingWindow:
        """The open phase's training window in force (the one place it is
        kept: callers read it here rather than keeping a copy).

        Inputs: none. Output: TrainingWindow. Side effects: none.
        Exceptions: RuntimeError before open_phase.

        Example:
            >>> stage.enter(stage.training_window)   # back from a sweep
        """
        return self._open().current

    def _open(self) -> _OpenPhase:
        """The open phase. Private helper - consumers are record_step,
        set_candidates and training_window. Inputs: none. Output: _OpenPhase.
        Side effects: none. Exceptions: RuntimeError before open_phase."""
        if self._phase is None:
            raise RuntimeError("no phase is open: call open_phase first")
        return self._phase

    def _consulted(self, state: _OpenPhase) -> TrainingWindow | None:
        """Ask state's policy for the next window; enter a new one.

        Private helper - consumers are record_step and set_candidates.
        Inputs: state. Output: the new window (entered) or None.
        Side effects: may move units; state.current.
        Exceptions: torch.OutOfMemoryError from a move.
        """
        result = state.policy.next_window(self._view_of(state))
        if result is None or result == state.current:
            return None
        self.enter(result)
        state.current = result
        return result

    def _first_view(self, phase: Phase, held_out: frozenset[str]) -> StagingView:
        """The view of a phase's first consultation: no current window,
        every diet dojo a candidate, nothing drawn.

        Private helper - consumers are check_phase and open_phase.
        Inputs: phase, held_out. Output: StagingView.
        Side effects: none. Exceptions: none.
        """
        return StagingView(
            budget_bytes=self._budget,
            current=None,
            diet=phase.dojo_names,
            candidates=phase.dojo_names,
            held_out=held_out,
            drawn=MappingProxyType({name: 0 for name in phase.dojo_names}),
            train_examples=MappingProxyType(self._units.train_examples()),
            planned_bytes=self.planned_bytes,
        )

    def _view_of(self, state: _OpenPhase) -> StagingView:
        """The view of a consultation within state's phase.

        Private helper - single caller is _consulted.
        Inputs: state. Output: StagingView (drawn a read-only proxy of the
            live counts: a policy cannot write them).
        Side effects: none. Exceptions: none.
        """
        return StagingView(
            budget_bytes=self._budget,
            current=state.current,
            diet=state.diet,
            candidates=state.candidates,
            held_out=state.held_out,
            drawn=MappingProxyType(state.drawn),
            train_examples=MappingProxyType(self._units.train_examples()),
            planned_bytes=self.planned_bytes,
        )

    def _first_fit(self, packed: list[frozenset[str]], name: str) -> int | None:
        """The index of the first window in packed that name's scoring
        parts fit beside, or None.

        Private helper - single caller is sweep_windows.
        Inputs: packed (validation windows' dojos so far), name.
        Output: int index or None. Side effects: none. Exceptions: none.
        """
        for index, names in enumerate(packed):
            grown = ValidationWindow(names | {name})
            if self.planned_bytes(grown) <= self._budget:
                return index
        return None

    def _require_fits(self, window: StageWindow, phase: Phase | None) -> None:
        """Raise unless window's planned bytes are within the budget.

        Private helper - consumers are check_phase and sweep_windows.
        Inputs: window, phase (named in the message; None outside one).
        Output: none. Side effects: none.
        Exceptions: ValueError naming the phase, the window's dojos, its
            unit bytes, the fixed bytes and the budget; ValueError for an
            unknown dojo.
        """
        planned = self.planned_bytes(window)
        if planned <= self._budget:
            return
        match window:
            case TrainingWindow(trained, scored):
                what = f"training {sorted(trained)} beside held-out {sorted(scored)}"
            case ValidationWindow(validated):
                what = f"validating {sorted(validated)}"
        where = "" if phase is None else f"phase {phase.name!r}: "
        raise ValueError(
            f"{where}{what} alone needs {planned - self._fixed} bytes of units "
            f"(dojo parts and deck tables) beside {self._fixed} fixed, over the "
            f"{self._budget} byte budget"
        )

    def _move(self, units: frozenset[StageUnit], tier: StageTier) -> None:
        """Move units to tier: each dojo's parts in one move_to (its TRAIN
        slice passed when moving to DEVICE; its head's optimizer state
        following), each deck table on its own.

        Private helper - single caller is enter (three times).
        Inputs: units, tier. Output: none.
        Side effects: moves; head optimizer state; the resident set, after
            each completed move.
        Exceptions: torch.OutOfMemoryError from a move.
        """
        # Each dojo's moving parts in one call; a moved head takes its state along
        for name, dojo in self._dojos.items():
            moving = frozenset(
                unit
                for unit in units
                if isinstance(unit, (DojoUnit, SlicedTrainUnit)) and unit.dojo == name
            )
            if not moving:
                continue
            parts = frozenset(unit.place().part for unit in moving)
            dojo.move_to(tier, parts, _train_slice_of(moving, tier))
            if DojoPart.HEAD in parts:
                self._heads.move_state_with_head(name)
            self._record_moved(moving, tier)

        # Each deck table on its own
        for unit in units:
            if isinstance(unit, DeckTableUnit):
                self._deck_tables[unit.source].move_to(tier)
                self._record_moved(frozenset({unit}), tier)

    def _record_moved(self, units: frozenset[StageUnit], tier: StageTier) -> None:
        """Count units as on tier in the resident set (enter dropped any
        other slice of their places before loading them).

        Private helper - single caller is _move.
        Inputs: units (just moved), tier. Output: none.
        Side effects: the resident set. Exceptions: none.
        """
        if tier is StageTier.DEVICE:
            self._resident = self._resident | units
        else:
            self._resident = self._resident - units


def _require_fixed_fits(budget_bytes: int, fixed_bytes: int) -> None:
    """Raise unless budget_bytes > 0 and 0 <= fixed_bytes <= budget_bytes.

    Private helper - single caller is StageManager.__init__.
    Inputs: budget_bytes, fixed_bytes. Output: none. Side effects: none.
    Exceptions: ValueError naming both sizes.
    """
    if budget_bytes <= 0 or fixed_bytes < 0:
        raise ValueError(
            f"the budget must be > 0 and the fixed part >= 0 bytes, got "
            f"{budget_bytes} and {fixed_bytes}"
        )
    if fixed_bytes > budget_bytes:
        raise ValueError(
            f"the always-resident part ({fixed_bytes} bytes: X, the model, its "
            f"optimizer, the activation reserve) exceeds the {budget_bytes} byte "
            "VRAM budget"
        )


def _not_replaced(
    resident: frozenset[StageUnit], incoming: frozenset[StageUnit]
) -> frozenset[StageUnit]:
    """resident less the units incoming replaces: those whose place
    incoming holds another unit of (another slice).

    Private helper - single caller is StageManager.enter.
    Inputs: resident, incoming. Output: frozenset. Side effects: none.
    Exceptions: none.
    """
    places = {unit.place(): unit for unit in incoming}
    return frozenset(
        unit for unit in resident if places.get(unit.place(), unit) == unit
    )


def _train_slice_of(
    units: frozenset[DojoUnit | SlicedTrainUnit], tier: StageTier
) -> ExampleSlice | None:
    """The TRAIN slice units carry when moving to DEVICE; None otherwise.

    Private helper - single caller is StageManager._move.
    Inputs: units (one dojo's moving units), tier. Output: ExampleSlice
        or None. Side effects: none. Exceptions: none.
    """
    if tier is not StageTier.DEVICE:
        return None
    for unit in units:
        if isinstance(unit, SlicedTrainUnit):
            return unit.train_slice
    return None
