"""StageManager: keeps the device within a VRAM budget and decides what
is resident.

Always resident, never units: X, the model, the encoder optimizer and an
activation reserve (the run's fixed bytes). Everything else is a unit
(stage_units.py) moved between StageTier.DEVICE and StageTier.PINNED.

A window (stage_windows.py) is a span of steps in which no unit moves.
A phase's training windows come from its staging policy
(staging_policies.py; Strategy, built fresh per phase), consulted at
phase start, after every step and when the candidates change. Beside
training, each dojo's VALIDATION tables are its fixed scoring subset
(validation_subset_of). Sweeps cover ranges of each dojo's VALIDATION
order: each range cut into the longest slices that fit alone, the cuts
packed first-fit (greedy), in config order, into validation windows
that fit (mechanism, not policy). TEST tables never leave PINNED.

At a boundary the window's units must be resident. A unit outside the
window stays where it is unless the window does not fit beside the units
already resident; then every unit outside the window is benched before
any of the window's load. A dojo's table part resident as another slice
than the window's is dropped before anything loads (a cheap drop: the
pinned copy stays; the dojo's other parts stay too), so the device never
holds two slices of one part.

Copies run on the run's TransferStream (transfer_stream.py): on a GPU a
side stream the compute stream waits for at every boundary (enter is a
BOUNDARY batch, joined even when nothing loads, which also covers every
copy staged ahead before it). With stage_ahead, the window expected next
(the policy's upcoming window, after each window change; a sweep's next
validation window, from RoundValidation) is staged into the budget's
spare bytes while the current one runs: those of its units whose places
are not resident and that fit beside everything resident, so entering
it later finds them there. Staging ahead only loads (an AHEAD batch
never benches), so a place resident as another slice (a dojo's next
TRAIN slice, a sweep cut beside the VALIDATION subset) waits for its
boundary: most of the gain is whole dojos and deck tables. A wrong guess
costs only the copy; the units are resident like any other and benched
when room is needed. Each batch of copies is timed (transfers()).
"""

import copy
import logging
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from src.dojos.resident.resident_dojo import ResidentDojo
from src.dojos.resident.stage_tier import (
    NO_SLICES,
    DojoPart,
    ExampleSlice,
    PartSlices,
    StageTier,
)
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable
from src.training.plan import Phase
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.slice_lengths import longest_fitting_length
from src.training.resident.stage_units import (
    DeckTableUnit,
    DojoUnit,
    SlicedUnit,
    StageUnit,
    UnitCatalog,
)
from src.training.resident.stage_windows import (
    DojoSlice,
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
from src.training.resident.transfer_stream import (
    InlineStream,
    TransferKind,
    TransferStream,
    TransferTiming,
)

logger = logging.getLogger(__name__)


@dataclass
class _OpenPhase:
    """The phase in progress (mutable: the manager's own bookkeeping).

    policy: the phase's fresh staging policy. current: the training
    window in force. diet: the phase's dojos, phase order (its
    dojo_names). candidates: the diet dojos neither SATURATED nor
    quarantined, phase order.
    held_out: the plan's. drawn: per diet dojo, TRAIN examples drawn this
    phase. pending: a window the policy decided that is not entered yet
    (the policy's bookkeeping already counts it as entered), or None.
    """

    policy: StagingPolicy
    current: TrainingWindow
    diet: tuple[str, ...]
    candidates: tuple[str, ...]
    held_out: frozenset[str]
    drawn: dict[str, int]
    pending: TrainingWindow | None = None


@dataclass(frozen=True)
class StagedPhase:
    """An open phase as saved at a round's end (for a resume): its staging
    policy (a copy, with the policy's own bookkeeping), the training
    window in force, the candidates and the TRAIN examples drawn per diet
    dojo. Saved only with no decision waiting."""

    policy: StagingPolicy
    current: TrainingWindow
    candidates: tuple[str, ...]
    drawn: Mapping[str, int]


class StageManager:
    """Chooses each phase's windows through its staging policy and moves
    units between tiers."""

    def __init__(
        self,
        budget_bytes: int,
        fixed_bytes: int,
        dojos: Mapping[str, ResidentDojo[Any, Any]],
        heads: HeadOptimizers,
        deck_tables: Mapping[DeckSourceId, DeckTable],
        staging: StagingPolicySpec,
        validation_subset: int,
        *,
        stream: TransferStream | None = None,
        stage_ahead: bool = False,
    ) -> None:
        """Inputs: budget_bytes (> 0, the VRAM budget), fixed_bytes (>= 0,
            the always-resident part), dojos (every built dojo, by name, in
            config order, all in PINNED, registered with heads), heads
            (their optimizers: the state multiplier, and the state that
            follows a moved head), deck_tables (every table the dojos
            read, DeckTables.built(), all PINNED), staging (the policy
            each phase gets a fresh instance of), validation_subset (>= 1,
            the plan's eval_examples_per_dojo: the VALIDATION examples per
            dojo kept beside training), stream (where copies run; None:
            InlineStream, for a CPU run), stage_ahead
            (StagingSpec.stage_ahead: stage the policy's upcoming window
            after each window change, and stage_ahead calls copy; with
            an InlineStream it only moves copies earlier; off by default
            here so a manager built outside a run config never copies
            ahead, while the config's default, which assembly passes, is
            on).
        Output: none (constructor). Side effects: reads each dojo's
            footprint, deck sources and TRAIN and VALIDATION counts.
        Exceptions: ValueError if budget_bytes <= 0, fixed_bytes < 0,
            fixed_bytes exceeds budget_bytes, or UnitCatalog refuses the
            dojos, tables or subset.

        Example:
            >>> stage = StageManager(14 * 2**30, fixed, dojos, heads,
            ...                      deck_tables.built(), FixedWindowSpec(), 2000)
        """
        # Validate inputs: the fixed part alone must fit
        _require_fixed_fits(budget_bytes, fixed_bytes)
        self._budget = budget_bytes
        self._fixed = fixed_bytes
        self._dojos = dojos
        self._heads = heads
        self._deck_tables = deck_tables
        self._staging = staging
        self._units = UnitCatalog(dojos, heads, deck_tables, validation_subset)
        self._stream: TransferStream = InlineStream() if stream is None else stream
        self._stages_ahead = stage_ahead
        self._resident: frozenset[StageUnit] = frozenset()
        self._phase: _OpenPhase | None = None

    def check_phase(self, phase: Phase, held_out: frozenset[str]) -> None:
        """Assembly's refusals for one phase: each diet dojo's lone window
        (StagingPolicy.lone_window: alone beside the held-out dojos, as
        the policy's shortest slice) must fit (so every dojo's scoring
        subset fits alone in a validation window too), and the policy's
        first window must fit (FixedWindow: the whole phase).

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
        Side effects: moves units (enter, then staging the policy's
            upcoming window ahead); replaces the open phase.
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
        self._stage_upcoming(self._phase)
        return result

    def phase_state(self) -> StagedPhase:
        """The open phase, copied (its policy deep-copied) for a resume.

        Inputs: none. Output: StagedPhase.
        Side effects: none. Exceptions: RuntimeError if no phase is open
            or a decided window is not entered yet.

        Example:
            >>> saved = stage.phase_state()
        """
        state = self._undecided()
        return StagedPhase(
            policy=copy.deepcopy(state.policy),
            current=state.current,
            candidates=state.candidates,
            drawn=dict(state.drawn),
        )

    def reopen_phase(
        self, phase: Phase, held_out: frozenset[str], state: StagedPhase
    ) -> TrainingWindow:
        """Resume phase where state left it: state's policy, candidates and
        drawn counts; enter state's window (in place of the policy's
        first) and stage the policy's upcoming one ahead.

        Inputs: phase (the one state was saved in), held_out (the plan's),
            state.
        Output: the window in force, entered.
        Side effects: moves units; replaces the open phase.
        Exceptions: ValueError when state's drawn dojos are not phase's
            diet, its window names an unknown dojo or its policy is not
            the config's kind (the saved copy's own settings are used: a
            resume runs the run's own config); torch.OutOfMemoryError from
            a move.

        Example:
            >>> window = stage.reopen_phase(phase, plan.held_out_dojos, saved.stage)
        """
        # Validate inputs: the saved phase must be this one
        if set(state.drawn) != set(phase.dojo_names):
            raise ValueError(
                f"the saved phase drew {sorted(state.drawn)}, not the diet of "
                f"{phase.name!r} {list(phase.dojo_names)}"
            )
        unknown = sorted(
            (state.current.trained | state.current.scored) - set(self._dojos)
        )
        if unknown:
            raise ValueError(f"the saved window names unknown dojos {unknown}")
        configured = type(staging_policy_of(self._staging))
        if type(state.policy) is not configured:
            raise ValueError(
                f"the saved staging policy is a {type(state.policy).__name__}, "
                f"the config's a {configured.__name__}"
            )

        # Enter the saved window, then the phase as it was
        result = state.current
        self.enter(result)
        self._phase = _OpenPhase(
            policy=copy.deepcopy(state.policy),
            current=result,
            diet=phase.dojo_names,
            candidates=state.candidates,
            held_out=held_out,
            drawn=dict(state.drawn),
        )
        self._stage_upcoming(self._phase)
        return result

    def record_step(self, dojo: str, examples: int) -> TrainingWindow | None:
        """Count a step's TRAIN examples and consult the policy.

        Inputs: dojo (a trained dojo of the current window), examples
            (>= 0, the step's kept examples).
        Output: the new TrainingWindow the policy decided, not yet
            entered (the caller passes it to enter_training), or None when
            the window stays.
        Side effects: the drawn count; the decision waiting. No unit moves.
        Exceptions: RuntimeError if no phase is open or a decided window
            is not entered yet; ValueError if dojo is not in the phase's
            diet or examples < 0.

        Example:
            >>> window = stage.record_step("decks.mtg", 1024)
            >>> if window is not None:
            ...     stage.enter_training(window)
        """
        return self.record_steps({dojo: examples})

    def record_steps(self, examples: Mapping[str, int]) -> TrainingWindow | None:
        """record_step for a mixed step: every dojo's kept examples
        counted, then the policy consulted once.

        Inputs: examples (dojo -> its kept examples; each a trained dojo
            of the current window, >= 0; may be empty).
        Output: as record_step.
        Side effects: as record_step; nothing counted when any is refused.
        Exceptions: as record_step.

        Example:
            >>> window = stage.record_steps({"decks.mtg": 12, "rarity.mtg": 200})
        """
        state = self._undecided()
        for dojo, count in examples.items():
            if dojo not in state.drawn:
                raise ValueError(
                    f"{dojo!r} is not in the phase's diet {list(state.diet)}"
                )
            if count < 0:
                raise ValueError(f"a step draws >= 0 examples, got {count}")
        for dojo, count in examples.items():
            state.drawn[dojo] += count
        return self._consulted(state)

    def set_candidates(self, candidates: frozenset[str]) -> TrainingWindow | None:
        """Round end: the diet dojos neither SATURATED nor quarantined;
        consult the policy.

        Inputs: candidates (a subset of the phase's diet).
        Output: as record_step (decided, not entered).
        Side effects: the candidates; the decision waiting. No unit moves.
        Exceptions: RuntimeError if no phase is open or a decided window
            is not entered yet; ValueError for a candidate outside the
            diet.

        Example:
            >>> window = stage.set_candidates(frozenset({"decks.mtg"}))
            >>> if window is not None:
            ...     stage.enter_training(window)
        """
        state = self._undecided()
        outside = sorted(candidates - set(state.diet))
        if outside:
            raise ValueError(f"candidates {outside} are not in the phase's diet")
        state.candidates = tuple(name for name in state.diet if name in candidates)
        return self._consulted(state)

    def enter_training(self, window: TrainingWindow) -> None:
        """Enter a training window record_step or set_candidates decided:
        move its units, make it the training window in force, and stage
        the policy's upcoming window ahead.

        Deciding and entering are apart so a caller can quiesce whatever
        reads the resident ids (the step planner's runway) in between.

        Inputs: window (the decision waiting to be entered).
        Output: none.
        Side effects: moves units; once the move succeeded, the training
            window in force and no decision waiting; stages ahead.
        Exceptions: RuntimeError if no phase is open or window is not the
            decision waiting; as enter (ValueError, torch.OutOfMemoryError):
            the window in force and the waiting decision are then
            unchanged, so entering it again is legal.

        Example:
            >>> stage.enter_training(window)
        """
        state = self._open()
        if window != state.pending:
            raise RuntimeError(
                "enter_training takes the window record_step or set_candidates "
                f"decided ({state.pending}), got {window}"
            )
        self.enter(window)
        state.current, state.pending = window, None
        self._stage_upcoming(state)

    def validation_subset_of(self, dojo: str) -> ExampleSlice | None:
        """dojo's fixed scoring subset, resident beside training: the first
        validation_subset examples of its VALIDATION order, or None when
        that is every example (whole).

        Inputs: dojo (built). Output: ExampleSlice or None.
        Side effects: none. Exceptions: KeyError for an unknown dojo.

        Example:
            >>> stage.validation_subset_of("decks.mtg")
            ExampleSlice(start=0, stop=2000)
        """
        return self._units.validation_subset_of(dojo)

    def sweep_windows(
        self, ranges: Mapping[str, Sequence[ExampleSlice]]
    ) -> tuple[ValidationWindow, ...]:
        """Validation windows covering each dojo's ranges of its
        VALIDATION order: each range cut, in order, into the longest
        slices that fit alone (one cut when the range fits); the cuts
        packed first-fit (greedy), dojos in config order, into windows
        that fit, each holding at most one cut per dojo. A cut of every
        example is whole in its window (slice_of None), as policies'
        windows name no such slice. Not entered.

        Inputs: ranges (per built dojo, ranges within its VALIDATION
            examples; that they are disjoint is the caller's guarantee:
            overlaps are scored twice; a dojo absent or with none is not
            swept).
        Output: tuple of ValidationWindows; each cut within one range.
        Side effects: none.
        Exceptions: ValueError for an unknown dojo, a range outside its
            examples, or one example (with the head) that does not fit
            alone.

        Example:
            >>> stage.sweep_windows({"a": (ExampleSlice(0, 2000), ExampleSlice(2000, 9000))})
        """
        packed: list[dict[str, ExampleSlice]] = []

        # Validate inputs
        unknown = sorted(set(ranges) - set(self._dojos))
        if unknown:
            raise ValueError(f"cannot sweep dojos that were not built: {unknown}")

        # Each dojo's cuts in config order: into the first window they fit beside
        for name in (n for n in self._dojos if n in ranges):
            for whole_range in ranges[name]:
                for cut in self._fitting_cuts(name, whole_range):
                    fitted = self._first_fit(packed, name, cut)
                    if fitted is None:
                        packed.append({name: cut})
                    else:
                        packed[fitted][name] = cut
        return tuple(self._validation_window(cuts) for cuts in packed)

    def enter(self, window: StageWindow) -> None:
        """Make window resident. A dojo's table part resident as another
        slice than window's (a TRAIN slice, the VALIDATION subset or a
        sweep's cut) is dropped first. When window's units fit
        beside those still resident, only the missing ones load;
        otherwise every unit outside window is benched first (across all
        dojos, freeing the device), then the missing ones load. A moved
        head's optimizer state follows it.

        Inputs: window.
        Output: none.
        Side effects: moves dojos' parts (ResidentDojo.move_to) and deck
            tables (DeckTable.move_to) as one BOUNDARY batch on the
            transfer stream (timed; the compute stream waits for it, even
            when nothing loads or a move raises); updates the resident
            set.
        Exceptions: ValueError if window names an unknown dojo;
            torch.OutOfMemoryError from a move.

        Example:
            >>> stage.enter(ValidationWindow(frozenset({"decks.mtg"})))

        The resident set follows each dojo's and table's move as it
        completes, so after a raise it still says where every unit is;
        since move_to is idempotent, entering any window again redoes only
        what is left. A raise inside open_phase or enter_training leaves
        the phase's policy ahead of its window: the trainer lets it end
        the run.
        """
        needed = self._units.units_of(window)
        loading = needed - self._resident

        # On the transfer stream as one boundary, the compute stream waiting on it
        with self._stream.copying(TransferKind.BOUNDARY, self._units.bytes_of(loading)):
            # A resident unit the window replaces (another slice) goes before any load
            staying = _not_replaced(self._resident, needed)
            self._move(self._resident - staying, StageTier.PINNED)

            # Keep what fits beside the window; else bench everything outside it
            if self._fixed + self._units.bytes_of(staying | needed) > self._budget:
                self._move(staying - needed, StageTier.PINNED)
            self._move(needed - self._resident, StageTier.DEVICE)

    def stage_ahead(self, window: StageWindow) -> None:
        """Copy window's missing units into the budget's spare bytes, not
        entering it: each unit whose place is not resident (another slice
        of a resident place waits for enter), in a fixed order, if it fits
        beside everything resident. Loads only (never benches, so it never
        reads device memory); the compute stream does not wait for it
        until the next enter, so nothing may touch a staged unit on the
        compute stream before then (round end's transfers() drain, which
        synchronizes, comes before head resets). A no-op without
        stage_ahead.

        Inputs: window (of built dojos).
        Output: none.
        Side effects: copies on the transfer stream (an AHEAD batch, timed
            when anything is copied); the resident set.
        Exceptions: ValueError for an unknown dojo (with stage_ahead on);
            torch.OutOfMemoryError from a move.

        Example:
            >>> stage.stage_ahead(next_validation_window)
        """
        if not self._stages_ahead:
            return
        chosen = self._spare_units(window)
        if not chosen:
            return

        # The chosen units, on the transfer stream, as one batch ahead
        with self._stream.copying(TransferKind.AHEAD, self._units.bytes_of(chosen)):
            self._move(chosen, StageTier.DEVICE)

    def transfers(self) -> list[TransferTiming]:
        """The batches of copies since the last call (boundaries and
        staging ahead), oldest first; for the round's log.

        Inputs: none. Output: list of TransferTiming.
        Side effects: drains them; may synchronize the device (call where
            the trainer already reads it, such as round end).
        Exceptions: none.

        Example:
            >>> stage.transfers()[0].kind
            <TransferKind.BOUNDARY: 'boundary'>
        """
        return self._stream.timings()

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
        whole unit: a part resident as a slice is DEVICE (the round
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
    def fixed_bytes(self) -> int:
        """The always-resident part declared at construction.
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return self._fixed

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
        """The open phase. Private helper - consumers are _undecided,
        enter_training and training_window. Inputs: none. Output:
        _OpenPhase.
        Side effects: none. Exceptions: RuntimeError before open_phase."""
        if self._phase is None:
            raise RuntimeError("no phase is open: call open_phase first")
        return self._phase

    def _undecided(self) -> _OpenPhase:
        """The open phase, refused while a decision waits to be entered
        (checked before record_step or set_candidates change anything).

        Private helper - consumers are record_step and set_candidates.
        Inputs: none. Output: _OpenPhase.
        Side effects: none.
        Exceptions: RuntimeError before open_phase or while a decided
            window is not entered.
        """
        result = self._open()
        if result.pending is not None:
            raise RuntimeError(
                f"window {result.pending} was decided but not entered: "
                "call enter_training first"
            )
        return result

    def _consulted(self, state: _OpenPhase) -> TrainingWindow | None:
        """Ask state's policy for the next window: a new one (kept as
        state.pending, to be entered), or None.

        The policy updates its own bookkeeping as it decides (as if the
        window were entered), so it is never asked again while a decision
        waits.

        Private helper - consumers are record_step and set_candidates.
        Inputs: state (no decision waiting: see _undecided). Output: the
            new window (not entered) or None.
        Side effects: state.pending; the policy's own bookkeeping.
        Exceptions: none.
        """
        result = state.policy.next_window(self._view_of(state))
        if result is None or result == state.current:
            return None
        state.pending = result
        return result

    def _stage_upcoming(self, state: _OpenPhase) -> None:
        """Stage the policy's upcoming window (StagingPolicy.upcoming_window)
        when stage_ahead is on and it differs from the current one.

        A guess that raises (a ValueError from the copied policy) stages
        nothing: it is logged, never the run's end.

        Private helper - consumers are open_phase and enter_training.
        Inputs: state (its current window entered). Output: none.
        Side effects: as stage_ahead; may log. Exceptions: as stage_ahead.
        """
        if not self._stages_ahead:
            return
        try:
            upcoming = state.policy.upcoming_window(self._view_of(state))
        except ValueError:
            logger.warning("no window to stage ahead: the guess failed", exc_info=True)
            return
        if upcoming is not None and upcoming != state.current:
            self.stage_ahead(upcoming)

    def _spare_units(self, window: StageWindow) -> frozenset[StageUnit]:
        """window's units whose places are not resident and that fit, one
        by one in a fixed order (dojos in config order, then deck tables),
        beside everything resident and those chosen before them.

        Private helper - single caller is stage_ahead.
        Inputs: window. Output: frozenset (possibly empty).
        Side effects: none. Exceptions: ValueError for an unknown dojo.
        """
        result: set[StageUnit] = set()
        places = {unit.place() for unit in self._resident}
        used = self._fixed + self._units.bytes_of(self._resident)

        # Each missing unit in order, kept when it fits beside the rest
        for unit in sorted(self._units.units_of(window), key=self._unit_order):
            if unit.place() in places:
                continue
            size = self._units.bytes_of((unit,))
            if used + size <= self._budget:
                result.add(unit)
                used += size
        return frozenset(result)

    def _unit_order(self, unit: StageUnit) -> tuple[int, str]:
        """unit's place in staging order: dojos' units in config order (by
        part), then deck tables by label.

        Private helper - single caller is _spare_units.
        Inputs: unit. Output: a sort key. Side effects: none.
        Exceptions: none.
        """
        if isinstance(unit, DeckTableUnit):
            return (len(self._dojos), unit.source.label())
        return (list(self._dojos).index(unit.dojo), unit.place().part.value)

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

        Private helper - consumers are _consulted and _stage_upcoming.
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

    def _fitting_cuts(self, name: str, whole_range: ExampleSlice) -> list[ExampleSlice]:
        """whole_range cut, from its start, into the longest slices that
        fit alone in a validation window (longest_fitting_length: bytes
        grow with the length).

        Private helper - single caller is sweep_windows.
        Inputs: name (built), whole_range. Output: list of ExampleSlice,
            covering whole_range in order.
        Side effects: none.
        Exceptions: ValueError for a range outside name's examples, or
            one example that does not fit alone (_require_fits' message).
        """
        result: list[ExampleSlice] = []
        count = self._units.example_count(name, DojoPart.VALIDATION_TABLES)
        whole_range.require_within(count)

        # From the range's start, the longest cut that fits alone, until its stop
        start = whole_range.start
        while start < whole_range.stop:

            def fits(length: int) -> bool:
                """Whether name's cut of length examples from start fits alone."""
                cut = {name: ExampleSlice(start, start + length)}
                return self.planned_bytes(self._validation_window(cut)) <= self._budget

            length = longest_fitting_length(1, whole_range.stop - start, fits)
            if length is None:
                # One example does not fit alone: _require_fits raises, naming the sizes
                cut = {name: ExampleSlice(start, start + 1)}
                self._require_fits(self._validation_window(cut), None)
                raise AssertionError("unreachable: the cut did not fit")
            result.append(ExampleSlice(start, start + length))
            start += length
        return result

    def _first_fit(
        self, packed: list[dict[str, ExampleSlice]], name: str, cut: ExampleSlice
    ) -> int | None:
        """The index of the first window in packed that holds no cut of
        name and that name's cut fits beside, or None.

        Private helper - single caller is sweep_windows.
        Inputs: packed (validation windows' cuts so far), name, cut.
        Output: int index or None. Side effects: none. Exceptions: none.
        """
        for index, cuts in enumerate(packed):
            if name in cuts:
                continue
            grown = self._validation_window({**cuts, name: cut})
            if self.planned_bytes(grown) <= self._budget:
                return index
        return None

    def _validation_window(self, cuts: Mapping[str, ExampleSlice]) -> ValidationWindow:
        """The validation window of cuts: each dojo's as its slice, whole
        (unnamed) when the cut holds every example.

        Private helper - consumers are sweep_windows, _fitting_cuts and
        _first_fit.
        Inputs: cuts (non-empty, by built dojo). Output: ValidationWindow.
        Side effects: none. Exceptions: none.
        """
        part = DojoPart.VALIDATION_TABLES
        return ValidationWindow(
            frozenset(cuts),
            frozenset(
                DojoSlice(name, cut)
                for name, cut in cuts.items()
                if cut != ExampleSlice(0, self._units.example_count(name, part))
            ),
        )

    def _require_fits(self, window: StageWindow, phase: Phase | None) -> None:
        """Raise unless window's planned bytes are within the budget.

        Private helper - consumers are check_phase and _fitting_cuts.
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
        """Move units to tier: each dojo's parts in one move_to (its
        slices passed when moving to DEVICE; its head's optimizer state
        following), each deck table on its own.

        Private helper - consumers are enter (three times) and
        stage_ahead.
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
                if isinstance(unit, (DojoUnit, SlicedUnit)) and unit.dojo == name
            )
            if not moving:
                continue
            parts = frozenset(unit.place().part for unit in moving)
            dojo.move_to(tier, parts, _slices_of(moving, tier))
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


def _slices_of(units: frozenset[DojoUnit | SlicedUnit], tier: StageTier) -> PartSlices:
    """The slices units carry when moving to DEVICE, by part; none
    otherwise.

    Private helper - single caller is StageManager._move.
    Inputs: units (one dojo's moving units), tier. Output: PartSlices.
    Side effects: none. Exceptions: none.
    """
    if tier is not StageTier.DEVICE:
        return NO_SLICES
    return {
        unit.part: unit.example_slice for unit in units if isinstance(unit, SlicedUnit)
    }
