"""ResidentTrainer: phases -> rounds -> steps over resident dojos, as the
object trainer, over its TrainingPlan.

A round is a heartbeat of steps_per_round steps: its schedule is drawn
over the training window's active dojos (one DojoOrder a step), or, for
an engine that mixes, every step is one MixOrder over those dojos (the
engine's composer picks the mix; step_orders.py); each step reports its
examples per dojo to the StageManager; when that changes the window, the
rest of the round is drawn over the new one. Round end, in order: the fault
counters (a phase that gives up stops, with no sweep); the resident
validation of the window's dojos; the sweep, when due (round_validation.py);
one saturation update (losses of dojos outside the window are idle);
round scoring on a swept round (round_scoring.py); reports and
listeners; the best (judged on swept rounds only, by the parts'
CheckpointSelection; before head resets, so it holds the heads its round
scored); head resets; the new candidates to the StageManager (unless the
phase ends); latest/ with the trainer's state, last, so a resume
(trainer_state.py) starts the next round with nothing to replay. A
Python exception in a step ends that step and counts as a failure of
every dojo of its order; fault decisions are made at round end.

What a step is belongs to the run's StepEngine (step_engines.py):
RunwayEngine (today's: the runway plans each dojo step, TrainingStep
trains it over the dojo's own head; the default) or ProgramEngine (the
step program over the head banks; TrainerParts.engine). The trainer
keeps the round schedule's next engine.depth steps requested ahead of
the one it takes, never past the schedule, so nothing is queued at round
end. It numbers every training window it enters, run-wide (open_phase's
and every decided one), and gives the engine the window's dojos' views
right after entering; before entering a decided window the engine drops
the steps requested ahead (they were drawn for the old window), and the
schedule's redraw requests anew. The engine stops when the run ends.
"""

import enum
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, NamedTuple, Sequence

import torch

from src.dojos.resident.head_reset_policy import HeadResetPolicy, NeverReset
from src.dojos.resident.resident_dojo import ResidentDojo
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.diet.diet_sampler import DietSampler, diet_sampler_for
from src.training.diet.round_schedule import RoundSchedule, draw_round_schedule
from src.training.diet.saturation_tracker import SaturationTracker
from src.training.plan import Phase, TrainingPlan
from src.training.recording.reports import (
    CheckpointRecord,
    DojoStatus,
    RoundReport,
    SplitLoss,
    TrainingResult,
)
from src.training.recording.run_listener import RunListener
from src.training.resident.checkpoint_selection import (
    CheckpointSelection,
    DietLossSelection,
)
from src.training.resident._phase_faults import PhaseFaults
from src.training.resident.trainer_state import (
    LatestState,
    PhaseBest,
    RoundEnd,
    SavedPhase,
    TrainerState,
    resume_position,
)
from src.training.resident._phase_checkpoints import (
    PhaseCheckpoints,
    RoundReports,
    SavedParts,
)
from src.training.resident.dojo_planning import PlanningParts
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.runway import (
    DEFAULT_PLANNER_RUNWAY,
    RunwayFault,
    StepRequest,
)
from src.training.resident.runway_engine import RunwayEngine
from src.training.resident.step_engines import LearningRates, StepEngine
from src.training.resident.step_orders import (
    DojoOrder,
    MixOrder,
    StepOrder,
    dojos_of,
)
from src.training.resident.resident_checkpointer import ResidentCheckpointer
from src.training.resident.resident_records import (
    ResidentRoundRecord,
    ResidentRunListener,
)
from src.training.resident.round_validation import (
    RoundValidation,
    SweepLosses,
    ValidationSettings,
)
from src.training.resident.round_scoring import RoundScoring
from src.training.resident.stage_manager import StageManager
from src.training.resident.stage_windows import TrainingWindow
from src.training.resident.step_ledger import WindowFill
from src.training.resident.vram_probe import require_within_device
from src.training.resident.staging_spec import SweepSpec

logger = logging.getLogger(__name__)
_GIB = 2**30


@dataclass(frozen=True, eq=False)
class TrainerParts:
    """What run assembly builds for the trainer.

    model: the chunked model, on the device. dojos: every built dojo by
        name, registered with heads.
    stage: the StageManager (every phase's windows already checked).
    heads: the dojo heads' optimizers.
    head_resets: each dojo's policy (NeverReset for a headless dojo).
    scoring: the round scorers run on swept rounds (none by default).
    selection: how a swept round becomes a phase's best (the diet loss by
        default).
    planning: the dojos' planner parts (its chain table covers every dojo;
        its limits' B_max is the run's B; every engine's steps share
        them).
    engine: what a step is (None: a RunwayEngine over these parts, with
        settings.planner_runway; a ProgramEngine is built by run assembly
        over the same dojos).
    """

    model: ChunkedCardModel
    dojos: Mapping[str, ResidentDojo[Any, Any]]
    planning: PlanningParts
    stage: StageManager
    heads: HeadOptimizers
    head_resets: Mapping[str, HeadResetPolicy]
    scoring: RoundScoring = field(default_factory=RoundScoring)
    selection: CheckpointSelection = field(default_factory=DietLossSelection)
    engine: StepEngine | None = None


class TrainerSettings(NamedTuple):
    """log_every: steps between log lines. sweep: when sweeps run and how
    much of each dojo they score. planner_runway: steps planned ahead of
    the one training (>= 0; 0 plans each step on the training thread;
    read by the default RunwayEngine only).
    (B, cards per step, is the planner's B_max:
    TrainerParts.planning.limits.)"""

    log_every: int
    sweep: SweepSpec
    planner_runway: int = DEFAULT_PLANNER_RUNWAY


@dataclass
class _PhaseState:
    """One phase in progress (mutable: the trainer's own bookkeeping).

    round_windows: the training windows in force this round, in order
    (the current one is the StageManager's). encoder: the phase's encoder
    optimizer (None: frozen). tracker,
    sampler: the phase's diet. faults: its device counters and quarantined
    dojos (_phase_faults.py). phase_index: its place in the plan (the
    runway's step seeds). step_attempts: for
    the learning rate schedule. previous_statuses: the last round's (a
    head resets when its dojo turns SATURATED).
    """

    phase: Phase
    encoder: torch.optim.Optimizer | None
    tracker: SaturationTracker
    sampler: DietSampler
    faults: PhaseFaults
    phase_index: int
    step_attempts: int = 0
    previous_statuses: dict[str, DojoStatus] = field(default_factory=dict)
    round_windows: list[TrainingWindow] = field(default_factory=list)


@dataclass
class _StepLog:
    """The round's log windows: steps taken this round, how many of them
    the last log line counted, and when the current log window started
    (time.monotonic())."""

    started: float
    taken: int = 0
    logged: int = 0


class _PhaseEnd(enum.Enum):
    """Why a phase ends after a round (one decision per round)."""

    ROUND_CAP = "round_cap"
    SATURATED = "saturated"
    ALL_QUARANTINED = "all_quarantined"


class _ValidatedRound(NamedTuple):
    """A round's validation: the resident losses, the sweep's (None: no
    sweep this round), the tracker's statuses after the round, and why
    the phase ends after it (None: it goes on)."""

    resident: dict[str, SplitLoss]
    sweep: SweepLosses | None
    statuses: Mapping[str, DojoStatus]
    end: _PhaseEnd | None


class _PhaseStart(NamedTuple):
    """A phase opened or reopened: its state, the round it starts at (> 0:
    resumed) and its best so far (a resumed phase's saved one)."""

    state: _PhaseState
    first_round: int
    best: PhaseBest | None


class _PhaseOutcome(NamedTuple):
    """A phase's last report, its best checkpoint, and why the run stops
    (None: go on)."""

    report: RoundReport | None
    best: CheckpointRecord | None
    stopped_early_reason: str | None


class ResidentTrainer:
    """Trains the chunked model and the dojo heads over a plan."""

    def __init__(
        self,
        plan: TrainingPlan,
        parts: TrainerParts,
        settings: TrainerSettings,
        checkpointer: ResidentCheckpointer | None,
        listeners: Sequence[RunListener],
    ) -> None:
        """Inputs: plan, parts, settings, checkpointer (None: never save),
            listeners (ResidentRunListeners also get the round record).
        Output: none (constructor).
        Side effects: seeds the training generator and the schedule
            RNG from plan.seed.
        Exceptions: ValueError if head_resets does not name exactly the
            dojos, a dojo's holdout is not the plan's, a
            plan name is no dojo, a head reset policy other than
            NeverReset is set on a headless dojo, a phase freezing the
            encoder trains a headless dojo (its steps would train
            nothing), a dojo has no chain-table entries in the planning
            parts (checked here, before the first window, though the
            runway's drafters refuse it too), settings are out of
            range, or a dojo is not the engine's.

        Example:
            >>> settings = TrainerSettings(200, SweepSpec(every_rounds=5))
            >>> trainer = ResidentTrainer(plan, parts, settings, ckpt, [])
        """
        engine = parts.engine
        if engine is None:
            engine = RunwayEngine(
                parts.model,
                parts.dojos,
                parts.planning,
                parts.heads,
                plan.loss_weighting,
                plan.seed,
                settings.planner_runway,
            )
        self._engine = engine
        _require_consistent(plan, parts, settings, engine)
        self._plan = plan
        self._parts = parts
        self._settings = settings
        self._listeners = listeners
        self._checkpoints = PhaseCheckpoints(
            checkpointer,
            SavedParts(parts.model, engine.head_state),
            plan,
            parts.selection,
            listeners,
        )
        self._device = next(parts.model.parameters()).device
        self._window_number = -1
        self._validation = RoundValidation(
            parts.model,
            parts.dojos,
            parts.stage,
            engine.scorer,
            ValidationSettings(plan.seed, settings.sweep),
        )
        self._schedule_rng = random.Random(plan.seed)
        # The best of the last phase that saved one (the run's result)
        self._earlier_best: CheckpointRecord | None = None

    def run(self, resumed: LatestState | None = None) -> TrainingResult:
        """Every phase of the plan in order; or, resumed, from the round
        after the one latest/ saved (trainer_state.py: warm resume).

        Inputs: resumed (a run's latest/, from load_latest; None: start).
        Output: TrainingResult (the last round's report, the best
            checkpoint of the last phase that wrote one, and why the run
            stopped early, if it did).
        Side effects: trains the model and heads; moves units; writes
            checkpoints; notifies listeners; logs.
        Exceptions: none for step, scoring, checkpoint or listener
            failures (logged); torch.OutOfMemoryError from moving units
            (a window change, a sweep), RunwayFault (the runway itself
            failed) and KeyboardInterrupt propagate.

        Example:
            >>> result = trainer.run()
        """
        report: RoundReport | None = None
        stopped_early_reason: str | None = None
        started = time.monotonic()
        first_phase = 0
        if resumed is not None:
            first_phase = self._resumed_run(resumed)
            started -= resumed.trainer.elapsed_seconds

        # Each phase in turn (a resumed run's from its saved one); a phase
        # that saved nothing keeps the earlier best. The engine's planning
        # stops however the run ends
        try:
            for phase_index, phase in enumerate(self._plan.phases):
                if phase_index < first_phase:
                    continue
                saved = resumed if phase_index == first_phase else None
                start = self._phase_start(phase, phase_index, saved)
                outcome = self._run_phase(
                    start.state, started, start.first_round, start.best
                )
                report = outcome.report or report
                self._earlier_best = outcome.best or self._earlier_best
                if outcome.stopped_early_reason is not None:
                    stopped_early_reason = outcome.stopped_early_reason
                    break
        finally:
            self._engine.stop()
        return TrainingResult(report, self._earlier_best, stopped_early_reason)

    def _phase_start(
        self, phase: Phase, phase_index: int, saved: LatestState | None
    ) -> _PhaseStart:
        """How phase starts: opened fresh (saved None); resumed after the
        saved round when that phase goes on; or, when the saved round
        ended the phase before, opened fresh with the run's saved heads
        (the encoder optimizer is fresh each phase either way).

        Private helper - single caller is run.
        Inputs: phase, phase_index, saved (the resumed run's latest/, for
            the phase it starts in). Output: _PhaseStart.
        Side effects: as _opened_phase / _resumed_phase.
        Exceptions: as _resumed_phase; ValueError from load_head_state.
        """
        if saved is None:
            return _PhaseStart(self._opened_phase(phase, phase_index), 0, None)
        if saved.trainer.end is RoundEnd.CONTINUES:
            return self._resumed_phase(phase, phase_index, saved)
        state = self._opened_phase(phase, phase_index)
        self._engine.load_head_state(saved.head_state)
        return _PhaseStart(state, 0, None)

    def _opened_phase(self, phase: Phase, phase_index: int) -> _PhaseState:
        """Open the phase in the StageManager (its first window entered,
        numbered and sent to the engine), freeze or unfreeze the encoder,
        make the phase's encoder optimizer and open the phase in the
        engine; then the phase's tracker, sampler and faults.

        Private helper - single caller is _phase_start.
        Inputs: phase, phase_index. Output: _PhaseState.
        Side effects: moves units; the engine's cursors and phase; sets
            requires_grad; logs.
        Exceptions: none.
        """
        window = self._parts.stage.open_phase(phase, self._plan.held_out_dojos)
        return self._entered_phase(phase, phase_index, window)

    def _entered_phase(
        self, phase: Phase, phase_index: int, window: TrainingWindow
    ) -> _PhaseState:
        """The phase's window (just entered) numbered and sent to the
        engine; the encoder frozen or not, its optimizer made, the phase
        opened in the engine; then the phase's tracker, sampler and faults.

        Private helper - consumers are _opened_phase and _resumed_phase.
        Inputs: phase, phase_index, window. Output: _PhaseState.
        Side effects: the engine's cursors and phase; sets requires_grad;
            resets the VRAM peak; logs.
        Exceptions: none.
        """
        parts = self._parts
        self._number_window(window)
        # Each round's VRAM peak measures training, not what came before
        # (X's build, the previous phase)
        if self._device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self._device)

        # The encoder trains or not; its optimizer exists only when it does
        parts.model.requires_grad_(phase.encoder_trainable)
        encoder: torch.optim.Optimizer | None = None
        if phase.encoder_trainable:
            encoder = torch.optim.AdamW(
                parts.model.parameters(), lr=phase.encoder_lr, fused=True
            )
        self._engine.open_phase(phase, phase_index, encoder)
        logger.info(
            "[%s] window: training %s, scoring %s; encoder %s",
            phase.name,
            sorted(window.trained),
            sorted(window.scored),
            "trained" if phase.encoder_trainable else "frozen",
        )
        return _PhaseState(
            phase=phase,
            encoder=encoder,
            tracker=SaturationTracker(phase.saturation, phase.dojo_names),
            sampler=diet_sampler_for(phase.diet_rule),
            faults=PhaseFaults(phase, self._plan.faults, self._device),
            phase_index=phase_index,
        )

    def _resumed_phase(
        self, phase: Phase, phase_index: int, saved: LatestState
    ) -> _PhaseStart:
        """Open phase where saved left it: the StageManager reopened at the
        saved window (numbered after the saved window number: fresh TRAIN
        cursors), the encoder optimizer and the engine's head state
        loaded after the engine opens the phase, then the tracker,
        statuses, quarantines (with the ledger's counters) and step
        attempts; the phase starts after the saved round, with its best.

        Private helper - single caller is _phase_start.
        Inputs: phase (saved's), phase_index, saved (its round goes on).
        Output: _PhaseStart.
        Side effects: as _opened_phase; loads state into the optimizers and
            heads. Exceptions: ValueError when saved does not fit the run
            (as the parts' restores); torch.OutOfMemoryError from a move.
        """
        trainer = saved.trainer
        saved_phase = trainer.phase
        if saved_phase is None:
            raise ValueError(
                f"the saved round ({trainer.end.value}) has no phase to reopen"
            )
        window = self._parts.stage.reopen_phase(
            phase, self._plan.held_out_dojos, saved_phase.stage
        )
        result = self._entered_phase(phase, phase_index, window)

        # Loaded after the engine opened the phase, before its first step
        if (result.encoder is None) != (saved.encoder_optimizer is None):
            raise ValueError(
                f"phase {phase.name!r} trains the encoder "
                f"{result.encoder is not None}, the saved state "
                f"{saved.encoder_optimizer is not None}"
            )
        if result.encoder is not None and saved.encoder_optimizer is not None:
            result.encoder.load_state_dict(dict(saved.encoder_optimizer))
        self._engine.load_head_state(saved.head_state)

        # The phase's bookkeeping as it was (the last statuses: the tracker's)
        result.tracker.restore(saved_phase.tracks)
        result.faults.restore(saved_phase.faults)
        result.step_attempts = saved_phase.step_attempts
        result.previous_statuses = {
            name: track.status for name, track in saved_phase.tracks.items()
        }
        logger.info(
            "[%s] resumed after round %d (step %d) from %s",
            phase.name,
            trainer.round_index,
            saved_phase.step_attempts,
            saved.directory,
        )
        return _PhaseStart(result, trainer.round_index + 1, saved_phase.best)

    def _resumed_run(self, saved: LatestState) -> int:
        """The run-wide state of a resume: the model's weights, the window
        number, the schedule RNG and the earlier phases' best; then where
        the run starts.

        Private helper - single caller is run.
        Inputs: saved. Output: the phase index the run starts in
            (resume_position's).
        Side effects: loads the model's weights in place; the counters.
        Exceptions: ValueError for a saved phase outside the plan or
            weights that do not fit the model.
        """
        trainer = saved.trainer
        result, _ = resume_position(trainer)
        if result >= len(self._plan.phases):
            raise ValueError("the saved run had finished its last phase")
        try:
            self._parts.model.load_state_dict(dict(saved.model), strict=True)
        except RuntimeError as error:
            raise ValueError(f"the saved weights do not fit the model: {error}")
        self._window_number = trainer.window_number
        self._schedule_rng.setstate(trainer.schedule_rng)
        self._earlier_best = trainer.earlier_best
        return result

    def _trainer_state(
        self,
        state: _PhaseState,
        round_index: int,
        end: RoundEnd,
        best: PhaseBest | None,
        started: float,
    ) -> TrainerState:
        """The trainer at this round's end, for latest/.

        Private helper - single caller is _run_phase.
        Inputs: state, round_index, end, best (the phase's), started.
        Output: TrainerState. Side effects: one device read (the ledger's
            counters), when the phase goes on.
        Exceptions: RuntimeError from the StageManager when a decided
            window is not entered (never at a round's end).
        """
        phase: SavedPhase | None = None
        earlier_best = self._earlier_best
        if end is RoundEnd.CONTINUES:
            phase = SavedPhase(
                step_attempts=state.step_attempts,
                tracks=state.tracker.snapshot(),
                faults=state.faults.state(),
                stage=self._parts.stage.phase_state(),
                best=best,
            )
        elif best is not None:
            earlier_best = best.record
        return TrainerState(
            phase_index=state.phase_index,
            round_index=round_index,
            end=end,
            window_number=self._window_number,
            elapsed_seconds=time.monotonic() - started,
            schedule_rng=self._schedule_rng.getstate(),
            earlier_best=earlier_best,
            phase=phase,
        )

    def _run_phase(
        self,
        state: _PhaseState,
        started: float,
        first_round: int = 0,
        best: PhaseBest | None = None,
    ) -> _PhaseOutcome:
        """The phase's rounds from first_round: to saturation, its round
        cap, giving up, or every dojo quarantined; round end in the module
        docstring's order, latest/ last.

        Private helper - single caller is run.
        Inputs: state, started (time.monotonic() at run start, offset by a
            resumed run's elapsed time), first_round (> 0: resumed), best
            (the phase's so far: a resumed phase's saved one).
        Output: _PhaseOutcome. Side effects: as run. Exceptions: as run.
        """
        phase = state.phase
        report: RoundReport | None = None
        swept = best is not None
        for round_index in range(first_round, phase.max_rounds):
            self._train_round(state)

            # Round end: faults first (current weights may be corrupt; no sweep)
            if state.faults.judge_round():
                return _phase_outcome(
                    report, best, f"too many failures in {phase.name!r}"
                )
            validated = self._validated_round(state, round_index)
            scores = self._round_scores(validated)
            reports = self._round_reports(
                state, round_index, started, validated, scores
            )
            report = reports.resident
            swept = swept or reports.sweep is not None

            # A best before head resets (it holds the heads its round scored)
            self._notify(state, reports)
            best = self._checkpoints.best_of(
                reports, best, state.encoder, state.phase.dojo_names
            )
            self._reset_heads(state, report, round_index)

            # The phase's end, decided once in _validated_round; latest/
            # last, so a resume starts the next round with nothing to replay
            end = _round_end(validated.end)
            if end is RoundEnd.CONTINUES:
                self._send_candidates(state)
            if self._checkpoints.enabled:
                self._checkpoints.save_latest(
                    report,
                    state.encoder,
                    self._trainer_state(state, round_index, end, best, started),
                )
            if validated.end is _PhaseEnd.ALL_QUARANTINED:
                return _phase_outcome(
                    report, best, f"every dojo quarantined in {phase.name!r}"
                )
            if end is not RoundEnd.CONTINUES:
                break
        if swept and best is None and self._checkpoints.enabled:
            logger.warning(
                "phase %r saved no best: no swept round passed selection %r",
                phase.name,
                self._parts.selection.name,
            )
        return _phase_outcome(report, best, None)

    def _round_scores(self, validated: _ValidatedRound) -> dict[str, float]:
        """The round scorers' scalars on a swept round (every dojo scored at
        the same weights); empty otherwise or without scorers.

        Private helper - single caller is _run_phase.
        Inputs: validated. Output: name -> value.
        Side effects: device work; logs the scores and a failed scorer.
        Exceptions: none (RoundScoring logs a scorer's).
        """
        scoring = self._parts.scoring
        if validated.sweep is None or not scoring.enabled:
            return {}
        scores = scoring.scores(self._parts.model)
        logger.info(
            "round scores: %s",
            ", ".join(f"{k}={v:.4f}" for k, v in sorted(scores.items())),
        )
        return scores

    def _train_round(self, state: _PhaseState) -> None:
        """steps_per_round steps, drawn over the window's active dojos (the
        tracker's ACTIVE ones it trains, less the quarantined); a window
        change mid-round redraws the rest of the round over the new
        window. A log line every log_every steps and one for the round's
        last partial log window, so none spans round-end work.

        Private helper - single caller is _run_phase.
        Inputs: state. Output: none.
        Side effects: trains; may move units (StageManager.record_steps);
            advances the draws and schedule rng; logs.
        Exceptions: none for a failing step (counted in the ledger);
            torch.OutOfMemoryError from a window change's move;
            RunwayFault and KeyboardInterrupt propagate.
        """
        state.round_windows = [self._parts.stage.training_window]
        self._set_train_modes(state.phase)
        log = _StepLog(time.monotonic())
        remaining = state.phase.steps_per_round

        # Over the window's active dojos; a window change redraws the rest
        while remaining > 0:
            active = self._active_dojo_names(state)
            if not active:
                break
            if self._engine.mixes:
                taken = self._mixed_steps_until_window_change(
                    state, MixOrder(tuple(active)), remaining, log
                )
            else:
                schedule = draw_round_schedule(
                    state.sampler,
                    [self._parts.dojos[name] for name in active],
                    remaining,
                    self._schedule_rng,
                )
                taken = self._steps_until_window_change(state, schedule, log)
            remaining -= taken
        if log.taken % self._settings.log_every != 0:
            self._logged_window(state, log)

    def _active_dojo_names(self, state: _PhaseState) -> list[str]:
        """The window's active dojos: the tracker's ACTIVE ones it trains,
        less the quarantined (the tracker's order).

        Private helper - single caller is _train_round.
        Inputs: state. Output: list (empty when none is active).
        Side effects: none. Exceptions: none.
        """
        window = self._parts.stage.training_window
        return [
            name
            for name in state.tracker.active_dojo_names()
            if name in window.trained and name not in state.faults.quarantined
        ]

    def _mixed_steps_until_window_change(
        self, state: _PhaseState, order: MixOrder, steps: int, log: _StepLog
    ) -> int:
        """Take up to steps mixed steps of order, each reported to the
        StageManager, stopping after the step that changed the window
        (nothing is requested ahead: a mixing engine is inline).

        Private helper - single caller is _train_round.
        Inputs: state, order, steps (>= 1), log (advanced in place).
        Output: steps taken (>= 1).
        Side effects: as _attempted_step and _after_step.
        Exceptions: as _after_step; RunwayFault.
        """
        taken = 0
        while taken < steps:
            examples = self._attempted_step(state, order)
            taken += 1
            if self._after_step(state, examples, log):
                break
        return taken

    def _steps_until_window_change(
        self, state: _PhaseState, schedule: RoundSchedule, log: _StepLog
    ) -> int:
        """Take schedule's steps in order, each reported to the StageManager,
        stopping after the step that changed the window.

        Private helper - single caller is _train_round.
        Inputs: state, schedule, log (advanced in place).
        Output: steps taken (>= 1).
        Side effects: as _attempted_step; may change the StageManager's
            window (appended to state.round_windows); logs.
        Exceptions: torch.OutOfMemoryError from a window change's move;
            RunwayFault.
        """
        taken = requested = 0
        names = schedule.dojo_names
        for name in names:
            # This step and the next engine.depth ones are requested
            requested = self._requested_ahead(state, names, taken, requested)
            examples = self._attempted_step(state, DojoOrder(name))
            taken += 1

            # A new window ends this schedule (its requests ahead cancelled);
            # the caller draws the rest
            if self._after_step(state, examples, log):
                break
        return taken

    def _after_step(
        self, state: _PhaseState, examples: Mapping[str, int], log: _StepLog
    ) -> bool:
        """A taken step's log line when due, then its examples counted by
        the StageManager; a window it decides is entered.

        Private helper - consumers are _steps_until_window_change and
        _mixed_steps_until_window_change.
        Inputs: state, examples (per dojo that drew), log (advanced).
        Output: whether the window changed.
        Side effects: logs; may change the StageManager's window (appended
            to state.round_windows).
        Exceptions: torch.OutOfMemoryError from a window change's move.
        """
        log.taken += 1
        if log.taken % self._settings.log_every == 0:
            self._logged_window(state, log)
        window = self._parts.stage.record_steps(examples)
        if window is None:
            return False
        self._enter_training(window)
        self._record_window(state, window)
        return True

    def _requested_ahead(
        self, state: _PhaseState, names: Sequence[str], taken: int, requested: int
    ) -> int:
        """Request names' steps from requested on, through the one
        engine.depth steps after names[taken] (never past names).
        Never past the schedule, so nothing is queued at round end: the
        sweeps, scoring, candidates and unit moves there never run beside
        a plan (scoring shares the engine's planner and step slots).

        Private helper - single caller is _steps_until_window_change.
        Inputs: state (step_attempts: names[taken]'s step), names (the
            schedule's dojos), taken (the next step's index in names),
            requested (names already requested: >= taken).
        Output: names requested now (> taken).
        Side effects: the engine's queue.
        Exceptions: as StepEngine.request.
        """
        through = min(len(names), taken + self._engine.depth + 1)
        for index in range(requested, through):
            self._engine.request(
                StepRequest(
                    state.phase_index,
                    state.step_attempts + index - taken,
                    names[index],
                    self._window_number,
                )
            )
        return max(requested, through)

    def _record_window(self, state: _PhaseState, window: TrainingWindow) -> None:
        """Record a window the StageManager entered mid-round: the round's
        windows, a log line.

        Private helper - single caller is _after_step.
        Inputs: state, window. Output: none.
        Side effects: state; logs. Exceptions: none.
        """
        state.round_windows.append(window)
        self._log_window(state, window)

    def _log_window(self, state: _PhaseState, window: TrainingWindow) -> None:
        """One log line naming window's trained dojos (a sliced one with
        its slice) and scored dojos.

        Private helper - consumers are _record_window and _send_candidates.
        Inputs: state, window. Output: none. Side effects: logs.
        Exceptions: none.
        """
        trained = [_trained_label(window, name) for name in sorted(window.trained)]
        logger.info(
            "[%s] window: training %s, scoring %s",
            state.phase.name,
            trained,
            sorted(window.scored),
        )

    def _set_train_modes(self, phase: Phase) -> None:
        """Train mode only where weights train: the model when the phase
        trains the encoder (eval otherwise), the engine's heads.

        Private helper - single caller is _train_round.
        Inputs: phase. Output: none. Side effects: module modes.
        Exceptions: none.
        """
        self._parts.model.train(phase.encoder_trainable)
        self._engine.train_heads()

    def _logged_window(self, state: _PhaseState, log: _StepLog) -> None:
        """Log the ledger's window: the trainer steps since the last line
        and their seconds per step (wall clock between two synchronizing
        reads), the dojo-steps they held (a mixed step counts each dojo),
        the engine's starved takes and ready plans; per dojo its steps,
        failures and mean losses, and its slot use (the mean share of
        P_max laid out and of B_max kept, the expansions refused and
        examples topped up).

        Private helper - consumers are _train_round and _after_step.
        Inputs: state, log (its window's start and steps; advanced).
        Output: none.
        Side effects: one device read; resets the engine's counts; logs;
            log's started and logged.
        Exceptions: DeviceMemoryOverrun when the peak reserved device
            memory passes the device's (vram_probe.require_within_device).
        """
        window = state.faults.ledger.log_window()
        if self._device.type == "cuda":
            require_within_device(
                self._device, f"[{state.phase.name}] step {log.taken}"
            )
        counts = self._engine.read_counts()
        now = time.monotonic()
        steps = log.taken - log.logged
        started = log.started
        log.started, log.logged = now, log.taken
        dojo_steps = sum(window.steps.values())
        if steps == 0 or dojo_steps == 0:
            return
        logger.info(
            "[%s] %d steps (%d dojo-steps), %.3f s/step; planner starved %d of %d, "
            "%.2f plans ready",
            state.phase.name,
            steps,
            dojo_steps,
            (now - started) / steps,
            counts.starved,
            counts.taken,
            counts.mean_ready,
        )
        for name in sorted(window.steps):
            logger.info(
                "  %s: %d steps, %d failed, loss %.4g, normalized %.3f",
                name,
                window.steps[name],
                window.failed[name],
                window.mean_loss.get(name, float("nan")),
                window.mean_normalized.get(name, float("nan")),
            )
            fill = window.fills.get(name)
            if fill is not None:
                self._log_fill(fill, now - started)

    def _log_fill(self, fill: WindowFill, seconds: float) -> None:
        """Two log lines of a dojo's fill in a log window: the mean share
        of P_max laid out (real slots beside it) and of B_max kept, the
        expansions refused and examples topped up; then the examples it
        graded (kept and served) and their rate over the window's wall
        clock (each graded example is one lesson or more).

        Private helper - single caller is _logged_window.
        Inputs: fill, seconds (the window's wall clock, > 0).
        Output: none. Side effects: logs.
        Exceptions: none.
        """
        limits = self._parts.planning.limits
        if fill.steps > 0:
            logger.info(
                "    slots %.1f%% of P laid out (%.1f%% real), cards %.1f%% of B; "
                "%d expansions refused, %d examples topped up",
                100 * (1 - fill.mean_slots_left / limits.max_slots),
                100 * fill.mean_slots / limits.max_slots,
                100 * fill.mean_cards / limits.max_cards,
                fill.expansions_refused,
                fill.topped_up,
            )
        graded = fill.examples + fill.served
        logger.info(
            "    examples graded %d (%d served), %.0f/s",
            graded,
            fill.served,
            graded / max(seconds, 1e-9),
        )

    def _attempted_step(
        self, state: _PhaseState, order: StepOrder
    ) -> Mapping[str, int]:
        """The step's learning rates from the schedule, then the engine's
        take; a raising step is counted as a failure of every dojo of its
        order and its gradients and memory freed.

        Private helper - consumers are _steps_until_window_change and
        _mixed_steps_until_window_change.
        Inputs: state, order (the scheduled dojo's, or the mix's).
        Output: the step's kept examples per dojo (empty when it raised).
        Side effects: as StepEngine.take; step counters.
        Exceptions: RunwayFault (the engine, not the step, failed: no
            later step can be planned); KeyboardInterrupt propagates.
        """
        phase = state.phase
        multiplier = phase.lr_schedule.multiplier(state.step_attempts, phase.max_steps)
        rates = LearningRates(phase.encoder_lr * multiplier, phase.head_lr * multiplier)

        failure: Exception | None = None
        examples: Mapping[str, int] = {}
        try:
            # A DojoOrder's step was requested ahead; the engine takes it
            examples = self._engine.take(
                order, state.step_attempts, rates, state.faults.ledger
            )
        except RunwayFault:
            raise
        except Exception as error:
            failure = error
        # Recover outside the except block: inside it the traceback still
        # pins the failed step's tensors, so an out-of-memory would not free
        state.step_attempts += 1
        if failure is not None:
            state.faults.record_failure(
                dojos_of(order), failure, self._engine.clear_gradients
            )
        return examples

    def _validated_round(self, state: _PhaseState, round_index: int) -> _ValidatedRound:
        """Round-end validation and the tracker's one update: the resident
        validation; the sweep when due; record_round with the sweep's
        subset losses, idle for the dojos no window of the round trained
        (a waiting dojo never advances its patience; one that trained and
        left within the round is not idle, but has a loss, and so
        advances, on swept rounds only); then
        the phase's end, decided once, and, when it ends this round
        unswept, the end-of-phase sweep, which no longer updates the
        tracker (the phase is over).

        Private helper - single caller is _run_phase.
        Inputs: state, round_index. Output: _ValidatedRound.
        Side effects: device reads; may move units (sweeps); tracker
            update; logs.
        Exceptions: torch.OutOfMemoryError from a sweep's move.
        """
        validation = self._validation
        window = self._parts.stage.training_window
        resident = validation.resident_losses(state.phase.name, window)
        due = validation.sweep_due(round_index)
        sweep = self._swept(state, resident) if due else None

        # One tracker update: the resident losses and the sweep's subset
        # ones; a dojo no window of the round trained is idle
        subset = {} if sweep is None else sweep.subset
        statuses = state.tracker.record_round(
            {name: loss.normalized for name, loss in (resident | subset).items()},
            idle=frozenset(subset) - self._trained_this_round(state),
        )

        # The phase's last round is always swept
        end = self._phase_end(state, round_index)
        if sweep is None and end is not None:
            sweep = self._swept(state, resident)
        return _ValidatedRound(resident, sweep, statuses, end)

    def _swept(
        self, state: _PhaseState, resident: Mapping[str, SplitLoss]
    ) -> SweepLosses:
        """The sweep over the phase's diet and the held-out dojos, back in
        the training window after.

        Private helper - single caller is _validated_round.
        Inputs: state, resident (this round's resident losses).
        Output: SweepLosses. Side effects: as RoundValidation.swept_losses.
        Exceptions: as RoundValidation.swept_losses.
        """
        dojos = frozenset(state.phase.dojo_names) | self._plan.held_out_dojos
        return self._validation.swept_losses(state.phase.name, dojos, resident)

    def _phase_end(self, state: _PhaseState, round_index: int) -> _PhaseEnd | None:
        """Why the phase ends after round_index, first match: every dojo
        quarantined, the tracker's phase_done, its round cap; None when it
        goes on.

        Private helper - single caller is _validated_round.
        Inputs: state (the tracker already updated), round_index.
        Output: _PhaseEnd or None. Side effects: none. Exceptions: none.
        """
        if state.faults.all_quarantined():
            return _PhaseEnd.ALL_QUARANTINED
        if state.tracker.phase_done(state.faults.quarantined):
            return _PhaseEnd.SATURATED
        if round_index == state.phase.max_rounds - 1:
            return _PhaseEnd.ROUND_CAP
        return None

    def _trained_this_round(self, state: _PhaseState) -> frozenset[str]:
        """The dojos any training window of the round trained.

        Private helper - single caller is _validated_round.
        Inputs: state. Output: frozenset. Side effects: none.
        Exceptions: none.
        """
        return frozenset().union(*(window.trained for window in state.round_windows))

    def _round_reports(
        self,
        state: _PhaseState,
        round_index: int,
        started: float,
        validated: _ValidatedRound,
        scores: Mapping[str, float],
    ) -> RoundReports:
        """The round's RoundReport over the resident losses, and the sweep's
        over the swept losses (same phase, round, step, time, statuses),
        with the round scores.

        Private helper - single caller is _run_phase.
        Inputs: state, round_index, started, validated, scores.
        Output: RoundReports. Side effects: none. Exceptions: none.
        """
        elapsed = time.monotonic() - started

        def report_of(losses: Mapping[str, SplitLoss]) -> RoundReport:
            return RoundReport(
                phase=state.phase.name,
                round_index=round_index,
                step=state.step_attempts,
                elapsed_seconds=elapsed,
                per_dojo_validation_loss=losses,
                statuses=validated.statuses,
                quarantined=state.faults.quarantined,
                held_out=self._plan.held_out_dojos,
            )

        sweep = validated.sweep
        return RoundReports(
            report_of(validated.resident),
            None if sweep is None else report_of(sweep.swept),
            scores,
        )

    def _send_candidates(self, state: _PhaseState) -> None:
        """Give the StageManager the diet dojos neither SATURATED nor
        quarantined; enter and log a window it decides for them (the next round's
        _train_round records it as that round's first).

        Private helper - single caller is _run_phase.
        Inputs: state. Output: none.
        Side effects: may move units; logs.
        Exceptions: torch.OutOfMemoryError from a move.
        """
        candidates = (
            frozenset(state.tracker.active_dojo_names()) - state.faults.quarantined
        )
        window = self._parts.stage.set_candidates(candidates)
        if window is not None:
            self._enter_training(window)
            self._log_window(state, window)

    def _enter_training(self, window: TrainingWindow) -> None:
        """Drop the engine's requests (drawn for the old window), enter
        window in the StageManager, then number it for the engine.

        Private helper - consumers are _after_step and _send_candidates.
        Inputs: window (one the StageManager decided). Output: none.
        Side effects: the engine's queue and cursors; moves units; as
            _number_window.
        Exceptions: torch.OutOfMemoryError from a move (the number does
            not move).
        """
        self._engine.leave_window()
        self._parts.stage.enter_training(window)
        self._number_window(window)

    def _number_window(self, window: TrainingWindow) -> None:
        """window, just entered, gets the next run-wide number; the engine
        gets the views of the planned dojos it trains.

        Private helper - consumers are _entered_phase and _enter_training.
        Inputs: window. Output: none.
        Side effects: the window number; the engine's cursors.
        Exceptions: none.
        """
        self._window_number += 1
        views = {
            name: dojo.drafter_view()
            for name, dojo in self._parts.dojos.items()
            if name in window.trained
        }
        self._engine.enter_window(self._window_number, views)

    def _reset_heads(
        self, state: _PhaseState, report: RoundReport, round_index: int
    ) -> None:
        """Ask each phase dojo's head reset policy; reset and renew the
        heads it says to. newly_saturated: SATURATED in report, not before.

        Private helper - single caller is _run_phase.
        Inputs: state, report, round_index. Output: none.
        Side effects: resets heads and their optimizer state (the
            engine's); logs.
        Exceptions: none.
        """
        for name in state.phase.dojo_names:
            status = report.statuses.get(name)
            newly_saturated = (
                status is DojoStatus.SATURATED
                and state.previous_statuses.get(name) is not DojoStatus.SATURATED
            )
            if not self._parts.head_resets[name].resets_now(
                round_index, newly_saturated
            ):
                continue
            if not self._engine.reset_head(name):
                continue
            logger.info(
                "[%s] round %d: reset the head of %r",
                state.phase.name,
                round_index,
                name,
            )
        state.previous_statuses = dict(report.statuses)

    def _notify(self, state: _PhaseState, reports: RoundReports) -> None:
        """Every listener's on_round_end with the round's report;
        ResidentRunListeners' on_resident_round too (the round's training
        windows, the sweep report, tiers, VRAM peak, then the peak reset).
        A raising listener is logged and skipped.

        Private helper - single caller is _run_phase.
        Inputs: state, reports. Output: none.
        Side effects: listeners'; resets the device's peak memory stats.
        Exceptions: DeviceMemoryOverrun when the round's peak reserved
            device memory passed the device's (after its VRAM line is
            logged and the listeners' on_round_end; the run stops before
            the residency record).
        """
        report = reports.resident
        for listener in self._listeners:
            try:
                listener.on_round_end(report)
            except Exception:
                logger.warning("listener failed in on_round_end", exc_info=True)

        # The round's copies, the residency record, then a fresh peak
        self._log_transfers(report)
        on_cuda = self._device.type == "cuda"
        peak = torch.cuda.max_memory_allocated(self._device) if on_cuda else 0
        if on_cuda:
            self._log_vram_peak(state, report, peak)
            require_within_device(
                self._device, f"[{report.phase}] round {report.round_index}"
            )
        record = ResidentRoundRecord(
            report.phase,
            report.round_index,
            tuple(state.round_windows),
            reports.sweep,
            self._parts.stage.tiers(),
            peak,
            reports.scores,
        )
        for listener in self._listeners:
            if not isinstance(listener, ResidentRunListener):
                continue
            try:
                listener.on_resident_round(record)
            except Exception:
                logger.warning("listener failed in on_resident_round", exc_info=True)
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(self._device)

    def _log_transfers(self, report: RoundReport) -> None:
        """One log line per batch of copies the round made
        (StageManager.transfers: each boundary, each staging ahead): its
        kind, GiB, copy milliseconds and the compute stream's stall.

        Private helper - single caller is _notify.
        Inputs: report (its phase and round, for the line).
        Output: none. Side effects: drains the StageManager's timings
            (may synchronize: round end already has); logs.
        Exceptions: none.
        """
        for timing in self._parts.stage.transfers():
            logger.info(
                "[%s] round %d transfer (%s): %.3f GiB in %.1f ms, compute "
                "stalled %.1f ms",
                report.phase,
                report.round_index,
                timing.kind.value,
                timing.planned_bytes / _GIB,
                timing.seconds * 1000,
                timing.stall_seconds * 1000,
            )

    def _log_vram_peak(
        self, state: _PhaseState, report: RoundReport, peak_allocated: int
    ) -> None:
        """One log line: the round's peak allocated and reserved VRAM
        beside the StageManager's plan for the window, the bytes resident
        now (units outside the window may stay) and the budget.

        Private helper - single caller is _notify.
        Inputs: state, report, peak_allocated (bytes).
        Output: none. Side effects: logs; reads the device's peak
            reserved bytes. Exceptions: none.
        """
        stage = self._parts.stage
        peak_reserved = torch.cuda.max_memory_reserved(self._device)
        logger.info(
            "[%s] round %d VRAM: peak %.2f GiB allocated, %.2f GiB reserved; "
            "planned %.2f GiB, resident %.2f GiB of the %.2f GiB budget",
            report.phase,
            report.round_index,
            peak_allocated / _GIB,
            peak_reserved / _GIB,
            stage.planned_bytes(stage.training_window) / _GIB,
            stage.resident_bytes() / _GIB,
            stage.budget_bytes / _GIB,
        )


def _round_end(end: _PhaseEnd | None) -> RoundEnd:
    """How a round with phase end `end` ends, as latest/ records it.

    Private helper - single caller is ResidentTrainer._run_phase.
    Inputs: end (None: the phase goes on). Output: RoundEnd.
    Side effects: none. Exceptions: none.
    """
    if end is None:
        return RoundEnd.CONTINUES
    if end is _PhaseEnd.ALL_QUARANTINED:
        return RoundEnd.RUN_STOPPED
    return RoundEnd.PHASE_ENDED


def _phase_outcome(
    report: RoundReport | None,
    best: PhaseBest | None,
    stopped_early_reason: str | None,
) -> _PhaseOutcome:
    """A phase's outcome from its last report and best.

    Private helper - single caller is ResidentTrainer._run_phase.
    Inputs: report, best, stopped_early_reason. Output: _PhaseOutcome.
    Side effects: none. Exceptions: none.
    """
    return _PhaseOutcome(
        report, None if best is None else best.record, stopped_early_reason
    )


def _require_consistent(
    plan: TrainingPlan,
    parts: TrainerParts,
    settings: TrainerSettings,
    engine: StepEngine,
) -> None:
    """Raise unless plan, parts and settings fit (see ResidentTrainer's
    constructor exceptions).

    Private helper - single caller is ResidentTrainer.__init__.
    Inputs: plan, parts, settings, engine (the run's: who has a head).
    Output: none. Side effects: none.
    Exceptions: ValueError naming the first problem.
    """
    if settings.log_every < 1:
        raise ValueError(f"log_every must be >= 1, got {settings}")
    if settings.planner_runway < 0:
        raise ValueError(f"planner_runway must be >= 0, got {settings}")
    if set(parts.head_resets) != set(parts.dojos):
        raise ValueError(
            f"head_resets names {sorted(parts.head_resets)}, but the dojos are "
            f"{sorted(parts.dojos)}"
        )
    if engine.mixes and engine.depth != 0:
        raise ValueError(
            f"a mixing engine requests nothing ahead, got depth {engine.depth}"
        )
    _require_plan_dojos(plan, parts.dojos)
    _require_trainable_heads(plan, parts, engine)
    missing = sorted(set(parts.dojos) - set(parts.planning.chains))
    if missing:
        raise ValueError(f"the planner has no chain-table entries for {missing}")
    scalar = parts.selection.scalar
    if scalar is not None and scalar not in parts.scoring.scalar_names:
        raise ValueError(
            f"selection {scalar!r} is no scalar the round scorers can give (a deck "
            "AUC needs a scored game with decks; a label, that game's grouping)"
        )


def _require_plan_dojos(
    plan: TrainingPlan, dojos: Mapping[str, ResidentDojo[Any, Any]]
) -> None:
    """Raise unless every name the plan uses is a dojo and every dojo was
    built under the plan's holdout.

    Private helper - single caller is _require_consistent.
    Inputs: plan, dojos. Output: none. Side effects: none.
    Exceptions: ValueError naming the first problem.
    """

    # Every dojo the plan names, built under the plan's holdout
    for phase in plan.phases:
        unknown = sorted(set(phase.dojo_names) - set(dojos))
        if unknown:
            raise ValueError(f"phase {phase.name!r} names {unknown}, which are no dojo")
    unknown = sorted(plan.held_out_dojos - set(dojos))
    if unknown:
        raise ValueError(f"held_out_dojos names {unknown}, which are no dojo")
    for name, dojo in dojos.items():
        if dojo.holdout != plan.holdout:
            raise ValueError(
                f"dojo {name!r} was built under another holdout than the plan's"
            )


def _require_trainable_heads(
    plan: TrainingPlan, parts: TrainerParts, engine: StepEngine
) -> None:
    """Raise if a dojo is not the engine's, a head reset policy sits on a
    headless dojo (by the engine: a dojo head or a bank row), or a phase
    freezing the encoder trains a headless dojo.

    Private helper - single caller is _require_consistent.
    Inputs: plan, parts, engine. Output: none. Side effects: none.
    Exceptions: ValueError naming the dojo or phase.
    """
    headed: dict[str, bool] = {}
    for name in parts.dojos:
        try:
            headed[name] = engine.has_head(name)
        except KeyError:
            raise ValueError(f"dojo {name!r} is not the engine's") from None

    # A head reset needs a head; a frozen-encoder step needs one too
    for name, policy in parts.head_resets.items():
        if not headed[name] and not isinstance(policy, NeverReset):
            raise ValueError(
                f"dojo {name!r} has no head, so its head_reset must be never"
            )
    for phase in plan.phases:
        if phase.encoder_trainable:
            continue
        headless = sorted(name for name in phase.dojo_names if not headed[name])
        if headless:
            raise ValueError(
                f"phase {phase.name!r} freezes the encoder, so headless dojos "
                f"{headless} would train nothing"
            )


def _trained_label(window: TrainingWindow, name: str) -> str:
    """name as a log shows it: with its slice when window trains a slice.

    Private helper - single caller is ResidentTrainer._log_window.
    Inputs: window, name (a dojo window trains). Output: str, e.g.
        "decks.mtg[0:1024]". Side effects: none. Exceptions: none.
    """
    cut = window.slice_of(name)
    return name if cut is None else f"{name}[{cut.start}:{cut.stop}]"
