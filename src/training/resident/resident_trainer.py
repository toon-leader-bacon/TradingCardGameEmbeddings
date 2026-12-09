"""ResidentTrainer: phases -> rounds -> steps over resident dojos, as the
object trainer, over its TrainingPlan.

A round is a heartbeat of steps_per_round steps: its schedule is drawn
over the training window's active dojos, and each step reports its
examples to the StageManager; when that changes the window, the rest of
the round is drawn over the new one. Round end, in order: the fault
counters (a phase that gives up stops, with no sweep); the resident
validation of the window's dojos; the sweep, when due (round_validation.py);
one saturation update (losses of dojos outside the window are idle);
round scoring on a swept round (round_scoring.py); reports and
listeners; checkpoints (the best judged on swept rounds only, by the
parts' CheckpointSelection; the latest every round); head resets (after every save, so a
checkpoint holds the heads its round scored); the new candidates to the
StageManager. A Python exception in a step ends that step and counts as
one of the dojo's failures; fault decisions are made at round end.
"""

import enum
import gc
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np
import torch

from src.dojos.resident.head_reset_policy import HeadResetPolicy, NeverReset
from src.dojos.resident.orders import StepDraws
from src.dojos.resident.resident_dojo import ResidentDojo
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.diet.diet_sampler import DietSampler, diet_sampler_for
from src.training.diet.round_schedule import RoundSchedule, draw_round_schedule
from src.training.diet.saturation_tracker import SaturationTracker
from src.training.plan import Phase, TrainingPlan
from src.training.loss_weighting import baseline_floor_of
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
    SelectionEntry,
)
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.order_composition import OrderComposer, OrderRunner
from src.training.resident.resident_checkpointer import ResidentCheckpointer
from src.training.resident.resident_records import (
    ResidentRoundRecord,
    ResidentRunListener,
)
from src.training.resident.resident_step import (
    StepOptimizers,
    TrainingStep,
    clear_gradients,
)
from src.training.resident.round_validation import (
    RoundValidation,
    SweepLosses,
    ValidationSettings,
)
from src.training.resident.round_scoring import RoundScoring
from src.training.resident.scoring import SplitScorer
from src.training.resident.stage_manager import StageManager
from src.training.resident.stage_windows import TrainingWindow
from src.training.resident.staging_spec import SweepSpec
from src.training.resident.step_ledger import StepLedger, fault_verdict

logger = logging.getLogger(__name__)
_GIB = 2**30


@dataclass(frozen=True, eq=False)
class TrainerParts:
    """What run assembly builds for the trainer.

    model: the chunked model, on the device. dojos: every built dojo by
        name, registered with heads. composer: over the run's assembler.
    stage: the StageManager (every phase's windows already checked).
    heads: the dojo heads' optimizers.
    head_resets: each dojo's policy (NeverReset for a headless dojo).
    scoring: the round scorers run on swept rounds (none by default).
    selection: how a swept round becomes a phase's best (the diet loss by
        default).
    """

    model: ChunkedCardModel
    dojos: Mapping[str, ResidentDojo[Any]]
    composer: OrderComposer
    stage: StageManager
    heads: HeadOptimizers
    head_resets: Mapping[str, HeadResetPolicy]
    scoring: RoundScoring = field(default_factory=RoundScoring)
    selection: CheckpointSelection = field(default_factory=DietLossSelection)


class TrainerSettings(NamedTuple):
    """budget: B, cards per step. log_every: steps between log lines.
    sweep: when sweeps run and how much of each dojo they score."""

    budget: int
    log_every: int
    sweep: SweepSpec


@dataclass
class _PhaseState:
    """One phase in progress (mutable: the trainer's own bookkeeping).

    round_windows: the training windows in force this round, in order
    (the current one is the StageManager's). optimizers: the phase's. tracker,
    sampler: the phase's diet. ledger: its device counters. quarantined:
    dojos out of the diet for the rest of the phase. step_attempts: for
    the learning rate schedule. previous_statuses: the last round's (a
    head resets when its dojo turns SATURATED).
    """

    phase: Phase
    optimizers: StepOptimizers
    tracker: SaturationTracker
    sampler: DietSampler
    ledger: StepLedger
    quarantined: set[str]
    step_attempts: int = 0
    previous_statuses: dict[str, DojoStatus] = field(default_factory=dict)
    round_windows: list[TrainingWindow] = field(default_factory=list)


@dataclass
class _StepLog:
    """The round's log windows: steps taken this round, and when the
    current log window started (time.monotonic())."""

    started: float
    taken: int = 0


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


class _RoundReports(NamedTuple):
    """The round's report (resident losses), the sweep's (same phase,
    round and step; None: no sweep) and the round scores (empty unless
    swept with round scorers)."""

    resident: RoundReport
    sweep: RoundReport | None
    scores: Mapping[str, float]


class _PhaseBest(NamedTuple):
    """A phase's best checkpoint and the entry it was selected by.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    record: CheckpointRecord
    entry: SelectionEntry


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
        Side effects: seeds the training generators from plan.seed.
        Exceptions: ValueError if head_resets does not name exactly the
            dojos, a dojo's holdout is not the plan's, a
            plan name is no dojo, a head reset policy other than
            NeverReset is set on a headless dojo, a phase freezing the
            encoder trains a headless dojo (its steps would train
            nothing), or settings are out of range.

        Example:
            >>> settings = TrainerSettings(1024, 200, SweepSpec(every_rounds=5))
            >>> trainer = ResidentTrainer(plan, parts, settings, ckpt, [])
        """
        _require_consistent(plan, parts, settings)
        self._plan = plan
        self._parts = parts
        self._settings = settings
        self._checkpointer = checkpointer
        self._listeners = listeners
        self._device = next(parts.model.parameters()).device
        self._draws = _training_draws(plan.seed, self._device)
        runner = OrderRunner(parts.model, parts.composer, settings.budget)
        self._step = TrainingStep(runner, plan.loss_weighting, self._draws)
        scorer = SplitScorer(runner, baseline_floor_of(plan.loss_weighting))
        self._validation = RoundValidation(
            parts.model,
            parts.dojos,
            parts.stage,
            scorer,
            ValidationSettings(plan.seed, settings.sweep),
        )
        self._schedule_rng = random.Random(plan.seed)

    def run(self) -> TrainingResult:
        """Every phase of the plan in order.

        Inputs: none. Output: TrainingResult (the last round's report, the
            best checkpoint of the last phase that wrote one, and why the
            run stopped early, if it did).
        Side effects: trains the model and heads; moves units; writes
            checkpoints; notifies listeners; logs.
        Exceptions: none for step, scoring, checkpoint or listener
            failures (logged); torch.OutOfMemoryError from moving units
            (a window change, a sweep) and KeyboardInterrupt propagate.

        Example:
            >>> result = trainer.run()
        """
        report: RoundReport | None = None
        best: CheckpointRecord | None = None
        stopped_early_reason: str | None = None
        started = time.monotonic()

        # Each phase in turn; a phase that saved nothing keeps the earlier best
        for phase in self._plan.phases:
            outcome = self._run_phase(self._opened_phase(phase), started)
            report = outcome.report or report
            best = outcome.best or best
            if outcome.stopped_early_reason is not None:
                stopped_early_reason = outcome.stopped_early_reason
                break
        return TrainingResult(report, best, stopped_early_reason)

    def _opened_phase(self, phase: Phase) -> _PhaseState:
        """Open the phase in the StageManager (its first window entered),
        freeze or unfreeze the encoder, and make the phase's optimizers,
        tracker, sampler and ledger.

        Private helper - single caller is run.
        Inputs: phase. Output: _PhaseState.
        Side effects: moves units; sets requires_grad; logs.
        Exceptions: none.
        """
        parts = self._parts
        window = parts.stage.open_phase(phase, self._plan.held_out_dojos)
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
        logger.info(
            "[%s] window: training %s, scoring %s; encoder %s",
            phase.name,
            sorted(window.trained),
            sorted(window.scored),
            "trained" if phase.encoder_trainable else "frozen",
        )
        return _PhaseState(
            phase=phase,
            optimizers=StepOptimizers(encoder, parts.heads),
            tracker=SaturationTracker(phase.saturation, phase.dojo_names),
            sampler=diet_sampler_for(phase.diet_rule),
            ledger=StepLedger(phase.dojo_names, self._plan.faults, self._device),
            quarantined=set(),
        )

    def _run_phase(self, state: _PhaseState, started: float) -> _PhaseOutcome:
        """The phase's rounds: to saturation, its round cap, giving up, or
        every dojo quarantined; round end in the module docstring's order.

        Private helper - single caller is run.
        Inputs: state, started (time.monotonic() at run start).
        Output: _PhaseOutcome. Side effects: as run. Exceptions: as run.
        """
        phase = state.phase
        report: RoundReport | None = None
        best: _PhaseBest | None = None
        swept = False
        for round_index in range(phase.max_rounds):
            self._train_round(state)

            # Round end: faults first (current weights may be corrupt; no sweep)
            if self._quarantine_or_give_up(state):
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

            # Saved before head resets: a checkpoint holds the heads its round scored
            self._notify(state, reports)
            best = self._checkpointed(state, reports, best)
            self._reset_heads(state, report, round_index)

            # The phase's end, decided once in _validated_round
            if validated.end is _PhaseEnd.ALL_QUARANTINED:
                return _phase_outcome(
                    report, best, f"every dojo quarantined in {phase.name!r}"
                )
            if validated.end is not None:
                break
            self._send_candidates(state)
        if swept and best is None and self._checkpointer is not None:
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
        Side effects: trains; may move units (StageManager.record_step);
            advances the draws and schedule rng; logs.
        Exceptions: none for a failing step (counted in the ledger);
            torch.OutOfMemoryError from a window change's move;
            KeyboardInterrupt propagates.
        """
        state.round_windows = [self._parts.stage.training_window]
        self._set_train_modes(state.phase)
        log = _StepLog(time.monotonic())
        remaining = state.phase.steps_per_round

        # Draw over the window's active dojos; a window change redraws the rest
        while remaining > 0:
            schedule = self._drawn_schedule(state, remaining)
            if schedule is None:
                break
            remaining -= self._steps_until_window_change(state, schedule, log)
        if log.taken % self._settings.log_every != 0:
            self._logged_window(state, log.started)

    def _drawn_schedule(self, state: _PhaseState, steps: int) -> RoundSchedule | None:
        """steps draws over the window's active dojos, or None when none is
        active.

        Private helper - single caller is _train_round.
        Inputs: state, steps (>= 1). Output: RoundSchedule or None.
        Side effects: advances the schedule rng. Exceptions: as
            draw_round_schedule.
        """
        window = self._parts.stage.training_window
        active = [
            self._parts.dojos[name]
            for name in state.tracker.active_dojo_names()
            if name in window.trained and name not in state.quarantined
        ]
        if not active:
            return None
        return draw_round_schedule(state.sampler, active, steps, self._schedule_rng)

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
        Exceptions: torch.OutOfMemoryError from a window change's move.
        """
        taken = 0
        stage = self._parts.stage
        for name in schedule.dojo_names:
            examples = self._attempted_step(state, name)
            taken += 1
            log.taken += 1
            if log.taken % self._settings.log_every == 0:
                log.started = self._logged_window(state, log.started)

            # A new window ends this schedule; the caller draws the rest
            window = stage.record_step(name, examples)
            if window is not None:
                self._record_window(state, window)
                break
        return taken

    def _record_window(self, state: _PhaseState, window: TrainingWindow) -> None:
        """Record a window the StageManager entered mid-round: the round's
        windows, a log line.

        Private helper - single caller is _steps_until_window_change.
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
        trains the encoder (eval otherwise), every head.

        Private helper - single caller is _train_round.
        Inputs: phase. Output: none. Side effects: module modes.
        Exceptions: none.
        """
        self._parts.model.train(phase.encoder_trainable)
        for dojo in self._parts.dojos.values():
            head = dojo.head()
            if head is not None:
                head.train()

    def _logged_window(self, state: _PhaseState, window_started: float) -> float:
        """Log the ledger's window: per dojo its steps, failures and mean
        losses, and the window's seconds per step (wall clock between two
        synchronizing reads).

        Private helper - consumers are _train_round and
            _steps_until_window_change.
        Inputs: state, window_started (time.monotonic() at the window's
            start). Output: the next window's start.
        Side effects: one device read; logs. Exceptions: none.
        """
        window = state.ledger.log_window()
        now = time.monotonic()
        steps = sum(window.steps.values())
        if steps == 0:
            return now
        logger.info(
            "[%s] %d steps, %.3f s/step",
            state.phase.name,
            steps,
            (now - window_started) / steps,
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
        return now

    def _attempted_step(self, state: _PhaseState, name: str) -> int:
        """Set the step's learning rates and take it; a raising step is
        counted as the dojo's failure and its gradients and memory freed.

        Private helper - single caller is _steps_until_window_change.
        Inputs: state, name (the scheduled dojo).
        Output: the order's examples (0 when the step raised).
        Side effects: as TrainingStep.take; step counters.
        Exceptions: none (KeyboardInterrupt propagates).
        """
        phase = state.phase
        multiplier = phase.lr_schedule.multiplier(state.step_attempts, phase.max_steps)
        state.step_attempts += 1
        if state.optimizers.encoder is not None:
            for group in state.optimizers.encoder.param_groups:
                group["lr"] = phase.encoder_lr * multiplier
        state.optimizers.heads.set_learning_rate(phase.head_lr * multiplier)

        failure: Exception | None = None
        examples = 0
        try:
            examples = self._step.take(
                self._parts.dojos[name],
                state.optimizers,
                phase.max_grad_norm,
                state.ledger,
            )
        except Exception as error:
            failure = error
        # Recover outside the except block: inside it the traceback still
        # pins the failed step's tensors, so an out-of-memory would not free
        if failure is not None:
            self._recover(state, name, failure)
        return examples

    def _recover(self, state: _PhaseState, name: str, failure: Exception) -> None:
        """Count a raising step as dojo name's failure, log it, and free its
        gradients and memory.

        Private helper - single caller is _attempted_step.
        Inputs: state, name, failure. Output: none.
        Side effects: ledger; gradients cleared; gc and the device cache.
        Exceptions: none.
        """
        state.ledger.record_exception(name)
        logger.warning(
            "[%s] step on %r failed: %s",
            state.phase.name,
            name,
            failure,
            exc_info=failure,
        )
        del failure
        try:
            clear_gradients(state.optimizers, state.phase.dojo_names)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.error("cleanup after a failed step also failed", exc_info=True)

    def _quarantine_or_give_up(self, state: _PhaseState) -> bool:
        """Read the round's fault counters, quarantine dojos past the
        limits (logged), and say whether the run gives up.

        Private helper - single caller is _run_phase.
        Inputs: state. Output: bool (True: stop the run).
        Side effects: one device read; updates state.quarantined; logs.
        Exceptions: none.
        """
        verdict = fault_verdict(state.ledger.round_faults(), self._plan.faults)
        newly = verdict.quarantined - state.quarantined
        if newly:
            logger.warning(
                "[%s] quarantined for the rest of the phase: %s",
                state.phase.name,
                sorted(newly),
            )
        state.quarantined |= verdict.quarantined
        return verdict.gave_up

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
        if state.quarantined.issuperset(state.phase.dojo_names):
            return _PhaseEnd.ALL_QUARANTINED
        if state.tracker.phase_done(frozenset(state.quarantined)):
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
    ) -> _RoundReports:
        """The round's RoundReport over the resident losses, and the sweep's
        over the swept losses (same phase, round, step, time, statuses),
        with the round scores.

        Private helper - single caller is _run_phase.
        Inputs: state, round_index, started, validated, scores.
        Output: _RoundReports. Side effects: none. Exceptions: none.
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
                quarantined=frozenset(state.quarantined),
                held_out=self._plan.held_out_dojos,
            )

        sweep = validated.sweep
        return _RoundReports(
            report_of(validated.resident),
            None if sweep is None else report_of(sweep.swept),
            scores,
        )

    def _send_candidates(self, state: _PhaseState) -> None:
        """Give the StageManager the diet dojos neither SATURATED nor
        quarantined; log a window it enters for them (the next round's
        _train_round records it as that round's first).

        Private helper - single caller is _run_phase.
        Inputs: state. Output: none.
        Side effects: may move units; logs.
        Exceptions: torch.OutOfMemoryError from a move.
        """
        candidates = frozenset(state.tracker.active_dojo_names()) - state.quarantined
        window = self._parts.stage.set_candidates(candidates)
        if window is not None:
            self._log_window(state, window)

    def _reset_heads(
        self, state: _PhaseState, report: RoundReport, round_index: int
    ) -> None:
        """Ask each phase dojo's head reset policy; reset and renew the
        heads it says to. newly_saturated: SATURATED in report, not before.

        Private helper - single caller is _run_phase.
        Inputs: state, report, round_index. Output: none.
        Side effects: resets heads; replaces their optimizers; logs.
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
            dojo = self._parts.dojos[name]
            head = dojo.head()
            if head is None:
                continue
            dojo.reset_head()
            self._parts.heads.renew(name, head)
            logger.info(
                "[%s] round %d: reset the head of %r",
                state.phase.name,
                round_index,
                name,
            )
        state.previous_statuses = dict(report.statuses)

    def _notify(self, state: _PhaseState, reports: _RoundReports) -> None:
        """Every listener's on_round_end with the round's report;
        ResidentRunListeners' on_resident_round too (the round's training
        windows, the sweep report, tiers, VRAM peak, then the peak reset).
        A raising listener is logged and skipped.

        Private helper - single caller is _run_phase.
        Inputs: state, reports. Output: none.
        Side effects: listeners'; resets the device's peak memory stats.
        Exceptions: none.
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

    def _saved_best(
        self, state: _PhaseState, report: RoundReport
    ) -> CheckpointRecord | None:
        """Save report's round as its phase's best and tell the listeners.

        Private helper - single caller is _checkpointed.
        Inputs: state, report (a checkpointer exists).
        Output: the record, or None when the save failed (logged).
        Side effects: writes a checkpoint; notifies listeners.
        Exceptions: none.
        """
        assert self._checkpointer is not None
        parts = self._parts
        try:
            record = self._checkpointer.save(
                parts.model,
                parts.heads,
                parts.dojos,
                state.optimizers.encoder,
                self._plan,
                report,
            )
        except Exception:
            logger.error("checkpoint save failed", exc_info=True)
            return None
        for listener in self._listeners:
            try:
                listener.on_checkpoint(record)
            except Exception:
                logger.warning("listener failed in on_checkpoint", exc_info=True)
        return record

    def _checkpointed(
        self,
        state: _PhaseState,
        reports: _RoundReports,
        best: _PhaseBest | None,
    ) -> _PhaseBest | None:
        """On a swept round, save it as the phase best when the run's
        selection prefers it (SelectionEntry of the sweep report and the
        round scores against best's; the best is stored under the sweep
        report, so sweeps are compared with sweeps), notifying listeners;
        then save latest under the round's report. Failures are logged;
        best is returned unchanged then.

        Private helper - single caller is _run_phase.
        Inputs: state, reports, best. Output: the phase's best so far.
        Side effects: writes checkpoints; notifies listeners.
        Exceptions: none.
        """
        checkpointer = self._checkpointer
        if checkpointer is None:
            return None
        parts = self._parts
        names = state.phase.dojo_names
        saved = (parts.model, parts.heads, parts.dojos, state.optimizers.encoder)

        # A new best only on a sweep: every dojo scored at the same weights
        sweep = reports.sweep
        if sweep is not None:
            entry = SelectionEntry(sweep, reports.scores)
            incumbent = None if best is None else best.entry
            if parts.selection.is_new_best(entry, incumbent, names):
                record = self._saved_best(state, sweep)
                best = best if record is None else _PhaseBest(record, entry)
                _log_new_best(parts.selection, entry, record)

        try:
            checkpointer.save_latest(*saved, self._plan, reports.resident)
        except Exception:
            logger.error("latest checkpoint save failed", exc_info=True)
        return best


def _log_new_best(
    selection: CheckpointSelection,
    entry: SelectionEntry,
    record: CheckpointRecord | None,
) -> None:
    """Log a saved best with the selection that chose it and its value.

    Private helper - single caller is ResidentTrainer._checkpointed.
    Inputs: selection, entry (the chosen round's), record (None: the save
        failed, nothing logged). Output: none. Side effects: one log line.
    Exceptions: none.
    """
    if record is None:
        return
    scalar = selection.scalar
    score = None if scalar is None else entry.scores.get(scalar)
    value = "" if score is None else f" = {score:.4f}"
    logger.info(
        "new best %s (round %d) by %s%s",
        record.path,
        entry.report.round_index,
        selection.name,
        value,
    )


def _phase_outcome(
    report: RoundReport | None,
    best: _PhaseBest | None,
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
    plan: TrainingPlan, parts: TrainerParts, settings: TrainerSettings
) -> None:
    """Raise unless plan, parts and settings fit (see ResidentTrainer's
    constructor exceptions).

    Private helper - single caller is ResidentTrainer.__init__.
    Inputs: plan, parts, settings. Output: none. Side effects: none.
    Exceptions: ValueError naming the first problem.
    """
    if settings.budget < 1 or settings.log_every < 1:
        raise ValueError(f"budget and log_every must be >= 1, got {settings}")
    if set(parts.head_resets) != set(parts.dojos):
        raise ValueError(
            f"head_resets names {sorted(parts.head_resets)}, but the dojos are "
            f"{sorted(parts.dojos)}"
        )
    _require_plan_dojos(plan, parts.dojos)
    _require_trainable_heads(plan, parts)
    scalar = parts.selection.scalar
    if scalar is not None and scalar not in parts.scoring.scalar_names:
        raise ValueError(
            f"selection {scalar!r} is no scalar the round scorers can give (a deck "
            "AUC needs a scored game with decks; a label, that game's grouping)"
        )


def _require_plan_dojos(
    plan: TrainingPlan, dojos: Mapping[str, ResidentDojo[Any]]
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


def _require_trainable_heads(plan: TrainingPlan, parts: TrainerParts) -> None:
    """Raise if a head reset policy sits on a headless dojo, or a phase
    freezing the encoder trains a headless dojo.

    Private helper - single caller is _require_consistent.
    Inputs: plan, parts. Output: none. Side effects: none.
    Exceptions: ValueError naming the dojo or phase.
    """
    dojos = parts.dojos
    # A head reset needs a head; a frozen-encoder step needs one too
    for name, policy in parts.head_resets.items():
        if dojos[name].head() is None and not isinstance(policy, NeverReset):
            raise ValueError(
                f"dojo {name!r} has no head, so its head_reset must be never"
            )
    for phase in plan.phases:
        if phase.encoder_trainable:
            continue
        headless = sorted(
            name for name in phase.dojo_names if dojos[name].head() is None
        )
        if headless:
            raise ValueError(
                f"phase {phase.name!r} freezes the encoder, so headless dojos "
                f"{headless} would train nothing"
            )


def _training_draws(seed: int, device: torch.device) -> StepDraws:
    """The run's training generators: numpy and torch (on device), seeded
    from seed.

    Private helper - single caller is ResidentTrainer.__init__.
    Inputs: seed, device. Output: StepDraws. Side effects: none.
    Exceptions: none.
    """
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return StepDraws(np.random.default_rng(seed), generator)


def _trained_label(window: TrainingWindow, name: str) -> str:
    """name as a log shows it: with its slice when window trains a slice.

    Private helper - single caller is ResidentTrainer._log_window.
    Inputs: window, name (a dojo window trains). Output: str, e.g.
        "decks.mtg[0:1024]". Side effects: none. Exceptions: none.
    """
    cut = window.slice_of(name)
    return name if cut is None else f"{name}[{cut.start}:{cut.stop}]"
