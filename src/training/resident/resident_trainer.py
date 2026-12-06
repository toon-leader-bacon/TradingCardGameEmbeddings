"""ResidentTrainer: phases -> rounds -> steps over resident dojos, as the
object trainer, over its TrainingPlan.

A round: draw the round's schedule over the window's active dojos, take
its steps (resident_step.py), then at round end read the fault counters
(the one round-time read besides log lines), score every resident dojo
on VALIDATION, update saturation, reset heads by policy, notify
listeners and checkpoint. A Python exception in a step ends that step
and counts as one of the dojo's failures; fault decisions are made at
round end.
"""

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
from src.schema.splits import Split
from src.training.diet.diet_sampler import DietSampler, diet_sampler_for
from src.training.diet.round_schedule import draw_round_schedule
from src.training.diet.saturation_tracker import SaturationTracker
from src.training.plan import Phase, TrainingPlan
from src.training.loss_weighting import baseline_floor_of
from src.training.recording.reports import (
    CheckpointRecord,
    DojoStatus,
    RoundReport,
    SplitLoss,
    TrainingResult,
    is_new_best,
)
from src.training.recording.run_listener import RunListener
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
from src.training.resident.scoring import SplitScorer, scoring_draws
from src.training.resident.stage_manager import StageManager, StageWindow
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
    """

    model: ChunkedCardModel
    dojos: Mapping[str, ResidentDojo[Any]]
    composer: OrderComposer
    stage: StageManager
    heads: HeadOptimizers
    head_resets: Mapping[str, HeadResetPolicy]


class TrainerSettings(NamedTuple):
    """budget: B, cards per step. log_every: steps between log lines."""

    budget: int
    log_every: int


@dataclass
class _PhaseState:
    """One phase in progress (mutable: the trainer's own bookkeeping).

    window: the resident dojos. optimizers: the phase's. tracker,
    sampler: the phase's diet. ledger: its device counters. quarantined:
    dojos out of the diet for the rest of the phase. step_attempts: for
    the learning rate schedule. previous_statuses: the last round's (a
    head resets when its dojo turns SATURATED).
    """

    phase: Phase
    window: StageWindow
    optimizers: StepOptimizers
    tracker: SaturationTracker
    sampler: DietSampler
    ledger: StepLedger
    quarantined: set[str]
    step_attempts: int = 0
    previous_statuses: dict[str, DojoStatus] = field(default_factory=dict)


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
            >>> trainer = ResidentTrainer(plan, parts, TrainerSettings(1024, 200), ckpt, [])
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
        self._scorer = SplitScorer(runner, baseline_floor_of(plan.loss_weighting))
        self._schedule_rng = random.Random(plan.seed)

    def run(self) -> TrainingResult:
        """Every phase of the plan in order.

        Inputs: none. Output: TrainingResult (the last round's report, the
            best checkpoint of the last phase that wrote one, and why the
            run stopped early, if it did).
        Side effects: trains the model and heads; moves units; writes
            checkpoints; notifies listeners; logs.
        Exceptions: none for step, scoring, checkpoint or listener
            failures (logged); KeyboardInterrupt propagates.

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
        """Enter the phase's window, freeze or unfreeze the encoder, and
        make the phase's optimizers, tracker, sampler and ledger.

        Private helper - single caller is run.
        Inputs: phase. Output: _PhaseState.
        Side effects: moves units; sets requires_grad; logs.
        Exceptions: none.
        """
        parts = self._parts
        window = parts.stage.windows(phase, self._plan.held_out_dojos)[0]
        parts.stage.enter(window)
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
            window=window,
            optimizers=StepOptimizers(encoder, parts.heads),
            tracker=SaturationTracker(phase.saturation, phase.dojo_names),
            sampler=diet_sampler_for(phase.diet_rule),
            ledger=StepLedger(phase.dojo_names, self._plan.faults, self._device),
            quarantined=set(),
        )

    def _run_phase(self, state: _PhaseState, started: float) -> _PhaseOutcome:
        """The phase's rounds: to saturation, its round cap, giving up, or
        every dojo quarantined.

        Private helper - single caller is run.
        Inputs: state, started (time.monotonic() at run start).
        Output: _PhaseOutcome. Side effects: as run. Exceptions: as run.
        """
        phase = state.phase
        report: RoundReport | None = None
        best: CheckpointRecord | None = None
        for round_index in range(phase.max_rounds):
            self._train_round(state)

            # Round end: faults first (current weights may be corrupt)
            if self._quarantine_or_give_up(state):
                return _PhaseOutcome(
                    report, best, f"too many failures in {phase.name!r}"
                )
            # Saved before head resets: a checkpoint holds the heads its round scored
            report = self._scored_round(state, round_index, started)
            self._notify(state, report)
            best = self._checkpointed(state, report, best)
            self._reset_heads(state, report, round_index)
            if state.quarantined.issuperset(phase.dojo_names):
                return _PhaseOutcome(
                    report, best, f"every dojo quarantined in {phase.name!r}"
                )
            if state.tracker.phase_done(frozenset(state.quarantined)):
                break
        return _PhaseOutcome(report, best, None)

    def _train_round(self, state: _PhaseState) -> None:
        """steps_per_round steps over a schedule drawn at round start from
        the active dojos (the tracker's ACTIVE ones in the window, less the
        quarantined), a log line every log_every steps and one for the
        round's last partial window, so no window's step time spans
        round-end work.

        Private helper - single caller is _run_phase.
        Inputs: state. Output: none.
        Side effects: trains; advances the draws and schedule rng; logs.
        Exceptions: none for a failing step (counted in the ledger);
            KeyboardInterrupt propagates.
        """
        phase = state.phase
        active = [
            self._parts.dojos[name]
            for name in state.tracker.active_dojo_names()
            if name in state.window.trained and name not in state.quarantined
        ]
        if not active:
            return
        schedule = draw_round_schedule(
            state.sampler, active, phase.steps_per_round, self._schedule_rng
        )

        # Train mode only where weights train: a frozen encoder runs in eval
        self._parts.model.train(phase.encoder_trainable)
        for dojo in self._parts.dojos.values():
            head = dojo.head()
            if head is not None:
                head.train()

        window_started = time.monotonic()
        for index, name in enumerate(schedule.dojo_names):
            self._attempted_step(state, name)
            if (index + 1) % self._settings.log_every == 0:
                window_started = self._logged_window(state, window_started)
        if phase.steps_per_round % self._settings.log_every != 0:
            self._logged_window(state, window_started)

    def _logged_window(self, state: _PhaseState, window_started: float) -> float:
        """Log the ledger's window: per dojo its steps, failures and mean
        losses, and the window's seconds per step (wall clock between two
        synchronizing reads).

        Private helper - single caller is _train_round.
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

    def _attempted_step(self, state: _PhaseState, name: str) -> None:
        """Set the step's learning rates and take it; a raising step is
        counted as the dojo's failure and its gradients and memory freed.

        Private helper - single caller is _train_round.
        Inputs: state, name (the scheduled dojo). Output: none.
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
        try:
            self._step.take(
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

    def _scored_round(
        self, state: _PhaseState, round_index: int, started: float
    ) -> RoundReport:
        """VALIDATION scoring of every dojo in the window (eval mode, no
        gradients, at most eval_examples_per_dojo examples, fixed draws);
        a dojo whose scoring raises is logged and left out. Then the
        tracker's statuses and the RoundReport.

        Private helper - single caller is _run_phase.
        Inputs: state, round_index, started.
        Output: RoundReport. Side effects: device reads; tracker update.
        Exceptions: none.
        """
        parts = self._parts
        parts.model.eval()
        losses: dict[str, SplitLoss] = {}
        for name in sorted(state.window.trained | state.window.scored):
            dojo = parts.dojos[name]
            head = dojo.head()
            if head is not None:
                head.eval()
            draws = scoring_draws(self._plan.seed, name, Split.VALIDATION, self._device)
            try:
                split_loss = self._scorer.scored(
                    dojo, Split.VALIDATION, self._plan.eval_examples_per_dojo, draws
                )
            except Exception:
                logger.error(
                    "[%s] scoring %r failed", state.phase.name, name, exc_info=True
                )
                continue
            if split_loss is not None:
                losses[name] = split_loss

        # The tracker judges normalized loss (held-out names are ignored)
        statuses = state.tracker.record_round(
            {name: split_loss.normalized for name, split_loss in losses.items()}
        )
        return RoundReport(
            phase=state.phase.name,
            round_index=round_index,
            step=state.step_attempts,
            elapsed_seconds=time.monotonic() - started,
            per_dojo_validation_loss=losses,
            statuses=statuses,
            quarantined=frozenset(state.quarantined),
            held_out=self._plan.held_out_dojos,
        )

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

    def _notify(self, state: _PhaseState, report: RoundReport) -> None:
        """Every listener's on_round_end; ResidentRunListeners'
        on_resident_round too (window, tiers, VRAM peak, then the peak
        reset). A raising listener is logged and skipped.

        Private helper - single caller is _run_phase.
        Inputs: state, report. Output: none.
        Side effects: listeners'; resets the device's peak memory stats.
        Exceptions: none.
        """
        for listener in self._listeners:
            try:
                listener.on_round_end(report)
            except Exception:
                logger.warning("listener failed in on_round_end", exc_info=True)

        # The residency record, then a fresh peak for the next round
        on_cuda = self._device.type == "cuda"
        peak = torch.cuda.max_memory_allocated(self._device) if on_cuda else 0
        if on_cuda:
            self._log_vram_peak(state, report, peak)
        record = ResidentRoundRecord(
            report.phase,
            report.round_index,
            state.window,
            self._parts.stage.tiers(),
            peak,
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

    def _log_vram_peak(
        self, state: _PhaseState, report: RoundReport, peak_allocated: int
    ) -> None:
        """One log line: the round's peak allocated and reserved VRAM
        beside the StageManager's plan for the window and the budget.

        Private helper - single caller is _notify.
        Inputs: state, report, peak_allocated (bytes).
        Output: none. Side effects: logs; reads the device's peak
            reserved bytes. Exceptions: none.
        """
        stage = self._parts.stage
        peak_reserved = torch.cuda.max_memory_reserved(self._device)
        logger.info(
            "[%s] round %d VRAM: peak %.2f GiB allocated, %.2f GiB reserved; "
            "planned %.2f GiB of the %.2f GiB budget",
            report.phase,
            report.round_index,
            peak_allocated / _GIB,
            peak_reserved / _GIB,
            stage.planned_bytes(state.window) / _GIB,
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
        report: RoundReport,
        best: CheckpointRecord | None,
    ) -> CheckpointRecord | None:
        """Save report's round as the phase best when it beats best on the
        diet dojos both scored (is_better_round; the first round with any
        diet dojo scored), notifying listeners; then save latest. Failures
        are logged; best is returned unchanged then.

        Private helper - single caller is _run_phase.
        Inputs: state, report, best. Output: the phase's best so far.
        Side effects: writes checkpoints; notifies listeners.
        Exceptions: none.
        """
        checkpointer = self._checkpointer
        if checkpointer is None:
            return None
        parts = self._parts
        names = state.phase.dojo_names
        saved = (parts.model, parts.heads, parts.dojos, state.optimizers.encoder)

        # A new best: beats best, or is the first round with a diet dojo scored
        if is_new_best(report, None if best is None else best.report, names):
            best = self._saved_best(state, report) or best

        try:
            checkpointer.save_latest(*saved, self._plan, report)
        except Exception:
            logger.error("latest checkpoint save failed", exc_info=True)
        return best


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
