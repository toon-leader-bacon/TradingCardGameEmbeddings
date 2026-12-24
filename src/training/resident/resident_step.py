"""One resident training step. It reads no device value (a non-finite
step is decided on the device); on a GPU the bay's copy is non-blocking
too (step_copies.py).

Every dojo's step (planned_dojo.py) is planned by the runway and run
through PlannedRunner: the bay taken -> copied to a device set (the bay
released to the runway with the copy's event) -> its fill counted in the
ledger (so a step that raises later still shows in the window's slot
use) -> model -> the dojo's task loss -> the weighted total -> backward
-> clip -> optimizers stepped with found_inf (a non-finite step leaves
every weight unchanged, decided on the device) -> the step's ledger
counts -> the set finished (also when the step raised).
"""

from dataclasses import dataclass
from typing import Any, Iterable, NamedTuple, Sequence

import torch

from src.dojos.resident.dojo_loss import DojoLoss
from src.dojos.resident.resident_dojo import ResidentDojo
from src.training.loss_weighting import LossWeighting, baseline_floor_of
from src.training.resident.dojo_planning import PlannedRunner
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.runway import Runway, RunwayStep
from src.training.resident.step_copies import CopiedStep, CopyEvent, StepCopies
from src.training.resident.step_ledger import StepLedger


@dataclass(frozen=True, eq=False)
class StepOptimizers:
    """A phase's optimizers, every one a fused AdamW (found_inf skips a
    step on the device). encoder: the model's (None when the phase
    freezes the encoder); heads: every dojo head's."""

    encoder: torch.optim.Optimizer | None
    heads: HeadOptimizers


@dataclass(frozen=True, eq=False)
class PlannedTraining:
    """How dojos train: runway (plans their requested steps), copies (takes
    a planned step's bay to the device), runner (runs it)."""

    runway: Runway
    copies: StepCopies
    runner: PlannedRunner


class WeightedLoss(NamedTuple):
    """A step's loss two ways. total: what backward runs on.
    normalized: value over its floored baseline, detached (logged)."""

    total: torch.Tensor
    normalized: torch.Tensor


class TrainingStep:
    """Takes resident steps for one run: the parts every step uses."""

    def __init__(
        self,
        loss_weighting: LossWeighting | None,
        generator: torch.Generator,
        planned: PlannedTraining,
    ) -> None:
        """Inputs: loss_weighting (None: the raw loss, the raw-loss
            control), generator (on the model's device: the vector
            edits' value draws, advanced by every step), planned (the
            runway and the planned runner).
        Output: none (constructor). Side effects: none.
        Exceptions: none.

        Example:
            >>> step = TrainingStep(plan.loss_weighting, generator, planned)
        """
        self._loss_weighting = loss_weighting
        self._floor = baseline_floor_of(loss_weighting)
        self._generator = generator
        self._planned = planned

    def take(
        self,
        dojo: ResidentDojo[Any, Any],
        optimizers: StepOptimizers,
        max_grad_norm: float,
        ledger: StepLedger,
        step: int,
    ) -> int:
        """One step on dojo's next TRAIN examples, planned by the runway.
        Weights change unless the step is non-finite; the ledger counts
        it either way.

        Inputs: dojo, optimizers (the phase's; learning rates already set),
            max_grad_norm (the phase's), ledger, step (the phase's step
            index; the step was requested of the runway under it, for
            dojo).
        Output: the step's examples (a host int: what the StageManager
            counts toward exhaustion).
        Side effects: advances the generator; updates the model's and dojo's
            head weights and optimizer state; clears gradients; updates
            the ledger; takes and releases the runway's step; copies it.
        Exceptions: ValueError if the runway's step is another dojo's;
            RunwayFault if it was not requested (or the runway failed);
            whatever the dojo, model or assembler raises (the caller counts
            it with ledger.record_exception).

        Example:
            >>> step.take(dojos["decks.mtg"], optimizers, phase.max_grad_norm, ledger, 17)
        """
        # The step's bay on the device (released to the runway either way)
        taken = self._planned.runway.take(step)
        copied = self._copied(dojo, taken)
        try:
            ledger.record_fill(dojo.name, taken.planned.fill)

            # The step's loss, scaled by its weight over its baseline
            loss = self._planned.runner.loss_of(
                dojo, copied.step, taken.planned.draft, self._generator
            )
            total, normalized = self._weighted(dojo.name, loss)
            total.backward()

            # Clip and step without a read: a non-finite step is skipped on
            # the device
            parameters = _stepped_parameters(optimizers, dojo.name)
            norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
            failed = ~(torch.isfinite(total) & torch.isfinite(norm))
            _step_unless_failed(optimizers, dojo.name, failed)
            ledger.record_step(dojo.name, loss.value.detach(), normalized, failed)
        finally:
            # Every kernel reading the set is queued
            self._planned.copies.finished(copied)
        return taken.planned.fill.examples_kept

    def _copied(self, dojo: ResidentDojo[Any, Any], taken: RunwayStep) -> CopiedStep:
        """taken's bay copied to a device set after checking it is dojo's;
        the bay released to the runway with the copy's event (None when no
        copy was made or the copy failed: then none is running).

        Private helper - single caller is take.
        Inputs: dojo, taken. Output: CopiedStep.
        Side effects: the copy; Runway.release.
        Exceptions: ValueError if taken is another dojo's; the copy's.
        """
        landed: CopyEvent | None = None
        try:
            if taken.request.dojo != dojo.name:
                raise ValueError(
                    f"step {taken.request.step} was planned for "
                    f"{taken.request.dojo!r}, not {dojo.name!r}"
                )
            result = self._planned.copies.copied(taken.planned.step)
            landed = result.landed
            return result
        finally:
            self._planned.runway.release(taken.request.step, landed)

    def _weighted(self, dojo: str, loss: DojoLoss) -> WeightedLoss:
        """The step's total and its normalized loss, from one ratio:
        normalized = value / max(baseline, floor) (the baseline detached;
        the floor is baseline_floor_of the weighting); total
        = weight * normalized under loss weighting, value alone without.

        Private helper - single caller is take.
        Inputs: dojo, loss. Output: WeightedLoss. Side effects: none.
        Exceptions: none.
        """
        weighting = self._loss_weighting
        ratio = loss.value / loss.baseline.detach().clamp(min=self._floor)
        if weighting is None:
            return WeightedLoss(loss.value, ratio.detach())
        return WeightedLoss(weighting.weights.get(dojo, 1.0) * ratio, ratio.detach())


def _stepped_parameters(
    optimizers: StepOptimizers, dojo: str
) -> Sequence[torch.nn.Parameter]:
    """The parameters this step updates: the encoder optimizer's (if any)
    and dojo's head optimizer's (if any).

    Private helper - single caller is TrainingStep.take.
    Inputs: optimizers, dojo. Output: list of parameters.
    Side effects: none. Exceptions: none.
    """
    parameters: list[torch.nn.Parameter] = []
    head_optimizer = optimizers.heads.optimizer_of(dojo)
    for optimizer in (optimizers.encoder, head_optimizer):
        if optimizer is not None:
            for group in optimizer.param_groups:
                parameters.extend(group["params"])
    return parameters


def _step_unless_failed(
    optimizers: StepOptimizers, dojo: str, failed: torch.Tensor
) -> None:
    """Step the encoder optimizer and dojo's head optimizer with found_inf
    = failed as a float32 scalar on their device (1.0 or 0.0; a fused
    AdamW then leaves its weights and state unchanged), then clear their
    gradients.

    Private helper - single caller is TrainingStep.take.
    Inputs: optimizers, dojo, failed (bool scalar on the device).
    Output: none. Side effects: optimizer steps; zeroes gradients.
    Exceptions: none.
    """
    for optimizer in (optimizers.encoder, optimizers.heads.optimizer_of(dojo)):
        if optimizer is None:
            continue
        # Fused AdamW reads found_inf: a 1.0 skips the step, weights and state alike
        setattr(optimizer, "found_inf", failed.float())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


def clear_gradients(optimizers: StepOptimizers, dojos: Iterable[str]) -> None:
    """Drop every gradient the phase's optimizers hold (after a step that
    raised mid-way).

    Inputs: optimizers, dojos (names whose head optimizers to clear).
    Output: none. Side effects: sets gradients to None.
    Exceptions: none.

    Example:
        >>> clear_gradients(optimizers, dojos)
    """
    if optimizers.encoder is not None:
        optimizers.encoder.zero_grad(set_to_none=True)
    for dojo in dojos:
        optimizer = optimizers.heads.optimizer_of(dojo)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
