"""One resident training step, with no device read.

order (host) -> composed batch -> model -> each order's loss -> the
weighted total -> backward -> clip -> optimizers stepped with found_inf
(a non-finite step leaves every weight unchanged, decided on the device)
-> the step's ledger counts.
"""

from dataclasses import dataclass
from typing import Any, Iterable, NamedTuple, Sequence

import torch

from src.dojos.resident.orders import DojoLoss, StepDraws
from src.dojos.resident.resident_dojo import ResidentDojo
from src.training.loss_weighting import LossWeighting, baseline_floor_of
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.order_composition import OrderRunner
from src.training.resident.step_ledger import StepLedger


@dataclass(frozen=True, eq=False)
class StepOptimizers:
    """A phase's optimizers, every one a fused AdamW (found_inf skips a
    step on the device). encoder: the model's (None when the phase
    freezes the encoder); heads: every dojo head's."""

    encoder: torch.optim.Optimizer | None
    heads: HeadOptimizers


class WeightedLoss(NamedTuple):
    """A step's loss two ways. total: what backward runs on.
    normalized: value over its floored baseline, detached (logged)."""

    total: torch.Tensor
    normalized: torch.Tensor


class TrainingStep:
    """Takes resident steps for one run: the parts every step uses."""

    def __init__(
        self,
        runner: OrderRunner,
        loss_weighting: LossWeighting | None,
        draws: StepDraws,
    ) -> None:
        """Inputs: runner (the run's model, composer and budget),
            loss_weighting (None: the raw loss, the raw-loss control),
            draws (the run's training generators, advanced by every step).
        Output: none (constructor). Side effects: none.
        Exceptions: none.

        Example:
            >>> step = TrainingStep(runner, plan.loss_weighting, draws)
        """
        self._runner = runner
        self._loss_weighting = loss_weighting
        self._floor = baseline_floor_of(loss_weighting)
        self._draws = draws

    def take(
        self,
        dojo: ResidentDojo[Any],
        optimizers: StepOptimizers,
        max_grad_norm: float,
        ledger: StepLedger,
    ) -> int:
        """One step on dojo's next TRAIN order. Weights change unless the
        step is non-finite; the ledger counts it either way.

        Inputs: dojo, optimizers (the phase's; learning rates already set),
            max_grad_norm (the phase's), ledger.
        Output: the order's examples (CardOrder.examples, a host int: what
            the StageManager counts toward exhaustion).
        Side effects: advances the draws; updates the model's and dojo's
            head weights and optimizer state; clears gradients; updates
            the ledger.
        Exceptions: ValueError if the order does not fill the budget;
            whatever the dojo, model or composer raises (the caller counts
            it with ledger.record_exception).

        Example:
            >>> step.take(dojos["decks.mtg"], optimizers, phase.max_grad_norm, ledger)
        """
        # The order's loss, scaled by its weight over its baseline
        order = dojo.train_order(self._runner.budget, self._draws)
        loss = self._runner.loss_of(dojo, order, self._draws.device)
        total, normalized = self._weighted(dojo.name, loss)
        total.backward()

        # Clip and step without a read: a non-finite step is skipped on the device
        parameters = _stepped_parameters(optimizers, dojo.name)
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
        failed = ~(torch.isfinite(total) & torch.isfinite(norm))
        _step_unless_failed(optimizers, dojo.name, failed)
        ledger.record_step(dojo.name, loss.value.detach(), normalized, failed)
        return order.examples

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
