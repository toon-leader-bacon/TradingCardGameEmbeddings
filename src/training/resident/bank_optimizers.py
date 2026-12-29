"""BankAdamW: the head banks' masked AdamW (plans/archive/step_program.md,
component 7). One AdamW state per bank parameter, stacked like the bank
([H, ...]), and a step count per head. A step moves only the heads whose
dojos had lessons (their tallies' weights > 0): a head without lessons
gets no momentum, no weight decay and no step count, so a dojo absent
from a step is exactly as it was. A failed step (non-finite) moves no
head, decided on the device.

The update per moved head is torch.optim.AdamW's (decoupled weight
decay, then the bias-corrected step), with its defaults; every head
shares the learning rate, a device tensor (StepInput's), and nothing
reads the device, so the step is capture-safe. reset_head re-initialises
one dojo's head in its bank and clears that row's state and count (the
entry point for a trained bank; HeadBank.reset_head alone keeps stale
moments). State is not yet checkpointed (the trainer's slice).
"""

from typing import Any, Mapping, NamedTuple

import torch
from torch import Tensor

from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.utils.step_planning.step_input import GraderName

# torch.optim.AdamW's defaults
DEFAULT_BETAS = (0.9, 0.999)
DEFAULT_EPS = 1e-8
DEFAULT_WEIGHT_DECAY = 1e-2


class BankAdamW:
    """Masked AdamW over every parameter of a set of head banks."""

    def __init__(
        self,
        banks: HeadBanks,
        betas: tuple[float, float] = DEFAULT_BETAS,
        eps: float = DEFAULT_EPS,
        weight_decay: float = DEFAULT_WEIGHT_DECAY,
    ) -> None:
        """Inputs: banks, betas, eps, weight_decay (AdamW's).
        Output: none. Side effects: allocates zeroed state beside every
            bank parameter. Exceptions: none.

        Example:
            >>> optimizer = BankAdamW(banks)
        """
        self._banks = banks
        self._betas = betas
        self._eps = eps
        self._weight_decay = weight_decay
        self._steps: dict[GraderName, Tensor] = {}
        self._averages: dict[GraderName, list[Tensor]] = {}
        self._squares: dict[GraderName, list[Tensor]] = {}
        # Headless banks (buffers only) have nothing to step
        self._trained = tuple(bank for bank in banks if list(bank.parameters()))
        for bank in self._trained:
            name = bank.shape.name
            parameters = list(bank.parameters())
            self._steps[name] = torch.zeros(
                bank.head_count, device=parameters[0].device
            )
            self._averages[name] = [torch.zeros_like(p) for p in parameters]
            self._squares[name] = [torch.zeros_like(p) for p in parameters]

    def step(
        self, moved: Mapping[GraderName, Tensor], lr: Tensor, failed: Tensor
    ) -> None:
        """One masked step of every bank with gradients.

        Inputs: moved (bank shape name -> bool [H], the heads with
            lessons this step; a bank absent from it, one the step did
            not grade, does not move and costs nothing), lr (0-dim float
            tensor on the banks' device), failed (bool scalar: no head
            moves).
        Output: none. Side effects: updates parameters, state and counts
            in place. Exceptions: none.

        Example:
            >>> optimizer.step({name: tallies.weights > 0}, inputs.learning_rates[1], failed)
        """
        beta1, beta2 = self._betas
        with torch.no_grad():
            for bank in self._trained:
                name = bank.shape.name
                if name not in moved:
                    continue
                heads = moved[name] & ~failed
                steps = self._steps[name] + heads.to(self._steps[name].dtype)
                self._steps[name].copy_(steps)
                counted = steps.clamp(min=1.0)
                corrections1 = 1.0 - beta1**counted
                corrections2 = 1.0 - beta2**counted
                pairs = zip(
                    bank.parameters(),
                    self._averages[name],
                    self._squares[name],
                    strict=True,
                )
                for parameter, average, square in pairs:
                    if parameter.grad is None:
                        continue
                    _masked_update(
                        parameter,
                        average,
                        square,
                        _Update(
                            heads,
                            lr,
                            corrections1,
                            corrections2,
                            self._betas,
                            self._eps,
                        ),
                        self._weight_decay,
                    )

    def zero_grad(self) -> None:
        """Drop every bank gradient. Inputs: none. Output: none.
        Side effects: sets gradients to None. Exceptions: none.

        Example:
            >>> optimizer.zero_grad()
        """
        for bank in self._trained:
            for parameter in bank.parameters():
                parameter.grad = None

    def parameters(self) -> list[torch.nn.Parameter]:
        """Every trained bank's parameters (what the step clips).
        Inputs: none. Output: list. Side effects: none. Exceptions: none.

        Example:
            >>> len(optimizer.parameters())
            12
        """
        return [p for bank in self._trained for p in bank.parameters()]

    def state_dict(self) -> dict[str, Any]:
        """Its state for a checkpoint: {"steps": bank name -> per-head step
        counts, "averages" and "squares": bank name -> one tensor per bank
        parameter (in parameters() order), "hyperparameters": betas, eps,
        weight decay}. The tensors are its own (not copies).

        Inputs: none. Output: dict. Side effects: none. Exceptions: none.

        Example:
            >>> sorted(optimizer.state_dict())
            ['averages', 'hyperparameters', 'squares', 'steps']
        """
        return {
            "steps": dict(self._steps),
            "averages": {name: list(state) for name, state in self._averages.items()},
            "squares": {name: list(state) for name, state in self._squares.items()},
            "hyperparameters": {
                "betas": self._betas,
                "eps": self._eps,
                "weight_decay": self._weight_decay,
            },
        }

    def reset_head(self, bank: HeadBank, dojo: str) -> None:
        """dojo's head re-initialised in bank, its state and count cleared
        in place.

        Inputs: bank (one of this optimizer's), dojo (one of its dojos).
        Output: none. Side effects: writes the head's row of the bank's
            parameters, state and count. Exceptions: KeyError for a dojo
            not in bank.

        Example:
            >>> optimizer.reset_head(banks.bank_of(shape), "rarity.mtg")
        """
        bank.reset_head(dojo)
        row = bank.head_index(dojo)
        name = bank.shape.name
        if name not in self._steps:
            return  # headless: no state
        with torch.no_grad():
            self._steps[name][row] = 0.0
            for state in (*self._averages[name], *self._squares[name]):
                state[row].zero_()


class _Update(NamedTuple):
    """One step's shared values: heads (bool [H], moving), lr, the bias
    corrections (float [H]), betas, eps."""

    heads: Tensor
    lr: Tensor
    corrections1: Tensor
    corrections2: Tensor
    betas: tuple[float, float]
    eps: float


def _masked_update(
    parameter: Tensor,
    average: Tensor,
    square: Tensor,
    update: _Update,
    weight_decay: float,
) -> None:
    """AdamW on parameter's moving rows, every other row unchanged.

    Private helper - single consumer is BankAdamW.step.
    Inputs: parameter ([H, ...] with a gradient), average, square (its
        state), update, weight_decay. Output: none.
    Side effects: writes parameter, average and square in place.
    Exceptions: none.
    """
    beta1, beta2 = update.betas
    view = (-1,) + (1,) * (parameter.dim() - 1)
    moving = update.heads.reshape(view)
    gradient = parameter.grad
    assert gradient is not None

    # The moments, on moving rows only
    average.copy_(
        torch.where(moving, beta1 * average + (1 - beta1) * gradient, average)
    )
    square.copy_(
        torch.where(moving, beta2 * square + (1 - beta2) * gradient * gradient, square)
    )

    # Decoupled decay, then the bias-corrected step (AdamW's order)
    decayed = parameter * (1 - update.lr * weight_decay)
    denominator = (
        square.sqrt() / update.corrections2.sqrt().reshape(view)
    ) + update.eps
    stepped = (
        decayed
        - (update.lr / update.corrections1.reshape(view)) * average / denominator
    )
    parameter.copy_(torch.where(moving, stepped, parameter))
