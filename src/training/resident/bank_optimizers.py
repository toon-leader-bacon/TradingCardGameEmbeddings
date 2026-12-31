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
moments). State goes into latest/state.pt (state_dict) and back on a
resume (load_state_dict).

Batched per bank: a bank's AdamW state is one flat [H, K] tensor per
moment (K: the bank's parameters' per-head sizes, concatenated), and a
step whose bank parameters all have gradients updates the bank in one
pass over flat [H, K] values (its gradients and parameters
concatenated, then the parameters copied back with one multi-tensor
copy) instead of one pass per parameter: the same elementwise
arithmetic, so the same values, with a fraction of the kernels. A step
where some parameter has no gradient updates the others one by one,
through views of the flat state.
"""

from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple, Sequence

import torch
from torch import Tensor

from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.utils.step_planning.step_input import GraderName

# torch.optim.AdamW's defaults
DEFAULT_BETAS = (0.9, 0.999)
DEFAULT_EPS = 1e-8
DEFAULT_WEIGHT_DECAY = 1e-2


@dataclass(frozen=True, eq=False)
class _BankState:
    """One bank's AdamW state: steps (float [H], per head), average and
    square (float [H, K], flat), sizes (each bank parameter's per-head
    numel, in parameters() order: the flat layout, K their sum), and
    views (per bank parameter: its [H, ...] views of average and
    square)."""

    steps: Tensor
    sizes: tuple[int, ...]
    average: Tensor
    square: Tensor
    average_views: tuple[Tensor, ...]
    square_views: tuple[Tensor, ...]

    @classmethod
    def zeros_for(cls, parameters: list[Tensor]) -> "_BankState":
        """Zeroed state for a bank's parameters (each [H, ...]).

        Inputs: parameters (non-empty, one device and dtype, one H).
        Output: _BankState. Side effects: allocates. Exceptions: none.
        """
        heads = parameters[0].shape[0]
        sizes = [p[0].numel() for p in parameters]
        first = parameters[0]
        average = first.new_zeros(heads, sum(sizes))
        square = first.new_zeros(heads, sum(sizes))
        return cls(
            torch.zeros(heads, device=first.device),
            tuple(sizes),
            average,
            square,
            _views_of(average, parameters, sizes),
            _views_of(square, parameters, sizes),
        )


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
        # Headless banks (buffers only) have nothing to step
        self._trained = tuple(bank for bank in banks if list(bank.parameters()))
        self._states: dict[GraderName, _BankState] = {
            bank.shape.name: _BankState.zeros_for(list(bank.parameters()))
            for bank in self._trained
        }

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
                state = self._states[name]
                heads = moved[name] & ~failed
                steps = state.steps + heads.to(state.steps.dtype)
                state.steps.copy_(steps)
                counted = steps.clamp(min=1.0)
                update = _Update(
                    heads,
                    lr,
                    1.0 - beta1**counted,
                    1.0 - beta2**counted,
                    self._betas,
                    self._eps,
                    self._weight_decay,
                )
                parameters: list[Tensor] = list(bank.parameters())
                gradients = _every_gradient(parameters)
                if gradients is not None:
                    _bank_update(parameters, gradients, state, update)
                else:
                    _each_update(parameters, state, update)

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
            "steps": {name: state.steps for name, state in self._states.items()},
            "averages": {
                name: list(state.average_views) for name, state in self._states.items()
            },
            "squares": {
                name: list(state.square_views) for name, state in self._states.items()
            },
            "hyperparameters": {
                "betas": self._betas,
                "eps": self._eps,
                "weight_decay": self._weight_decay,
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Copy a state_dict()'s values into this optimizer's own state (in
        place: a captured graph's tensors stay the same objects).

        Inputs: state (a state_dict() of an optimizer over the same banks).
        Output: none. Side effects: writes the steps and moments.
        Exceptions: ValueError when the banks, the tensor shapes or the
            hyperparameters differ.

        Example:
            >>> optimizer.load_state_dict(saved["bank_optimizer"])
        """
        hyperparameters = {
            "betas": tuple(self._betas),
            "eps": self._eps,
            "weight_decay": self._weight_decay,
        }
        saved = dict(state["hyperparameters"])
        saved["betas"] = tuple(saved["betas"])
        if saved != hyperparameters:
            raise ValueError(f"hyperparameters {saved} differ from {hyperparameters}")
        if set(state["steps"]) != set(self._states):
            raise ValueError(
                f"banks {sorted(state['steps'])} differ from {sorted(self._states)}"
            )
        own = self.state_dict()
        with torch.no_grad():
            for name, bank in self._states.items():
                _copy_into(bank.steps, state["steps"][name], name)
                for moment in ("averages", "squares"):
                    saved_moments = state[moment][name]
                    if len(saved_moments) != len(own[moment][name]):
                        raise ValueError(f"bank {name!r} has another parameter count")
                    for target, source in zip(own[moment][name], saved_moments):
                        _copy_into(target, source, name)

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
        state = self._states.get(name)
        if state is None:
            return  # headless: no state
        with torch.no_grad():
            state.steps[row] = 0.0
            state.average[row].zero_()
            state.square[row].zero_()


class _Update(NamedTuple):
    """One bank step's shared values: heads (bool [H], moving), lr, the
    bias corrections (float [H]), betas, eps, weight_decay."""

    heads: Tensor
    lr: Tensor
    corrections1: Tensor
    corrections2: Tensor
    betas: tuple[float, float]
    eps: float
    weight_decay: float


def _copy_into(target: Tensor, source: Tensor, bank: GraderName) -> None:
    """source's values into target, in place, refusing another shape.

    Private helper - single consumer is BankAdamW.load_state_dict.
    Inputs: target, source, bank (named in the error). Output: none.
    Side effects: writes target. Exceptions: ValueError for a shape
        mismatch.
    """
    if target.shape != source.shape:
        raise ValueError(
            f"bank {bank!r}: saved shape {tuple(source.shape)} is not "
            f"{tuple(target.shape)}"
        )
    target.copy_(source)


def _views_of(
    flat: Tensor, parameters: list[Tensor], sizes: Sequence[int]
) -> tuple[Tensor, ...]:
    """flat's ([H, K]) column spans, each viewed as its parameter's shape.

    Private helper - consumers are _BankState.zeros_for and _bank_update.
    Inputs: flat, parameters, sizes (per-head numels, summing to K).
    Output: tuple of views (writing one writes flat).
    Side effects: none. Exceptions: none.
    """
    spans = flat.split(list(sizes), dim=1)
    return tuple(span.view(p.shape) for span, p in zip(spans, parameters, strict=True))


def _every_gradient(parameters: list[Tensor]) -> list[Tensor] | None:
    """Every parameter's gradient, or None when any has none.

    Private helper - single consumer is BankAdamW.step.
    Inputs: parameters. Output: list of Tensor or None.
    Side effects: none. Exceptions: none.
    """
    result: list[Tensor] = []
    for parameter in parameters:
        if parameter.grad is None:
            return None
        result.append(parameter.grad)
    return result


def _bank_update(
    parameters: list[Tensor],
    gradients: list[Tensor],
    state: _BankState,
    update: _Update,
) -> None:
    """AdamW on every parameter of one bank in one flat pass: the
    gradients and parameters concatenated per head ([H, K]), the masked
    update on them and the flat state, the parameters copied back.

    Private helper - single consumer is BankAdamW.step.
    Inputs: parameters (each [H, ...]), gradients (theirs, in order),
        state (theirs), update. Output: none.
    Side effects: writes the parameters and the state in place.
    Exceptions: none.
    """
    heads = state.average.shape[0]
    gradient = torch.cat([g.reshape(heads, -1) for g in gradients], dim=1)
    flat = torch.cat([p.reshape(heads, -1) for p in parameters], dim=1)
    _masked_update(flat, gradient, state.average, state.square, update)
    # One multi-tensor op for the copy back (torch's foreach API)
    torch._foreach_copy_(parameters, list(_views_of(flat, parameters, state.sizes)))


def _each_update(parameters: list[Tensor], state: _BankState, update: _Update) -> None:
    """AdamW on each parameter of one bank that has a gradient, through
    its views of the flat state (the others, and their state, unchanged;
    the bank's per-head step count still advances for them, being the
    bank's, where torch's AdamW counts per parameter).

    Private helper - single consumer is BankAdamW.step.
    Inputs: parameters, state (theirs), update. Output: none.
    Side effects: writes those parameters and their state in place.
    Exceptions: none.
    """
    views = zip(parameters, state.average_views, state.square_views, strict=True)
    for parameter, average, square in views:
        if parameter.grad is not None:
            _masked_update(parameter, parameter.grad, average, square, update)


def _masked_update(
    parameter: Tensor,
    gradient: Tensor,
    average: Tensor,
    square: Tensor,
    update: _Update,
) -> None:
    """AdamW on parameter's moving rows (dim 0), every other row
    unchanged.

    Private helper - consumers are _bank_update and _each_update.
    Inputs: parameter ([H, ...]; a bank parameter, or a bank's flat
        [H, K] values), gradient, average, square (its state, same
        shape), update. Output: none.
    Side effects: writes parameter, average and square in place.
    Exceptions: none.
    """
    beta1, beta2 = update.betas
    weight_decay = update.weight_decay
    view = (-1,) + (1,) * (parameter.dim() - 1)
    moving = update.heads.reshape(view)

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
