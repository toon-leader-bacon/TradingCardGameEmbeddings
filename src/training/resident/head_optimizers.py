"""HeadOptimizers: one small fused AdamW per dojo head, by dojo name.

Fused, so the trainer can skip a non-finite step on the device (the
optimizer's found_inf). A head reset is the dojo's reset_head plus a new
optimizer for that head (renew). Every head shares one learning rate,
set each step (the phase's head_lr times its schedule). When a head
moves between tiers, its optimizer state follows (move_state_with_head).
"""

from typing import Any

import torch
from torch import nn

# AdamW keeps two state tensors per parameter (exp_avg, exp_avg_sq)
_ADAMW_STATE_MULTIPLIER = 2


class HeadOptimizers:
    """Registry: dojo name -> its head's optimizer (None: headless)."""

    def __init__(self) -> None:
        """Inputs: none. Output: none (constructor). Side effects: none.
        Exceptions: none.

        Example:
            >>> heads = HeadOptimizers()
        """
        self._optimizers: dict[str, torch.optim.Optimizer | None] = {}
        self._learning_rate = 0.0

    def register(self, dojo: str, head: nn.Module | None) -> None:
        """Register dojo, with a new optimizer over head's parameters (at
        the current learning rate), or as headless.

        Inputs: dojo (its run name), head (None for a headless dojo).
        Output: none. Side effects: creates an optimizer.
        Exceptions: ValueError if dojo is already registered or head has
            no trainable parameter.

        Example:
            >>> heads.register("decks.mtg", None)
        """
        if dojo in self._optimizers:
            raise ValueError(f"dojo {dojo!r} is already registered")
        self._optimizers[dojo] = None if head is None else self._optimizer_for(head)

    def optimizer_of(self, dojo: str) -> torch.optim.Optimizer | None:
        """dojo's optimizer, None for a headless dojo.

        Inputs: dojo. Output: optimizer or None. Side effects: none.
        Exceptions: KeyError if dojo is not registered.

        Example:
            >>> heads.optimizer_of("decks.mtg") is None
            True
        """
        if dojo not in self._optimizers:
            raise KeyError(f"dojo {dojo!r} is not registered")
        return self._optimizers[dojo]

    def renew(self, dojo: str, head: nn.Module) -> None:
        """Replace dojo's optimizer with a new one over head (its reset
        head): the old moments do not carry over.

        Inputs: dojo, head (the registered head: heads keep their
            Parameter objects for life). Output: none.
        Side effects: replaces an optimizer.
        Exceptions: KeyError if dojo is not registered; ValueError if it
            was registered headless, or head's trainable parameters are
            not the registered ones.

        Example:
            >>> dojo.reset_head(); heads.renew(dojo.name, dojo.head())
        """
        old = self.optimizer_of(dojo)
        if old is None:
            raise ValueError(f"dojo {dojo!r} was registered without a head")
        result = self._optimizer_for(head)
        if _parameter_ids(result) != _parameter_ids(old):
            raise ValueError(
                f"dojo {dojo!r}'s head has other parameters than the registered "
                "ones (a reset must keep them, changing their data in place)"
            )
        self._optimizers[dojo] = result

    def set_learning_rate(self, learning_rate: float) -> None:
        """Every head's learning rate, now and for optimizers made later.

        Inputs: learning_rate (>= 0). Output: none.
        Side effects: sets each param group's lr.
        Exceptions: ValueError if learning_rate < 0.

        Example:
            >>> heads.set_learning_rate(phase.head_lr * multiplier)
        """
        if learning_rate < 0:
            raise ValueError(f"learning_rate must be >= 0, got {learning_rate}")
        self._learning_rate = learning_rate
        for optimizer in self._optimizers.values():
            if optimizer is None:
                continue
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

    def move_state_with_head(self, dojo: str) -> None:
        """Move dojo's optimizer state onto its parameters' devices, after
        its head moved (nothing for a headless dojo or before its first
        step).

        Inputs: dojo. Output: none.
        Side effects: copies state tensors between host and device,
            non-blocking: a host read of moved state (state_dict) is safe
            only after the device is synchronized.
        Exceptions: KeyError if dojo is not registered.

        Example:
            >>> dojo.move_to(StageTier.DEVICE, parts); heads.move_state_with_head(dojo.name)
        """
        optimizer = self.optimizer_of(dojo)
        if optimizer is None:
            return
        for parameter, state in optimizer.state.items():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(parameter.device, non_blocking=True)

    def state_multiplier(self) -> int:
        """Optimizer state tensors per parameter (AdamW: 2), for sizing a
        head unit. Inputs: none. Output: int. Side effects: none.
        Exceptions: none.

        Example:
            >>> HeadOptimizers().state_multiplier()
            2
        """
        return _ADAMW_STATE_MULTIPLIER

    def state_dict(self) -> dict[str, Any]:
        """Each headed dojo's optimizer state_dict, by dojo name (for
        state.pt). Inputs: none. Output: dict. Side effects: none.
        Exceptions: none.

        Example:
            >>> sorted(heads.state_dict())
            ['cards.mtg']
        """
        return {
            dojo: optimizer.state_dict()
            for dojo, optimizer in self._optimizers.items()
            if optimizer is not None
        }

    def _optimizer_for(self, head: nn.Module) -> torch.optim.Optimizer:
        """A fused AdamW over head's trainable parameters at the current
        learning rate (default weight decay, as the object trainer).

        Private helper - consumers are register and renew.
        Inputs: head. Output: torch.optim.AdamW. Side effects: none.
        Exceptions: ValueError if head has no trainable parameter.
        """
        parameters = [p for p in head.parameters() if p.requires_grad]
        if not parameters:
            raise ValueError(f"head {type(head).__name__} has no trainable parameter")
        return torch.optim.AdamW(parameters, lr=self._learning_rate, fused=True)


def _parameter_ids(optimizer: torch.optim.Optimizer) -> set[int]:
    """The identities of optimizer's parameters.

    Private helper - single consumer is HeadOptimizers.renew.
    Inputs: optimizer. Output: set of id(). Side effects: none.
    Exceptions: none.
    """
    return {id(p) for group in optimizer.param_groups for p in group["params"]}
