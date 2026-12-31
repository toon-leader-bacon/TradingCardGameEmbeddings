"""PhaseFaults: ResidentTrainer's failed steps and quarantine (private to it).

A step that raises counts as one of its dojo's failures: it is logged and
its gradients and memory freed, and training goes on. At round end the
ledger's fault counters are read once against the plan's FaultPolicy:
dojos past the limits are quarantined for the rest of the phase, and the
run may give up.
"""

import gc
import logging
from typing import Callable, NamedTuple, Sequence

import torch

from src.training.plan import FaultPolicy, Phase
from src.training.resident.step_ledger import (
    LedgerCounters,
    StepLedger,
    fault_verdict,
)

logger = logging.getLogger(__name__)


class FaultState(NamedTuple):
    """A phase's faults at a round's end: the quarantined dojos and the
    ledger's lasting counters."""

    quarantined: frozenset[str]
    counters: LedgerCounters


class PhaseFaults:
    """One phase's device counters (the ledger) and its quarantined dojos."""

    def __init__(self, phase: Phase, policy: FaultPolicy, device: torch.device):
        """Inputs: phase (its name and dojos), policy (the plan's fault
        limits), device (the ledger's counters live there).
        Side effects: allocates the ledger's counters. Exceptions: none.

        Example:
            >>> faults = PhaseFaults(phase, plan.faults, torch.device("cuda"))
        """
        self._phase = phase
        self._policy = policy
        self._quarantined: set[str] = set()
        self.ledger = StepLedger(phase.dojo_names, policy, device)

    @property
    def quarantined(self) -> frozenset[str]:
        """The dojos out of the diet for the rest of the phase."""
        return frozenset(self._quarantined)

    def state(self) -> FaultState:
        """What outlives the round (for a resume): the quarantined dojos and
        the ledger's lasting counters.

        Inputs: none. Output: FaultState. Side effects: one device read.
        Exceptions: none.

        Example:
            >>> saved = faults.state()
        """
        return FaultState(self.quarantined, self.ledger.counters())

    def restore(self, state: FaultState) -> None:
        """Put back a state() of this phase.

        Inputs: state. Output: none.
        Side effects: the quarantined set; the ledger's counters.
        Exceptions: ValueError for a quarantined name outside the phase or
            counters of another ledger.

        Example:
            >>> faults.restore(saved.faults)
        """
        outside = sorted(state.quarantined - set(self._phase.dojo_names))
        if outside:
            raise ValueError(f"{outside} are not dojos of {self._phase.name!r}")
        self.ledger.restore_counters(state.counters)
        self._quarantined = set(state.quarantined)

    def record_failure(
        self,
        names: Sequence[str],
        failure: Exception,
        clear_gradients: Callable[[], None],
    ) -> None:
        """Count a raising step as a failure of each of names (the step's
        order: one dojo, or a mixed step's active dojos), log it once, and
        free its gradients and memory once. Call outside the except block:
        inside it the traceback still pins the failed step's tensors.

        Inputs: names (non-empty), failure, clear_gradients (the
            engine's: drops the step's gradients).
        Output: none.
        Side effects: ledger; gradients cleared; gc and the device cache.
        Exceptions: none (a failed cleanup is logged).

        Example:
            >>> faults.record_failure(["deck_pairs"], error, engine.clear_gradients)
        """
        for name in names:
            self.ledger.record_exception(name)
        logger.warning(
            "[%s] step on %s failed: %s",
            self._phase.name,
            repr(names[0]) if len(names) == 1 else f"{len(names)} dojos",
            failure,
            exc_info=failure,
        )
        del failure
        try:
            clear_gradients()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.error("cleanup after a failed step also failed", exc_info=True)

    def judge_round(self) -> bool:
        """Read the round's fault counters, quarantine dojos past the
        limits (logged), and say whether the run gives up.

        Inputs: none. Output: bool (True: stop the run).
        Side effects: one device read; updates quarantined; logs.
        Exceptions: none.

        Example:
            >>> if faults.judge_round():
            ...     return  # too many failures
        """
        verdict = fault_verdict(self.ledger.round_faults(), self._policy)
        newly = verdict.quarantined - self._quarantined
        if newly:
            logger.warning(
                "[%s] quarantined for the rest of the phase: %s",
                self._phase.name,
                sorted(newly),
            )
        self._quarantined |= verdict.quarantined
        return verdict.gave_up

    def all_quarantined(self) -> bool:
        """Whether every dojo of the phase is quarantined.

        Inputs: none. Output: bool. Side effects: none. Exceptions: none.
        """
        return self._quarantined.issuperset(self._phase.dojo_names)
