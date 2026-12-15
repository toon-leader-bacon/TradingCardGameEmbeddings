"""PhaseFaults: ResidentTrainer's failed steps and quarantine (private to it).

A step that raises counts as one of its dojo's failures: it is logged and
its gradients and memory freed, and training goes on. At round end the
ledger's fault counters are read once against the plan's FaultPolicy:
dojos past the limits are quarantined for the rest of the phase, and the
run may give up.
"""

import gc
import logging

import torch

from src.training.plan import FaultPolicy, Phase
from src.training.resident.resident_step import StepOptimizers, clear_gradients
from src.training.resident.step_ledger import StepLedger, fault_verdict

logger = logging.getLogger(__name__)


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

    def record_failure(
        self, name: str, failure: Exception, optimizers: StepOptimizers
    ) -> None:
        """Count a raising step as dojo name's failure, log it, and free
        its gradients and memory. Call outside the except block: inside it
        the traceback still pins the failed step's tensors.

        Inputs: name (the step's dojo), failure, optimizers (the phase's).
        Output: none.
        Side effects: ledger; gradients cleared; gc and the device cache.
        Exceptions: none (a failed cleanup is logged).

        Example:
            >>> faults.record_failure("deck_pairs", error, state.optimizers)
        """
        self.ledger.record_exception(name)
        logger.warning(
            "[%s] step on %r failed: %s",
            self._phase.name,
            name,
            failure,
            exc_info=failure,
        )
        del failure
        try:
            clear_gradients(optimizers, self._phase.dojo_names)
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
