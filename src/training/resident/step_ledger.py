"""StepLedger: one phase's per-dojo step accounting, kept on the device so
a step never reads a device value.

Per dojo: the log window's loss and normalized-loss sums and step counts,
and its steps' fill (cards, slots, topped-up examples and refused
expansions, from each planned step's StepFill: host values the training
thread already holds, summed on the host);
failure counters, consecutive (reset by a good step, +1 by a failed one)
with the round's peak, and the phase's total; a run-wide consecutive
counter with its round peak. A failed step is a non-finite one (decided
on the device) or one that raised (recorded as a device add). Nothing is
read until log_window (every log_every steps) or round_faults (round
end), one synchronizing copy each.

Quarantine is decided at round end, so a dojo past a per-dojo limit
stays in the round's schedule. Its later steps count as if it were
already out, as the object trainer would have taken it out: they neither
advance nor end the run-wide failure run, so one broken dojo cannot make
the run give up where the object trainer would quarantine it and go on.
"""

from typing import Mapping, NamedTuple, Sequence

import torch

from src.training.plan import FaultPolicy
from src.utils.step_planning.step_planner import StepFill


class LogWindow(NamedTuple):
    """The steps since the last log line, per dojo that stepped.

    mean_loss, mean_normalized: over the window's good steps.
    steps: steps taken (good and failed). failed: failed steps.
    fills: the planned steps' fill, per dojo with a planned step this
        window (a step that raised before its bay was taken has none).
    """

    mean_loss: Mapping[str, float]
    mean_normalized: Mapping[str, float]
    steps: Mapping[str, int]
    failed: Mapping[str, int]
    fills: Mapping[str, "WindowFill"]


class WindowFill(NamedTuple):
    """One dojo's planned steps in a log window: steps (planned steps
    counted); per step, mean_cards (kept card rows), mean_slots (real
    slots, weight > 0) and mean_slots_left (P_max less the slots laid
    out: what shows a tight P_max); summed, topped_up (examples the
    top-up pass added), expansions_refused, examples (kept: what the
    cursor moved by) and served (examples served from other dojos'
    cards, one lesson each; a served-only dojo has steps 0 and means
    0)."""

    steps: int
    mean_cards: float
    mean_slots: float
    mean_slots_left: float
    topped_up: int
    expansions_refused: int
    examples: int = 0
    served: int = 0


class RoundFaults(NamedTuple):
    """A round's failure counters, read at round end.

    peak_consecutive: per dojo, its longest failure run this round
        (counting a run carried over from the round before).
    phase_total: per dojo, its failed steps this phase.
    run_peak_consecutive: the longest run of failed steps across dojos.
    """

    peak_consecutive: Mapping[str, int]
    phase_total: Mapping[str, int]
    run_peak_consecutive: int


class FaultVerdict(NamedTuple):
    """What a round's faults decide: every dojo past a per-dojo limit
    (quarantined for the rest of the phase; already quarantined ones
    included), and whether the run gives up."""

    quarantined: frozenset[str]
    gave_up: bool


class StepLedger:
    """Device counters for one phase's dojos."""

    def __init__(
        self, dojo_names: Sequence[str], policy: FaultPolicy, device: torch.device
    ) -> None:
        """Inputs: dojo_names (the phase's, unique), policy (its per-dojo
            limits mark a dojo out of the run-wide count), device.
        Output: none (constructor). Side effects: allocates small device
            tensors. Exceptions: ValueError for a repeated name.

        Example:
            >>> ledger = StepLedger(phase.dojo_names, plan.faults, device)
        """
        if len(set(dojo_names)) != len(dojo_names):
            raise ValueError(f"repeated dojo names in {list(dojo_names)}")
        self._policy = policy
        self._names = tuple(dojo_names)
        self._index = {name: index for index, name in enumerate(dojo_names)}
        count = len(dojo_names)

        # The log window: sums over good steps; steps taken are host counts
        self._loss_sum = torch.zeros(count, device=device)
        self._normalized_sum = torch.zeros(count, device=device)
        self._good = torch.zeros(count, dtype=torch.int64, device=device)
        self._failed = torch.zeros(count, dtype=torch.int64, device=device)
        self._steps = [0] * count
        self._fills = [_FillSums() for _ in range(count)]

        # Failure runs: per dojo and run-wide, each with its round peak
        self._consecutive = torch.zeros(count, dtype=torch.int64, device=device)
        self._round_peak = torch.zeros(count, dtype=torch.int64, device=device)
        self._phase_total = torch.zeros(count, dtype=torch.int64, device=device)
        self._run_consecutive = torch.zeros((), dtype=torch.int64, device=device)
        self._run_round_peak = torch.zeros((), dtype=torch.int64, device=device)
        # Dojos past a per-dojo limit this phase (latched)
        self._over_limit = torch.zeros(count, dtype=torch.bool, device=device)
        self._raised = torch.ones((), dtype=torch.bool, device=device)

    def record_step(
        self,
        dojo: str,
        loss: torch.Tensor,
        normalized: torch.Tensor,
        failed: torch.Tensor,
    ) -> None:
        """Count one step of dojo: its losses when good, a failure when
        failed (device ops only, no read). A failed step's losses are left
        out with torch.where, not a 0/1 mask: NaN * 0 is NaN.

        Inputs: dojo, loss and normalized (scalars), failed (bool scalar),
            all on the ledger's device.
        Output: none. Side effects: updates counters.
        Exceptions: KeyError for an unknown dojo.

        Example:
            >>> ledger.record_step("decks.mtg", value, value / baseline, ~finite)
        """
        index = self._index[dojo]
        good = ~failed
        zero = torch.zeros((), dtype=self._loss_sum.dtype, device=self._loss_sum.device)
        self._loss_sum[index] += torch.where(good, loss.detach().float(), zero)
        self._normalized_sum[index] += torch.where(
            good, normalized.detach().float(), zero
        )
        self._good[index] += good.long()
        self._steps[index] += 1
        self._count_failure(index, failed)

    def record_fill(self, dojo: str, fill: StepFill) -> None:
        """Count one planned step's fill for dojo (host sums, no device
        work).

        Inputs: dojo, fill (the step's PlannedStep.fill).
        Output: none. Side effects: updates the window's fill sums.
        Exceptions: KeyError for an unknown dojo.

        Example:
            >>> ledger.record_fill("decks.mtg", taken.planned.fill)
        """
        self._fills[self._index[dojo]].add(fill)

    def record_served(self, dojo: str, examples: int) -> None:
        """Count examples served to dojo from a step's cards (host sums,
        no device work).

        Inputs: dojo, examples (>= 0).
        Output: none. Side effects: updates the window's served sum.
        Exceptions: KeyError for an unknown dojo.

        Example:
            >>> ledger.record_served("decks.mtg", 12)
        """
        self._fills[self._index[dojo]].served += examples

    def record_exception(self, dojo: str) -> None:
        """Count one failed step of dojo that raised (a device add).

        Inputs: dojo. Output: none. Side effects: updates counters.
        Exceptions: KeyError for an unknown dojo.

        Example:
            >>> ledger.record_exception("decks.mtg")
        """
        index = self._index[dojo]
        self._steps[index] += 1
        self._count_failure(index, self._raised)

    def _count_failure(self, index: int, failed: torch.Tensor) -> None:
        """Advance the failure runs by one step of dojo index: +1 on a
        failure, back to 0 on a good step; peaks and totals follow. A dojo
        already past a per-dojo limit leaves the run-wide run as it is.

        Private helper - consumers are record_step and record_exception.
        Inputs: index, failed (bool scalar). Output: none.
        Side effects: updates counters (device ops only).
        Exceptions: none.
        """
        failure = failed.long()
        self._failed[index] += failure
        self._phase_total[index] += failure
        self._consecutive[index] = (self._consecutive[index] + 1) * failure
        self._round_peak[index] = torch.maximum(
            self._round_peak[index], self._consecutive[index]
        )
        # A dojo already past a limit counts as out of the schedule
        over = self._over_limit[index]
        self._run_consecutive = torch.where(
            over, self._run_consecutive, (self._run_consecutive + 1) * failure
        )
        self._run_round_peak = torch.maximum(
            self._run_round_peak, self._run_consecutive
        )
        self._over_limit[index] = over | (
            (self._consecutive[index] >= self._policy.max_consecutive_dojo_failures)
            | (self._phase_total[index] >= self._policy.max_total_dojo_failures)
        )

    def log_window(self) -> LogWindow:
        """Read and reset the log window's sums (one synchronizing copy).

        Inputs: none. Output: LogWindow.
        Side effects: waits for the device; zeroes the window sums.
        Exceptions: none.

        Example:
            >>> window = ledger.log_window()
        """
        # One read of every window counter
        stacked = torch.stack(
            [
                self._loss_sum,
                self._normalized_sum,
                self._good.float(),
                self._failed.float(),
            ]
        ).cpu()
        loss_sum, normalized_sum, good, failed = stacked.tolist()
        steps = self._steps

        # Report the dojos that stepped; a window of failures has no mean
        mean_loss: dict[str, float] = {}
        mean_normalized: dict[str, float] = {}
        stepped: dict[str, int] = {}
        failed_by_dojo: dict[str, int] = {}
        for index, name in enumerate(self._names):
            if steps[index] == 0:
                continue
            stepped[name] = steps[index]
            failed_by_dojo[name] = int(failed[index])
            if good[index] > 0:
                mean_loss[name] = loss_sum[index] / good[index]
                mean_normalized[name] = normalized_sum[index] / good[index]

        # The planned steps' fill, per dojo that had one
        fills = {
            name: sums.window_fill()
            for name, sums in zip(self._names, self._fills)
            if sums.steps > 0 or sums.served > 0
        }

        # A new window
        for tensor in (self._loss_sum, self._normalized_sum, self._good, self._failed):
            tensor.zero_()
        self._steps = [0] * len(self._names)
        self._fills = [_FillSums() for _ in self._names]
        return LogWindow(mean_loss, mean_normalized, stepped, failed_by_dojo, fills)

    def round_faults(self) -> RoundFaults:
        """Read the failure counters and reset the round peaks to the
        current runs (one synchronizing copy).

        Inputs: none. Output: RoundFaults.
        Side effects: waits for the device; resets the round peaks.
        Exceptions: none.

        Example:
            >>> faults = ledger.round_faults()
        """
        stacked = torch.cat(
            [self._round_peak, self._phase_total, self._run_round_peak.reshape(1)]
        ).tolist()
        count = len(self._names)
        peaks, totals = stacked[:count], stacked[count : 2 * count]

        # The next round's peaks start from the runs still going
        self._round_peak.copy_(self._consecutive)
        self._run_round_peak = self._run_consecutive.clone()
        return RoundFaults(
            dict(zip(self._names, peaks)), dict(zip(self._names, totals)), stacked[-1]
        )


class _FillSums:
    """One dojo's fill sums over a log window (mutable host counters)."""

    def __init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: none."""
        self.steps = 0
        self.cards = 0
        self.slots = 0
        self.slots_left = 0
        self.topped_up = 0
        self.expansions_refused = 0
        self.examples = 0
        self.served = 0

    def add(self, fill: StepFill) -> None:
        """Count one planned step's fill.

        Private helper - single caller is StepLedger.record_fill.
        Inputs: fill. Output: none. Side effects: updates the sums.
        Exceptions: none.
        """
        self.steps += 1
        self.cards += fill.cards
        self.slots += fill.slots
        self.slots_left += fill.slots_left
        self.topped_up += fill.examples_topped_up
        self.expansions_refused += fill.expansions_refused
        self.examples += fill.examples_kept

    def window_fill(self) -> WindowFill:
        """The sums as a WindowFill (means over steps, 0 when no step was
        planned: a served-only dojo).

        Private helper - single caller is StepLedger.log_window.
        Inputs: none. Output: WindowFill. Side effects: none.
        Exceptions: none.
        """
        steps = max(self.steps, 1)
        return WindowFill(
            self.steps,
            self.cards / steps,
            self.slots / steps,
            self.slots_left / steps,
            self.topped_up,
            self.expansions_refused,
            self.examples,
            self.served,
        )


def fault_verdict(faults: RoundFaults, policy: FaultPolicy) -> FaultVerdict:
    """The object trainer's limits over a round's counters: a dojo is
    quarantined when its peak consecutive failures reach
    max_consecutive_dojo_failures or its phase total reaches
    max_total_dojo_failures; the run gives up when the run-wide peak
    reaches max_consecutive_failures.

    Inputs: faults, policy. Output: FaultVerdict.
    Side effects: none. Exceptions: none.

    Example:
        >>> fault_verdict(ledger.round_faults(), plan.faults).gave_up
        False
    """
    quarantined = frozenset(
        name
        for name, peak in faults.peak_consecutive.items()
        if peak >= policy.max_consecutive_dojo_failures
        or faults.phase_total[name] >= policy.max_total_dojo_failures
    )
    gave_up = faults.run_peak_consecutive >= policy.max_consecutive_failures
    return FaultVerdict(quarantined, gave_up)
