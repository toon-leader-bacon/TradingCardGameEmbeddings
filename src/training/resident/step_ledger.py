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

A step of several dojos (a mixed step) is counted in one call,
record_steps, as a fixed number of vector ops over its dojos (a
RowIndex, built once per dojo order and cached), not a few ops per
dojo; the dojos are counted in name order, as one record_step each
would count them.

Quarantine is decided at round end, so a dojo past a per-dojo limit
stays in the round's schedule. Its later steps count as if it were
already out, as the object trainer would have taken it out: they neither
advance nor end the run-wide failure run, so one broken dojo cannot make
the run give up where the object trainer would quarantine it and go on.
"""

from typing import Collection, Mapping, NamedTuple, Sequence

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


class RowIndex(NamedTuple):
    """Where a caller's per-dojo vectors meet the ledger: positions
    (int64 [m], into the caller's vectors) and rows (int64 [m], the
    ledger's index of each), both on the ledger's device, in the order
    the dojos are counted (by name). Names the ledger does not hold are
    left out. Built by StepLedger.row_index."""

    positions: torch.Tensor
    rows: torch.Tensor


class LedgerCounters(NamedTuple):
    """A ledger's counters that outlive a round (for a resume), per dojo
    in the ledger's order: consecutive failures, the phase's total
    failures and whether a per-dojo limit was passed this phase; and the
    run-wide run of failed steps."""

    consecutive: tuple[int, ...]
    phase_total: tuple[int, ...]
    over_limit: tuple[bool, ...]
    run_consecutive: int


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

        # One-dojo steps: each dojo's RowIndex, and the vectors they count
        self._device = device
        self._singles = [
            RowIndex(
                torch.zeros(1, dtype=torch.int64, device=device),
                torch.full((1,), index, dtype=torch.int64, device=device),
            )
            for index in range(count)
        ]
        self._indexes: dict[tuple[str, ...], RowIndex] = {}
        self._one = torch.ones(1, dtype=torch.bool, device=device)
        self._zero_loss = torch.zeros(1, device=device)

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
        self.record_steps(
            self._singles[self._index[dojo]],
            (dojo,),
            loss.reshape(1),
            normalized.reshape(1),
            self._one,
            failed.reshape(1),
        )

    def row_index(self, dojos: Sequence[str]) -> RowIndex:
        """The RowIndex of a caller's per-dojo vectors named dojos (built
        once per distinct dojos, then cached: no copy after the first).

        Inputs: dojos (the vectors' names, in their order; unique).
        Output: RowIndex (the held names, by name).
        Side effects: the first call per dojos copies two small index
            tensors to the device. Exceptions: ValueError for a repeated
            name.

        Example:
            >>> index = ledger.row_index(tallies.dojos)
        """
        key = tuple(dojos)
        result = self._indexes.get(key)
        if result is not None:
            return result
        if len(set(key)) != len(key):
            raise ValueError(f"repeated dojo names in {list(key)}")

        # The held names, in counting order (by name)
        held = sorted(
            (name, position) for position, name in enumerate(key) if name in self._index
        )
        result = RowIndex(
            torch.tensor([p for _, p in held], dtype=torch.int64, device=self._device),
            torch.tensor(
                [self._index[n] for n, _ in held],
                dtype=torch.int64,
                device=self._device,
            ),
        )
        self._indexes[key] = result
        return result

    def record_steps(
        self,
        index: RowIndex,
        stepped: Collection[str],
        loss: torch.Tensor,
        normalized: torch.Tensor,
        counted: torch.Tensor,
        failed: torch.Tensor,
    ) -> None:
        """Count one step of several dojos: each counted dojo's losses
        when good, a failure when failed, in index's order, as one
        record_step per counted dojo would (device ops only, a fixed
        number of them, no read).

        Inputs: index (a RowIndex over the vectors), stepped (the names
            of the counted dojos: their host step counts), loss and
            normalized (float [n]), counted and failed (bool [n]), all on
            the ledger's device, in the caller's order.
        Output: none. Side effects: updates counters.
        Exceptions: KeyError for a stepped name the ledger does not hold.

        Example:
            >>> ledger.record_steps(ledger.row_index(t.dojos), lessons,
            ...                     t.values, t.normalized, t.counted, blamed)
        """
        for name in stepped:
            self._steps[self._index[name]] += 1
        if index.rows.numel() == 0:
            return
        rows = index.rows
        counted = counted[index.positions]
        failure = (counted & failed[index.positions]).long()
        good = counted & ~failed[index.positions]

        # The log window's sums over good steps (NaN * 0 is NaN: where, not a mask)
        self._loss_sum.index_add_(
            0, rows, torch.where(good, loss[index.positions].detach().float(), 0.0)
        )
        self._normalized_sum.index_add_(
            0,
            rows,
            torch.where(good, normalized[index.positions].detach().float(), 0.0),
        )
        self._good.index_add_(0, rows, good.long())
        self._failed.index_add_(0, rows, failure)
        self._phase_total.index_add_(0, rows, failure)

        # Each counted dojo's run: +1 on a failure, back to 0 on a good step
        runs = self._consecutive[rows]
        runs = torch.where(counted, (runs + 1) * failure, runs)
        self._consecutive[rows] = runs
        self._round_peak[rows] = torch.maximum(self._round_peak[rows], runs)

        # The run-wide run, as the dojos one at a time would leave it; a
        # dojo already past a limit counts as out of the schedule
        over = self._over_limit[rows]
        self._count_run_wide(counted & ~over, failure.bool())
        self._over_limit[rows] = over | (
            counted
            & (
                (runs >= self._policy.max_consecutive_dojo_failures)
                | (self._phase_total[rows] >= self._policy.max_total_dojo_failures)
            )
        )

    def _count_run_wide(self, taking_part: torch.Tensor, failed: torch.Tensor) -> None:
        """Advance the run-wide failure run over one step's dojos, in
        order, as one dojo at a time would: each taking part adds 1 on a
        failure or ends the run on a good step; the round peak follows
        every value the run takes.

        Private helper - single caller is record_steps.
        Inputs: taking_part, failed (bool [m], counting order).
        Output: none. Side effects: the run-wide counters (device ops,
            a fixed number). Exceptions: none.
        """
        # After each dojo: failures since the last good one, or since the
        # step began on top of the run so far when none was good yet
        failures = torch.cumsum((taking_part & failed).long(), 0)
        positions = torch.arange(failures.numel(), device=failures.device)
        good_at = torch.where(taking_part & ~failed, positions, -1)
        last_good = torch.cummax(good_at, 0).values
        before = torch.where(
            last_good >= 0, failures.gather(0, last_good.clamp(min=0)), 0
        )
        runs = torch.where(
            last_good >= 0, failures - before, self._run_consecutive + failures
        )
        self._run_round_peak = torch.maximum(self._run_round_peak, runs.max())
        self._run_consecutive = runs[-1]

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
        self.record_steps(
            self._singles[self._index[dojo]],
            (dojo,),
            self._zero_loss,
            self._zero_loss,
            self._one,
            self._one,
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

    def counters(self) -> LedgerCounters:
        """The counters that outlive a round (one synchronizing copy).

        Inputs: none. Output: LedgerCounters. Side effects: waits for the
        device. Exceptions: none.

        Example:
            >>> saved = ledger.counters()
        """
        return LedgerCounters(
            tuple(self._consecutive.tolist()),
            tuple(self._phase_total.tolist()),
            tuple(self._over_limit.tolist()),
            int(self._run_consecutive.item()),
        )

    def restore_counters(self, counters: LedgerCounters) -> None:
        """Put back counters() of a ledger over the same dojos; the round
        peaks start from the restored runs (as after round_faults).

        Inputs: counters. Output: none. Side effects: writes the counters.
        Exceptions: ValueError for another dojo count.

        Example:
            >>> ledger.restore_counters(saved)
        """
        count = len(self._names)
        lengths = {
            len(counters.consecutive),
            len(counters.phase_total),
            len(counters.over_limit),
        }
        if lengths != {count}:
            raise ValueError(f"counters of another ledger (not {count} dojos)")
        device = self._device
        self._consecutive.copy_(torch.tensor(counters.consecutive, device=device))
        self._phase_total.copy_(torch.tensor(counters.phase_total, device=device))
        self._over_limit.copy_(torch.tensor(counters.over_limit, device=device))
        self._run_consecutive = torch.tensor(
            counters.run_consecutive, dtype=torch.int64, device=device
        )
        self._round_peak.copy_(self._consecutive)
        self._run_round_peak = self._run_consecutive.clone()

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
