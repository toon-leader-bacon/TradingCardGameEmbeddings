"""Tests for StepLedger (device counters, read only by log_window and
round_faults) and fault_verdict."""

import pytest
import torch

from src.training.plan import FaultPolicy
from src.training.resident.step_ledger import (
    RoundFaults,
    StepLedger,
    WindowFill,
    fault_verdict,
)
from src.utils.step_planning.step_planner import StepFill

CPU = torch.device("cpu")
GOOD = torch.tensor(False)
POLICY = FaultPolicy()
FAILED = torch.tensor(True)


def _step(ledger: StepLedger, dojo: str, loss: float, failed: torch.Tensor) -> None:
    ledger.record_step(dojo, torch.tensor(loss), torch.tensor(loss / 2), failed)


class TestLogWindow:
    def test_means_cover_the_good_steps_only(self) -> None:
        ledger = StepLedger(("a", "b"), POLICY, CPU)
        _step(ledger, "a", 1.0, GOOD)
        _step(ledger, "a", 3.0, GOOD)
        _step(ledger, "a", float("nan"), FAILED)

        window = ledger.log_window()

        assert window.mean_loss == {"a": 2.0}
        assert window.mean_normalized == {"a": 1.0}
        assert window.steps == {"a": 3}
        assert window.failed == {"a": 1}

    def test_a_window_of_failures_has_steps_but_no_mean(self) -> None:
        ledger = StepLedger(("a",), POLICY, CPU)
        ledger.record_exception("a")

        window = ledger.log_window()

        assert window.steps == {"a": 1} and window.failed == {"a": 1}
        assert window.mean_loss == {}

    def test_reading_starts_a_new_window(self) -> None:
        ledger = StepLedger(("a",), POLICY, CPU)
        _step(ledger, "a", 1.0, GOOD)
        ledger.log_window()
        _step(ledger, "a", 5.0, GOOD)

        assert ledger.log_window().mean_loss == {"a": 5.0}

    def test_repeated_names_are_refused(self) -> None:
        with pytest.raises(ValueError, match="repeated"):
            StepLedger(("a", "a"), POLICY, CPU)


def _fill(cards: int, slots: int, left: int, topped: int, refused: int) -> StepFill:
    return StepFill(
        examples_kept=cards,
        examples_peeked=cards,
        examples_topped_up=topped,
        cards=cards,
        slots=slots,
        slots_left=left,
        expansions_refused=refused,
    )


class TestWindowFill:
    def test_means_per_step_and_sums_of_the_counts(self) -> None:
        ledger = StepLedger(("a", "b"), POLICY, CPU)
        ledger.record_fill("a", _fill(4, 10, 6, 1, 0))
        ledger.record_fill("a", _fill(6, 20, 2, 0, 3))

        window = ledger.log_window()

        assert window.fills == {"a": WindowFill(2, 5.0, 15.0, 4.0, 1, 3, 10, 0)}

    def test_served_examples_are_counted_beside_the_kept(self) -> None:
        ledger = StepLedger(("a", "b"), POLICY, CPU)
        ledger.record_fill("a", _fill(4, 10, 6, 0, 0))
        ledger.record_served("a", 3)
        ledger.record_served("b", 5)  # served only: no planned step

        fills = ledger.log_window().fills

        assert (fills["a"].examples, fills["a"].served) == (4, 3)
        assert fills["b"] == WindowFill(0, 0.0, 0.0, 0.0, 0, 0, 0, 5)

    def test_a_fill_is_counted_beside_a_step_that_raised(self) -> None:
        ledger = StepLedger(("a",), POLICY, CPU)
        ledger.record_fill("a", _fill(1, 1, 0, 0, 0))
        ledger.record_exception("a")

        window = ledger.log_window()

        assert window.fills["a"].steps == 1 and window.failed == {"a": 1}

    def test_reading_starts_a_new_fill_window(self) -> None:
        ledger = StepLedger(("a",), POLICY, CPU)
        ledger.record_fill("a", _fill(1, 1, 0, 0, 0))
        ledger.log_window()

        assert ledger.log_window().fills == {}

    def test_an_unknown_dojo_is_refused(self) -> None:
        ledger = StepLedger(("a",), POLICY, CPU)

        with pytest.raises(KeyError):
            ledger.record_fill("z", _fill(1, 1, 0, 0, 0))


class TestRoundFaults:
    def test_a_good_step_ends_a_failure_run(self) -> None:
        ledger = StepLedger(("a", "b"), POLICY, CPU)
        for failed in (FAILED, FAILED, GOOD, FAILED):
            _step(ledger, "a", 1.0, failed)

        faults = ledger.round_faults()

        assert faults.peak_consecutive == {"a": 2, "b": 0}
        assert faults.phase_total == {"a": 3, "b": 0}
        assert faults.run_peak_consecutive == 2

    def test_any_dojo_good_step_ends_the_run_wide_failure_run(self) -> None:
        ledger = StepLedger(("a", "b"), POLICY, CPU)
        ledger.record_exception("a")
        _step(ledger, "b", 1.0, GOOD)
        ledger.record_exception("a")

        assert ledger.round_faults().run_peak_consecutive == 1

    def test_a_run_carries_into_the_next_round_peak(self) -> None:
        ledger = StepLedger(("a",), POLICY, CPU)
        _step(ledger, "a", 1.0, FAILED)
        _step(ledger, "a", 1.0, FAILED)
        ledger.round_faults()
        _step(ledger, "a", 1.0, FAILED)

        faults = ledger.round_faults()

        assert faults.peak_consecutive == {"a": 3}
        assert faults.phase_total == {"a": 3}

    def test_a_dojo_past_its_limit_leaves_the_run_wide_count(self) -> None:
        policy = FaultPolicy(
            max_consecutive_dojo_failures=2,
            max_consecutive_failures=3,
            max_total_dojo_failures=100,
        )
        ledger = StepLedger(("broken", "fine"), policy, CPU)

        # The broken dojo keeps failing all round; the quarantine comes at its end
        for _ in range(10):
            ledger.record_exception("broken")
        _step(ledger, "fine", 1.0, GOOD)
        ledger.record_exception("broken")

        faults = ledger.round_faults()
        verdict = fault_verdict(faults, policy)
        assert faults.run_peak_consecutive == 2
        assert verdict.quarantined == frozenset({"broken"})
        assert not verdict.gave_up


class TestFaultVerdict:
    POLICY = FaultPolicy(
        max_consecutive_dojo_failures=2,
        max_consecutive_failures=3,
        max_total_dojo_failures=4,
    )

    def test_limits_are_reached_at_equality(self) -> None:
        faults = RoundFaults({"a": 2, "b": 1, "c": 0}, {"a": 2, "b": 4, "c": 1}, 3)

        verdict = fault_verdict(faults, self.POLICY)

        assert verdict.quarantined == frozenset({"a", "b"})
        assert verdict.gave_up

    def test_below_every_limit_nothing_happens(self) -> None:
        verdict = fault_verdict(RoundFaults({"a": 1}, {"a": 3}, 2), self.POLICY)

        assert verdict.quarantined == frozenset() and not verdict.gave_up


class _Reference:
    """The ledger's counting one dojo at a time, in plain Python: the
    semantics record_steps must reproduce."""

    def __init__(self, names: tuple[str, ...], policy: FaultPolicy) -> None:
        self.policy = policy
        self.consecutive = dict.fromkeys(names, 0)
        self.peak = dict.fromkeys(names, 0)
        self.total = dict.fromkeys(names, 0)
        self.over = dict.fromkeys(names, False)
        self.run = 0
        self.run_peak = 0
        self.loss = dict.fromkeys(names, 0.0)
        self.good = dict.fromkeys(names, 0)

    def step(self, dojo: str, loss: float, failed: bool) -> None:
        if not failed:
            self.loss[dojo] += loss
            self.good[dojo] += 1
        self.total[dojo] += int(failed)
        self.consecutive[dojo] = (self.consecutive[dojo] + 1) * int(failed)
        self.peak[dojo] = max(self.peak[dojo], self.consecutive[dojo])
        if not self.over[dojo]:
            self.run = (self.run + 1) * int(failed)
        self.run_peak = max(self.run_peak, self.run)
        self.over[dojo] = self.over[dojo] or (
            self.consecutive[dojo] >= self.policy.max_consecutive_dojo_failures
            or self.total[dojo] >= self.policy.max_total_dojo_failures
        )


class TestRecordSteps:
    NAMES = ("d", "b", "e", "a", "c")
    POLICY = FaultPolicy(
        max_consecutive_dojo_failures=3,
        max_consecutive_failures=50,
        max_total_dojo_failures=5,
    )

    def _random_steps(self, seed: int) -> list[list[tuple[str, float, bool, bool]]]:
        """Steps of (name, loss, counted, failed) per caller row, in NAMES order."""
        generator = torch.Generator().manual_seed(seed)
        result = []
        for _ in range(40):
            draws = torch.rand(len(self.NAMES), 3, generator=generator).tolist()
            result.append(
                [
                    (name, round(loss * 4, 3), counted < 0.6, failed < 0.45)
                    for name, (loss, counted, failed) in zip(self.NAMES, draws)
                ]
            )
        return result

    def _check(self, ledger: StepLedger, reference: _Reference) -> None:
        window = ledger.log_window()
        for name in self.NAMES:
            if reference.good[name]:
                assert window.mean_loss[name] == pytest.approx(
                    reference.loss[name] / reference.good[name]
                )
            else:
                assert name not in window.mean_loss
        faults = ledger.round_faults()
        assert faults.peak_consecutive == reference.peak
        assert faults.phase_total == reference.total
        assert faults.run_peak_consecutive == reference.run_peak
        reference.peak = dict(reference.consecutive)
        reference.run_peak = reference.run
        reference.loss = dict.fromkeys(self.NAMES, 0.0)
        reference.good = dict.fromkeys(self.NAMES, 0)

    @pytest.mark.parametrize("seed", range(6))
    def test_many_dojos_at_once_count_as_one_at_a_time_by_name(self, seed: int) -> None:
        ledger = StepLedger(self.NAMES, self.POLICY, CPU)
        reference = _Reference(self.NAMES, self.POLICY)
        index = ledger.row_index(self.NAMES)

        for number, step in enumerate(self._random_steps(seed)):
            ledger.record_steps(
                index,
                [name for name, _, counted, _ in step if counted],
                torch.tensor([loss for _, loss, _, _ in step]),
                torch.tensor([loss / 2 for _, loss, _, _ in step]),
                torch.tensor([counted for _, _, counted, _ in step]),
                torch.tensor([failed for _, _, _, failed in step]),
            )
            for name, loss, counted, failed in sorted(step):
                if counted:
                    reference.step(name, loss, failed)
            if number % 13 == 12:
                self._check(ledger, reference)
        self._check(ledger, reference)

    @pytest.mark.parametrize("seed", range(3))
    def test_one_dojo_steps_match_the_reference(self, seed: int) -> None:
        ledger = StepLedger(self.NAMES, self.POLICY, CPU)
        reference = _Reference(self.NAMES, self.POLICY)

        for step in self._random_steps(seed):
            for name, loss, counted, failed in step:
                if counted:
                    _step(ledger, name, loss, torch.tensor(failed))
                    reference.step(name, loss, failed)
        self._check(ledger, reference)

    def test_steps_are_counted_on_the_host_for_the_stepped_names(self) -> None:
        ledger = StepLedger(("a", "b"), POLICY, CPU)
        ledger.record_steps(
            ledger.row_index(("b", "a")),
            ["a"],
            torch.tensor([5.0, 1.0]),
            torch.tensor([2.5, 0.5]),
            torch.tensor([False, True]),
            torch.tensor([False, False]),
        )

        window = ledger.log_window()

        assert window.steps == {"a": 1}
        assert window.mean_loss == {"a": 1.0}

    def test_unknown_rows_and_a_failed_nan_are_left_out(self) -> None:
        ledger = StepLedger(("a", "b"), POLICY, CPU)
        ledger.record_steps(
            ledger.row_index(("z", "a", "b")),
            ["a", "b"],
            torch.tensor([7.0, float("nan"), 2.0]),
            torch.tensor([3.5, float("nan"), 1.0]),
            torch.tensor([True, True, True]),
            torch.tensor([False, True, False]),
        )

        window = ledger.log_window()
        faults = ledger.round_faults()

        assert window.mean_loss == {"b": 2.0}
        assert window.failed == {"a": 1, "b": 0}
        assert faults.phase_total == {"a": 1, "b": 0}
        assert faults.run_peak_consecutive == 1

    def test_an_unknown_stepped_name_is_refused(self) -> None:
        ledger = StepLedger(("a",), POLICY, CPU)
        with pytest.raises(KeyError):
            ledger.record_steps(
                ledger.row_index(("a",)),
                ["z"],
                torch.zeros(1),
                torch.zeros(1),
                torch.ones(1, dtype=torch.bool),
                torch.zeros(1, dtype=torch.bool),
            )


class TestRowIndex:
    def test_held_names_by_name_and_unknown_ones_left_out(self) -> None:
        ledger = StepLedger(("a", "b", "c"), POLICY, CPU)

        index = ledger.row_index(("c", "z", "a"))

        assert index.positions.tolist() == [2, 0]
        assert index.rows.tolist() == [0, 2]

    def test_an_index_is_built_once_per_order(self) -> None:
        ledger = StepLedger(("a", "b"), POLICY, CPU)

        assert ledger.row_index(("b", "a")) is ledger.row_index(("b", "a"))

    def test_repeated_names_are_refused(self) -> None:
        ledger = StepLedger(("a", "b"), POLICY, CPU)
        with pytest.raises(ValueError, match="repeated"):
            ledger.row_index(("a", "a"))


def test_lasting_counters_survive_a_restore() -> None:
    ledger = StepLedger(("a", "b"), POLICY, CPU)
    ledger.record_exception("a")
    ledger.record_exception("a")
    ledger.round_faults()
    saved = ledger.counters()

    restored = StepLedger(("a", "b"), POLICY, CPU)
    restored.restore_counters(saved)

    assert restored.counters() == saved
    assert saved.phase_total == (2, 0)
    assert restored.round_faults() == ledger.round_faults()


def test_counters_of_another_ledger_are_refused() -> None:
    saved = StepLedger(("a",), POLICY, CPU).counters()
    with pytest.raises(ValueError, match="another ledger"):
        StepLedger(("a", "b"), POLICY, CPU).restore_counters(saved)
