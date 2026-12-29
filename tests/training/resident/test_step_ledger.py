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
