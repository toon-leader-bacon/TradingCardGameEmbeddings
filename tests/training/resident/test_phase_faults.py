"""Tests for PhaseFaults (failed steps and quarantine, private to the
resident trainer). The trainer's end-to-end fault behaviour is tested in
test_resident_trainer.py."""

import torch

from src.training.plan import FaultPolicy
from src.training.resident._phase_faults import PhaseFaults
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.resident_step import StepOptimizers, clear_gradients
from tests.training.resident.resident_fakes import phase

CPU = torch.device("cpu")
POLICY = FaultPolicy(
    max_consecutive_dojo_failures=2,
    max_consecutive_failures=5,
    max_total_dojo_failures=10,
)


def _encoder_optimizers() -> tuple[StepOptimizers, torch.nn.Parameter]:
    weight = torch.nn.Parameter(torch.ones(2))
    encoder = torch.optim.AdamW([weight])
    return StepOptimizers(encoder, HeadOptimizers()), weight


class TestRecordFailure:
    def test_failure_is_counted_and_gradients_cleared(self) -> None:
        faults = PhaseFaults(phase("a", "b"), POLICY, CPU)
        optimizers, weight = _encoder_optimizers()
        weight.sum().backward()

        faults.record_failure(
            ["a"], RuntimeError("boom"), lambda: clear_gradients(optimizers, ("a", "b"))
        )

        assert weight.grad is None
        assert faults.ledger.log_window().failed == {"a": 1}

    def test_a_mixed_step_fails_every_dojo_of_its_order(self, caplog) -> None:
        faults = PhaseFaults(phase("a", "b"), POLICY, CPU)
        cleared: list[int] = []

        faults.record_failure(
            ["a", "b"], RuntimeError("boom"), lambda: cleared.append(1)
        )

        assert faults.ledger.log_window().failed == {"a": 1, "b": 1}
        assert cleared == [1]
        assert "[p] step on 2 dojos failed: boom" in caplog.text

    def test_failure_is_logged_with_phase_and_dojo(self, caplog) -> None:
        faults = PhaseFaults(phase("a"), POLICY, CPU)
        optimizers, _ = _encoder_optimizers()

        faults.record_failure(
            ["a"], RuntimeError("boom"), lambda: clear_gradients(optimizers, ("a",))
        )

        assert "[p] step on 'a' failed: boom" in caplog.text


class TestJudgeRound:
    def test_a_clean_round_quarantines_nothing(self) -> None:
        faults = PhaseFaults(phase("a", "b"), POLICY, CPU)

        assert not faults.judge_round()
        assert faults.quarantined == frozenset()
        assert not faults.all_quarantined()

    def test_a_dojo_past_its_limit_is_quarantined(self) -> None:
        faults = PhaseFaults(phase("a", "b"), POLICY, CPU)
        faults.ledger.record_exception("a")
        faults.ledger.record_exception("a")

        assert not faults.judge_round()
        assert faults.quarantined == frozenset({"a"})
        assert not faults.all_quarantined()

    def test_quarantine_lasts_the_phase(self) -> None:
        faults = PhaseFaults(phase("a", "b"), POLICY, CPU)
        faults.ledger.record_exception("a")
        faults.ledger.record_exception("a")
        faults.judge_round()

        faults.judge_round()

        assert faults.quarantined == frozenset({"a"})

    def test_every_dojo_quarantined(self) -> None:
        faults = PhaseFaults(phase("a"), POLICY, CPU)
        faults.ledger.record_exception("a")
        faults.ledger.record_exception("a")

        faults.judge_round()

        assert faults.all_quarantined()

    def test_too_many_failures_in_a_row_gives_up(self) -> None:
        lenient = FaultPolicy(
            max_consecutive_dojo_failures=10,
            max_consecutive_failures=3,
            max_total_dojo_failures=10,
        )
        faults = PhaseFaults(phase("a", "b"), lenient, CPU)
        for name in ("a", "b", "a"):
            faults.ledger.record_exception(name)

        assert faults.judge_round()

    def test_quarantined_is_a_snapshot(self) -> None:
        faults = PhaseFaults(phase("a", "b"), POLICY, CPU)
        before = faults.quarantined
        faults.ledger.record_exception("a")
        faults.ledger.record_exception("a")

        faults.judge_round()

        assert before == frozenset()
