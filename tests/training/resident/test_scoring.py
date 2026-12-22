"""Tests for scoring_draws (fixed per seed, dojo and split) and
SplitScorer (example-weighted, floored, one read)."""

from pathlib import Path
import pytest
import torch

from src.training.resident.scoring import ScoringDraws
from src.schema.splits import Split
from src.training.resident.dojo_planning import PlannedRunner
from src.training.recording.reports import SplitLoss
from src.training.resident.scoring import (
    LossSums,
    PlannedScoring,
    SplitScorer,
    scoring_draws,
    sum_of,
)
from src.utils.task_staging import DirectTaskCopier
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.resident_fakes import (
    FakeDojo,
    chunked_model,
    planning_of,
    run_tables,
    typed,
)


def _scored(
    scorer: SplitScorer,
    dojo: FakeDojo,
    split: Split,
    max_examples: int,
    draws: ScoringDraws,
) -> SplitLoss | None:
    """One pass's loss: summed, then loss_of."""
    sums = scorer.summed(dojo, split, max_examples, draws)
    return None if sums is None else scorer.loss_of(sums)


class TestScoringDraws:
    def test_the_same_key_draws_the_same_values(self) -> None:
        first = scoring_draws(0, "d", Split.VALIDATION, CPU)
        second = scoring_draws(0, "d", Split.VALIDATION, CPU)

        assert first.host.integers(1000) == second.host.integers(1000)
        assert torch.equal(
            torch.rand(3, generator=first.device),
            torch.rand(3, generator=second.device),
        )

    @pytest.mark.parametrize(
        "other",
        [(1, "d", Split.VALIDATION), (0, "e", Split.VALIDATION), (0, "d", Split.TEST)],
    )
    def test_another_key_draws_other_values(
        self, other: tuple[int, str, Split]
    ) -> None:
        first = scoring_draws(0, "d", Split.VALIDATION, CPU)
        second = scoring_draws(*other, CPU)

        assert first.host.integers(2**62) != second.host.integers(2**62)


class TestSplitScorer:
    def _scorer(
        self,
        tmp_path: Path,
        budget: int,
        floor: float = 0.05,
        scoring_examples: int = 5,
    ) -> tuple[SplitScorer, PlannedScoring, FakeDojo]:
        tables = run_tables(tmp_path)
        model = chunked_model(tables)
        model.eval()
        dojo = FakeDojo("d", model.output_dim, scoring_examples=scoring_examples)
        dojos = typed({"d": dojo})
        parts = planning_of(tmp_path, tables, dojos, budget)
        runner = PlannedRunner(model, parts.assembler, DirectTaskCopier(tables.device))
        planned = PlannedScoring(parts, dojos, runner, 0)
        return SplitScorer(floor, planned), planned, dojo

    def test_the_loss_is_example_weighted_over_steps(self, tmp_path: Path) -> None:
        scorer, planned, dojo = self._scorer(tmp_path, budget=4)

        # By hand: steps of 4 and 1 examples, weighted by their examples
        with torch.no_grad():
            steps = list(
                planned.step_losses(
                    "d",
                    Split.VALIDATION,
                    100,
                    scoring_draws(0, "d", Split.VALIDATION, CPU),
                )
            )
        expected = sum(step.loss.value.item() * step.examples for step in steps)
        expected /= sum(step.examples for step in steps)

        scored = _scored(
            scorer,
            dojo,
            Split.VALIDATION,
            100,
            scoring_draws(0, "d", Split.VALIDATION, CPU),
        )

        assert [step.examples for step in steps] == [4, 1]
        assert scored is not None
        assert scored.loss == pytest.approx(expected)
        assert scored.baseline_loss == pytest.approx(0.5)

    def test_the_baseline_is_floored(self, tmp_path: Path) -> None:
        scorer, _, dojo = self._scorer(tmp_path, budget=4, floor=0.8)

        scored = _scored(
            scorer,
            dojo,
            Split.VALIDATION,
            3,
            scoring_draws(0, "d", Split.VALIDATION, CPU),
        )

        assert scored is not None and scored.baseline_loss == 0.8

    def test_a_split_without_examples_scores_none(self, tmp_path: Path) -> None:
        scorer, _, dojo = self._scorer(tmp_path, budget=4, scoring_examples=0)

        assert (
            _scored(
                scorer,
                dojo,
                Split.VALIDATION,
                10,
                scoring_draws(0, "d", Split.VALIDATION, CPU),
            )
            is None
        )

    def test_a_floor_of_zero_is_refused(self, tmp_path: Path) -> None:
        _, planned, _ = self._scorer(tmp_path, budget=4)
        with pytest.raises(ValueError, match="baseline_floor"):
            SplitScorer(0.0, planned)


class TestLossSums:
    def test_sum_of_adds_or_is_none(self) -> None:
        assert sum_of([]) is None
        assert sum_of([LossSums(2.0, 4.0, 2), LossSums(1.0, 1.0, 1)]) == LossSums(
            3.0, 5.0, 3
        )

    def test_loss_of_takes_means_and_floors_the_baseline(self) -> None:
        scorer = SplitScorer(0.5, None)  # type: ignore[arg-type]
        assert scorer.loss_of(LossSums(3.0, 6.0, 3)) == SplitLoss(1.0, 2.0)
        assert scorer.loss_of(LossSums(3.0, 0.3, 3)) == SplitLoss(1.0, 0.5)
