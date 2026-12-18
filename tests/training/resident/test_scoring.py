"""Tests for scoring_draws (fixed per seed, dojo and split) and
SplitScorer (example-weighted, floored, one read)."""

from pathlib import Path
from typing import Iterator

import pytest
import torch

from src.dojos.resident.orders import CardOrder, StepDraws
from src.schema.splits import Split
from src.training.resident.order_composition import OrderRunner
from src.training.recording.reports import SplitLoss
from src.training.resident.scoring import (
    LossSums,
    SplitScorer,
    scoring_draws,
    sum_of,
)
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.resident_fakes import (
    FakeDojo,
    chunked_model,
    composer,
    run_tables,
)


def _scored(
    scorer: SplitScorer,
    dojo: FakeDojo,
    split: Split,
    max_examples: int,
    draws: StepDraws,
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
        self, tmp_path: Path, budget: int, floor: float = 0.05
    ) -> tuple[SplitScorer, FakeDojo]:
        tables = run_tables(tmp_path)
        model = chunked_model(tables)
        model.eval()
        dojo = FakeDojo("d", model.output_dim, scoring_examples=5)
        return SplitScorer(OrderRunner(model, composer(tables), budget), floor), dojo

    def test_the_loss_is_example_weighted_over_orders(self, tmp_path: Path) -> None:
        scorer, dojo = self._scorer(tmp_path, budget=4)
        draws = scoring_draws(0, "d", Split.VALIDATION, CPU)

        # By hand: orders of 4 and 1 examples, weighted by their examples
        expected = 0.0
        orders = list(dojo.scoring_orders(Split.VALIDATION, 4, 100, draws))
        for order in orders:
            with torch.no_grad():
                loss = scorer._runner.loss_of(dojo, order, draws.device)
            expected += loss.value.item() * order.examples
        expected /= sum(order.examples for order in orders)

        scored = _scored(
            scorer,
            dojo,
            Split.VALIDATION,
            100,
            scoring_draws(0, "d", Split.VALIDATION, CPU),
        )

        assert [order.examples for order in orders] == [4, 1]
        assert scored is not None
        assert scored.loss == pytest.approx(expected)
        assert scored.baseline_loss == pytest.approx(0.5)

    def test_the_baseline_is_floored(self, tmp_path: Path) -> None:
        scorer, dojo = self._scorer(tmp_path, budget=4, floor=0.8)

        scored = _scored(
            scorer,
            dojo,
            Split.VALIDATION,
            3,
            scoring_draws(0, "d", Split.VALIDATION, CPU),
        )

        assert scored is not None and scored.baseline_loss == 0.8

    def test_a_split_without_examples_scores_none(self, tmp_path: Path) -> None:
        scorer, _ = self._scorer(tmp_path, budget=4)
        empty = FakeDojo("d", 4, scoring_examples=0)

        assert (
            _scored(
                scorer,
                empty,
                Split.VALIDATION,
                10,
                scoring_draws(0, "d", Split.VALIDATION, CPU),
            )
            is None
        )

    def test_an_order_off_the_budget_is_refused(self, tmp_path: Path) -> None:
        scorer, _ = self._scorer(tmp_path, budget=4)

        class Short(FakeDojo):
            def scoring_orders(
                self, split: Split, budget: int, max_examples: int, draws: StepDraws
            ) -> Iterator[CardOrder[torch.Tensor]]:
                return super().scoring_orders(split, budget - 1, max_examples, draws)

        short = Short("d", 4)
        with pytest.raises(ValueError, match="fill the budget"):
            _scored(
                scorer,
                short,
                Split.VALIDATION,
                10,
                scoring_draws(0, "d", Split.VALIDATION, CPU),
            )

    def test_a_floor_of_zero_is_refused(self, tmp_path: Path) -> None:
        tables = run_tables(tmp_path)
        runner = OrderRunner(chunked_model(tables), composer(tables), 4)
        with pytest.raises(ValueError, match="baseline_floor"):
            SplitScorer(runner, 0.0)


class TestLossSums:
    def test_sum_of_adds_or_is_none(self) -> None:
        assert sum_of([]) is None
        assert sum_of([LossSums(2.0, 4.0, 2), LossSums(1.0, 1.0, 1)]) == LossSums(
            3.0, 5.0, 3
        )

    def test_loss_of_takes_means_and_floors_the_baseline(self) -> None:
        scorer = SplitScorer(None, 0.5)  # type: ignore[arg-type]
        assert scorer.loss_of(LossSums(3.0, 6.0, 3)) == SplitLoss(1.0, 2.0)
        assert scorer.loss_of(LossSums(3.0, 0.3, 3)) == SplitLoss(1.0, 0.5)
