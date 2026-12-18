"""Tests for the shared InfoNCE core: its agreement with a direct
per-anchor computation, weights, anchors without negatives, the
constant-logit baseline, and the temperature check."""

import math

import pytest
import torch

from src.dojos.loss.info_nce import (
    constant_logit_baseline,
    info_nce,
    require_temperature,
)


def _clique_masks(groups: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """groups cliques of k rows, nothing ignored but the diagonal."""
    block = torch.arange(groups * k) // k
    same = block.unsqueeze(1) == block.unsqueeze(0)
    positives = (same & ~torch.eye(groups * k, dtype=torch.bool)).float()
    return positives, torch.eye(groups * k, dtype=torch.bool)


def _direct(
    embeddings: torch.Tensor,
    positives: torch.Tensor,
    ignored: torch.Tensor,
    temperature: float,
) -> float:
    """The loss anchor by anchor, in plain Python."""
    units = torch.nn.functional.normalize(embeddings, dim=1)
    logits = (units @ units.T / temperature).tolist()
    count = len(logits)
    anchor_losses = []
    for i in range(count):
        weights = {j: float(positives[i, j]) for j in range(count) if positives[i, j]}
        if not weights:
            continue
        negatives = [
            j for j in range(count) if j != i and not ignored[i, j] and j not in weights
        ]
        if not negatives:
            anchor_losses.append(0.0)
            continue
        lse = math.log(sum(math.exp(logits[i][j]) for j in negatives))
        terms = [
            w * (math.log(math.exp(logits[i][j]) + math.exp(lse)) - logits[i][j])
            for j, w in weights.items()
        ]
        anchor_losses.append(sum(terms) / sum(weights.values()))
    return sum(anchor_losses) / len(anchor_losses)


class TestInfoNce:
    def test_matches_the_direct_computation(self) -> None:
        torch.manual_seed(0)
        embeddings = torch.randn(6, 4)
        positives, ignored = _clique_masks(3, 2)
        ignored[0, 5] = ignored[5, 0] = True  # a same-card pair

        loss = info_nce(embeddings, positives, ignored, 0.5)

        assert loss.item() == pytest.approx(
            _direct(embeddings, positives, ignored, 0.5), rel=1e-5
        )

    def test_weights_shift_the_mean_over_positives(self) -> None:
        torch.manual_seed(1)
        embeddings = torch.randn(5, 3)
        positives = torch.zeros(5, 5)
        positives[0, 1], positives[0, 2] = 3.0, 1.0
        ignored = torch.zeros(5, 5, dtype=torch.bool)

        loss = info_nce(embeddings, positives, ignored, 0.2)

        assert loss.item() == pytest.approx(
            _direct(embeddings, positives, ignored, 0.2), rel=1e-5
        )

    def test_an_anchor_without_negatives_gives_zero_and_a_finite_gradient(
        self,
    ) -> None:
        embeddings = torch.randn(2, 3, requires_grad=True)
        positives, ignored = _clique_masks(1, 2)

        loss = info_nce(embeddings, positives, ignored, 0.1)
        loss.backward()

        assert loss.item() == 0.0
        assert embeddings.grad is not None
        assert torch.isfinite(embeddings.grad).all()

    def test_no_positive_gives_zero(self) -> None:
        loss = info_nce(
            torch.randn(3, 2),
            torch.zeros(3, 3),
            torch.zeros(3, 3, dtype=torch.bool),
            1.0,
        )
        assert loss.item() == 0.0


class TestBaseline:
    def test_equals_the_loss_of_constant_logits(self) -> None:
        positives, ignored = _clique_masks(4, 2)
        ignored[1, 6] = ignored[6, 1] = True

        baseline = constant_logit_baseline(positives, ignored)

        constant = info_nce(torch.ones(8, 3), positives, ignored, 0.07)
        assert baseline.item() == pytest.approx(constant.item(), rel=1e-5)
        assert not baseline.requires_grad

    def test_closed_form_for_cliques(self) -> None:
        # G cliques of k: each anchor has n - k negatives
        positives, ignored = _clique_masks(5, 2)
        baseline = constant_logit_baseline(positives, ignored)
        assert baseline.item() == pytest.approx(math.log1p(10 - 2))

    def test_no_anchor_gives_zero(self) -> None:
        baseline = constant_logit_baseline(
            torch.zeros(2, 2), torch.zeros(2, 2, dtype=torch.bool)
        )
        assert baseline.item() == 0.0


@pytest.mark.parametrize("temperature", [0.0, -1.0, math.inf, math.nan])
def test_bad_temperatures_are_refused(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        require_temperature(temperature)
