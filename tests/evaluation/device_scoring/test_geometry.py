import math

import numpy as np
import pytest
import torch

from src.evaluation.device_scoring.geometry import (
    effective_rank,
    effective_rank_work_bytes,
    mean_cosine,
    mean_cosine_work_bytes,
    nearest_centroid,
    nearest_centroid_work_bytes,
    variance_shares,
)
from tests.evaluation.device_scoring.scoring_fixtures import label_column


def _rows(rows: list[int] | int) -> torch.Tensor:
    """int64 row indexes: a list as given, an int as range(int)."""
    return torch.tensor(rows if isinstance(rows, list) else list(range(rows)))


def _centroid(unit, codes: list[int], rows: list[int] | int):
    column = label_column(codes)
    labelled = [r for r in (_rows(rows).tolist()) if codes[r] >= 0]
    return nearest_centroid(unit, column.codes, len(column.names), _rows(labelled))


def _unit(rows: int, width: int, seed: int) -> torch.Tensor:
    vectors = np.random.default_rng(seed).normal(size=(rows, width))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return torch.tensor(vectors, dtype=torch.float64)


def _brute_nearest_centroid(
    vectors: np.ndarray, codes: list[int]
) -> tuple[float, float]:
    """Leave-one-out nearest centroid by definition, over labels with >= 2 rows."""
    codes_array = np.array(codes)
    labels, counts = np.unique(codes_array, return_counts=True)
    count_of = dict(zip(labels.tolist(), counts.tolist()))
    hits, scored = 0, 0
    for row, own in enumerate(codes):
        if count_of[own] < 2:
            continue
        best, best_label = math.inf, None
        for label in labels.tolist():
            members = [r for r, c in enumerate(codes) if c == label and r != row]
            if not members:
                continue
            centroid = vectors[members].mean(axis=0)
            distance = float(((vectors[row] - centroid) ** 2).sum())
            if distance < best:
                best, best_label = distance, label
        hits += best_label == own
        scored += 1
    majority = max(c for c in counts.tolist() if c >= 2) / scored
    return hits / scored, majority


class TestNearestCentroid:
    def test_matches_brute_force(self) -> None:
        unit = _unit(40, 5, seed=0)
        codes = [row % 4 for row in range(40)]
        codes[0] = 3  # uneven label sizes
        accuracy, majority = _centroid(unit, codes, 40)
        expected = _brute_nearest_centroid(unit.numpy(), codes)
        assert (accuracy.item(), majority.item()) == pytest.approx(expected)

    def test_only_population_and_labelled_rows_count(self) -> None:
        unit = _unit(12, 3, seed=1)
        codes = [0, 0, 1, 1, 0, 1, -1, -1, 0, 1, 0, 1]
        population = [0, 1, 2, 3, 4, 5, 6, 7]
        accuracy, majority = _centroid(unit, codes, population)
        kept = [0, 1, 2, 3, 4, 5]
        expected = _brute_nearest_centroid(unit.numpy()[kept], [codes[r] for r in kept])
        assert (accuracy.item(), majority.item()) == pytest.approx(expected)

    def test_single_row_labels_are_left_out(self) -> None:
        unit = _unit(5, 3, seed=2)
        codes = [0, 0, 1, 2, 0]
        accuracy, majority = _centroid(unit, codes, 5)
        expected = _brute_nearest_centroid(unit.numpy(), codes)
        assert (accuracy.item(), majority.item()) == pytest.approx(expected)
        assert majority.item() == 1.0  # only label 0 is scored

    def test_no_label_with_two_rows_is_nan(self) -> None:
        unit = _unit(3, 3, seed=3)
        accuracy, majority = _centroid(unit, [0, 1, 2], 3)
        assert math.isnan(accuracy.item()) and math.isnan(majority.item())


class TestEffectiveRank:
    def test_matches_the_numpy_definition(self) -> None:
        unit = _unit(50, 6, seed=4)
        centered = unit.numpy() - unit.numpy().mean(axis=0)
        energy = np.linalg.svd(centered, compute_uv=False) ** 2
        shares = energy / energy.sum()
        expected = float(np.exp(-(shares * np.log(shares)).sum()))
        assert effective_rank(unit, _rows(50)).item() == pytest.approx(expected)

    def test_one_direction_has_rank_one(self) -> None:
        vectors = torch.tensor(
            [[1.0, 0.0], [-1.0, 0.0], [0.5, 0.0]], dtype=torch.float64
        )
        assert effective_rank(vectors, _rows(3)).item() == pytest.approx(1.0)

    def test_no_variance_or_one_row_is_nan(self) -> None:
        same = torch.tensor([[0.6, 0.8]] * 4, dtype=torch.float64)
        assert math.isnan(effective_rank(same, _rows(4)).item())
        assert math.isnan(effective_rank(same, _rows([1])).item())


class TestVarianceShares:
    def test_shares_sum_to_one_largest_first(self) -> None:
        shares = variance_shares(_unit(30, 4, seed=7), _rows(30))
        assert shares.sum().item() == pytest.approx(1.0)
        assert torch.all(shares[:-1] >= shares[1:])

    def test_only_the_selected_rows_count(self) -> None:
        unit = _unit(10, 3, seed=8)
        chosen = [1, 4, 5, 8]
        assert torch.allclose(
            variance_shares(unit, _rows(chosen)),
            variance_shares(unit[chosen], _rows(4)),
        )


class TestMeanCosine:
    def test_matches_brute_force(self) -> None:
        unit = _unit(10, 4, seed=5)
        rows = [0, 2, 3, 7, 9]
        pairs = [float(unit[a] @ unit[b]) for a in rows for b in rows if a != b]
        assert mean_cosine(unit, _rows(rows)).item() == pytest.approx(np.mean(pairs))

    def test_one_row_is_nan(self) -> None:
        assert math.isnan(mean_cosine(_unit(3, 2, seed=6), _rows([0])).item())

    def test_a_zero_row_is_cosine_zero_to_the_rest(self) -> None:
        unit = _unit(4, 3, seed=7)
        unit[3] = 0.0
        rows = [0, 1, 2, 3]
        pairs = [float(unit[a] @ unit[b]) for a in rows for b in rows if a != b]
        assert mean_cosine(unit, _rows(rows)).item() == pytest.approx(np.mean(pairs))


class TestWorkBytes:
    def test_fewer_than_two_rows_need_nothing(self) -> None:
        assert nearest_centroid_work_bytes(1, 5, 8, 4) == 0
        assert effective_rank_work_bytes(1, 8, 4) == 0
        assert mean_cosine_work_bytes(1, 8, 4) == 0

    def test_each_covers_its_selected_rows(self) -> None:
        rows, width = 100, 8
        selected = rows * width * 4
        assert nearest_centroid_work_bytes(rows, 5, width, 4) >= selected
        assert effective_rank_work_bytes(rows, width, 4) >= selected
        assert mean_cosine_work_bytes(rows, width, 4) == 2 * selected

    def test_more_labels_cost_more(self) -> None:
        assert nearest_centroid_work_bytes(100, 50, 8, 4) > (
            nearest_centroid_work_bytes(100, 5, 8, 4)
        )
