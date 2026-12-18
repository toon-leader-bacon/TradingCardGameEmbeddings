"""Label-free candidate measures (NOTEBOOK.md, "Candidate measures"):

- T1 spread: effective rank (device_scoring's, on unit rows), the
  eigenspectrum decay α (minus the slope of log variance share against
  log rank, ranks 1-64), mean cosine;
- T2 retention of the frozen structure: linear CKA and 10-nearest-
  neighbour overlap between the encoder and the frozen X on the same rows;
- E2: uniformity, log E[exp(-2 |u - v|^2)] over pairs (Wang and Isola);
- E3 / T5: between-game share of variance over several games' rows.

Each takes row index tensors chosen once per game (sampled_rows), so
every encoder is measured on the same cards.

    from geometry_measures import sampled_rows, label_free_scores
    rows = sampled_rows(test_tier_mask, cap=4096, seed=0)
    scores = label_free_scores(embeddings, frozen_x, rows)
"""

import math

import torch

from src.evaluation.device_scoring.geometry import (
    effective_rank,
    mean_cosine,
    variance_shares,
)

NEIGHBOURS = 10
_ALPHA_RANKS = 64


def sampled_rows(mask: torch.Tensor, cap: int, seed: int) -> torch.Tensor:
    """Up to cap of mask's rows, a seeded sample (all when fewer), sorted.

    Inputs: mask (bool [n]), cap, seed.
    Output: int64 [k] on mask's device. Side effects: none.
    Exceptions: none.

    Example:
        >>> sampled_rows(torch.ones(10, dtype=torch.bool), cap=4, seed=0).numel()
        4
    """
    rows = torch.nonzero(mask).flatten()
    if rows.numel() <= cap:
        return rows
    generator = torch.Generator().manual_seed(seed)
    pick = torch.randperm(rows.numel(), generator=generator)[:cap].to(rows.device)
    return rows[pick].sort().values


def label_free_scores(
    embeddings: torch.Tensor, frozen: torch.Tensor, rows: torch.Tensor
) -> dict[str, float]:
    """T1, T2 and E2 on rows.

    Inputs: embeddings (float [n, D]), frozen (float [n, 768], canonical
        X), rows (int64 [k], k >= 12).
    Output: dict of scalars (NaN where undefined).
    Side effects: none. Exceptions: none.

    Example:
        >>> label_free_scores(x, x, rows)["cka_frozen"]
        1.0
    """
    unit = torch.nn.functional.normalize(embeddings.float(), dim=1)
    frozen_unit = torch.nn.functional.normalize(frozen.float(), dim=1)
    shares = variance_shares(unit, rows)
    return {
        "effective_rank": float(effective_rank(unit, rows)),
        "spectrum_alpha": _spectrum_alpha(shares),
        "mean_cosine": float(mean_cosine(unit, rows)),
        "cka_frozen": _linear_cka(embeddings[rows].double(), frozen[rows].double()),
        "knn_overlap_frozen": _neighbour_overlap(unit[rows], frozen_unit[rows]),
        "uniformity": _uniformity(unit[rows]),
    }


def between_game_share(per_game: list[torch.Tensor]) -> float:
    """Share of the pooled unit rows' variance explained by game means.

    Inputs: per_game (each float [k_g, D], unit rows of one game).
    Output: float in [0, 1]. Side effects: none. Exceptions: none.

    Example:
        >>> between_game_share([a, b])
        0.41
    """
    pooled = torch.cat(per_game).double()
    centre = pooled.mean(dim=0)
    total = float(((pooled - centre) ** 2).sum())
    between = sum(
        float(rows.shape[0] * ((rows.double().mean(dim=0) - centre) ** 2).sum())
        for rows in per_game
    )
    return between / total if total > 0 else float("nan")


def _spectrum_alpha(shares: torch.Tensor) -> float:
    """Private helper - single consumer is label_free_scores. Minus the
    least-squares slope of log share on log rank over the leading ranks
    with a positive share."""
    leading = shares[:_ALPHA_RANKS].double().cpu()
    leading = leading[leading > 0]
    if leading.numel() < 4:
        return float("nan")
    log_rank = torch.log(torch.arange(1, leading.numel() + 1, dtype=torch.float64))
    log_share = torch.log(leading)
    x = log_rank - log_rank.mean()
    slope = float((x * (log_share - log_share.mean())).sum() / (x**2).sum())
    return -slope


def _linear_cka(a: torch.Tensor, b: torch.Tensor) -> float:
    """Private helper - single consumer is label_free_scores. Linear CKA
    of two row-aligned matrices (Kornblith et al. 2019)."""
    a = a - a.mean(dim=0)
    b = b - b.mean(dim=0)
    cross = float((b.T @ a).norm() ** 2)
    norms = float((a.T @ a).norm() * (b.T @ b).norm())
    return cross / norms if norms > 0 else float("nan")


def _neighbour_overlap(unit: torch.Tensor, frozen_unit: torch.Tensor) -> float:
    """Private helper - single consumer is label_free_scores. Mean share of
    each row's 10 cosine-nearest rows (self excluded) shared between the
    two spaces."""
    mine = _neighbours(unit)
    theirs = _neighbours(frozen_unit)
    shared = (mine.unsqueeze(2) == theirs.unsqueeze(1)).any(dim=2).sum(dim=1)
    return float(shared.double().mean() / NEIGHBOURS)


def _neighbours(unit: torch.Tensor) -> torch.Tensor:
    """Private helper - single consumer is _neighbour_overlap. int64
    [k, NEIGHBOURS] nearest rows by cosine, self excluded."""
    similarity = unit @ unit.T
    similarity.fill_diagonal_(-math.inf)
    return similarity.topk(NEIGHBOURS, dim=1).indices


def _uniformity(unit: torch.Tensor) -> float:
    """Private helper - single consumer is label_free_scores. log of the
    mean of exp(-2 |u - v|^2) over distinct pairs (|u - v|^2 = 2 - 2 cos)."""
    cosine = (unit @ unit.T).double()
    k = cosine.shape[0]
    kernel = torch.exp(-4.0 + 4.0 * cosine)
    off_diagonal = (kernel.sum() - kernel.diagonal().sum()) / (k * (k - 1))
    return float(torch.log(off_diagonal))
