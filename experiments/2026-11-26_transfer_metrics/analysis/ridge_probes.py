"""Closed-form ridge probes on the device, and the fit/score row splits of
each tier (NOTEBOOK.md, "Probe protocol").

The penalty is chosen per fit by generalised cross-validation (GCV) over a
grid relative to the fit matrix's mean squared singular value, so no
evaluation row informs it. Classes: one-hot ridge, argmax, scored as
(accuracy - majority) / (1 - majority), the majority class taken from the
fit rows. Numbers: R^2 against the fit rows' mean.

    from ridge_probes import tiered_splits, probe_score
    score = probe_score(embeddings, target, tiered_splits(target, fit_mask, eval_mask))
"""

from dataclasses import dataclass

import torch

from card_targets import CardTarget, TargetKind

# lambda = factor * mean(s^2) of the centred fit matrix
_LAMBDA_FACTORS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)
_MIN_FIT_ROWS = 10
_MIN_EVAL_ROWS = 5
# fits up to this many rows choose the penalty by exact leave-one-out
_DUAL_MAX_ROWS = 2048
# near-interpolating penalties (a row's leverage above this) make the
# leave-one-out residuals 0/0 and spuriously small; they are skipped
_MAX_LEVERAGE = 0.9


@dataclass(frozen=True, eq=False)
class ProbeSplit:
    """One fit and its scored rows, as int64 row indices on one device."""

    fit_rows: torch.Tensor
    eval_rows: torch.Tensor


def tiered_splits(
    target: CardTarget, fit_mask: torch.Tensor, eval_mask: torch.Tensor
) -> list[ProbeSplit]:
    """Fit on one tier's labelled rows, score another's (one split), or
    none when either side is too small.

    Inputs: target, fit_mask and eval_mask (bool [n], target's device).
    Output: list of 0 or 1 ProbeSplit. Side effects: none. Exceptions: none.

    Example:
        >>> tiered_splits(target, train_tier, test_tier)[0].eval_rows.numel()
        57
    """
    labelled = target.labelled.to(fit_mask.device)
    fit = torch.nonzero(fit_mask & labelled).flatten()
    score = torch.nonzero(eval_mask & labelled).flatten()
    if fit.numel() < _MIN_FIT_ROWS or score.numel() < _MIN_EVAL_ROWS:
        return []
    return [ProbeSplit(fit, score)]


def cross_validated_splits(
    target: CardTarget, pool_mask: torch.Tensor, folds: int, seed: int
) -> list[ProbeSplit]:
    """k-fold splits over the pool's labelled rows (a seeded permutation,
    the same for every encoder).

    Inputs: target, pool_mask (bool [n]), folds (>= 2), seed.
    Output: list of ProbeSplit (empty when the pool is too small).
    Side effects: none. Exceptions: none.

    Example:
        >>> len(cross_validated_splits(target, everything, 5, seed=0))
        5
    """
    rows = torch.nonzero(pool_mask & target.labelled.to(pool_mask.device)).flatten()
    if rows.numel() < folds * _MIN_EVAL_ROWS:
        return []
    generator = torch.Generator().manual_seed(seed)
    order = rows[torch.randperm(rows.numel(), generator=generator).to(rows.device)]
    chunks = torch.chunk(order, folds)
    return [
        ProbeSplit(torch.cat([c for j, c in enumerate(chunks) if j != i]), chunk)
        for i, chunk in enumerate(chunks)
    ]


def few_shot_splits(
    splits: list[ProbeSplit], shots: int, draws: int, seed: int
) -> list[ProbeSplit]:
    """The same scored rows, each fit cut to `shots` seeded random rows,
    `draws` times per split.

    Inputs: splits, shots, draws, seed.
    Output: list of ProbeSplit (splits whose fit is no larger than shots
        are kept as they are). Side effects: none. Exceptions: none.

    Example:
        >>> len(few_shot_splits(splits, shots=100, draws=3, seed=0))
        3
    """
    generator = torch.Generator().manual_seed(seed)
    result: list[ProbeSplit] = []
    for split in splits:
        for _ in range(draws):
            if split.fit_rows.numel() <= shots:
                result.append(split)
                continue
            pick = torch.randperm(split.fit_rows.numel(), generator=generator)[:shots]
            result.append(
                ProbeSplit(
                    split.fit_rows[pick.to(split.fit_rows.device)], split.eval_rows
                )
            )
    return result


def probe_score(
    embeddings: torch.Tensor, target: CardTarget, splits: list[ProbeSplit]
) -> float:
    """The mean score over splits (NaN with no split).

    Inputs: embeddings (float [n, D] on the device), target (same rows),
        splits.
    Output: float: normalised lift (classes) or R^2 (numbers).
    Side effects: none. Exceptions: none.

    Example:
        >>> probe_score(frozen_x, gwent_faction, cv_splits)
        0.91
    """
    if not splits:
        return float("nan")
    values = target.values.to(embeddings.device)
    scores = [_split_score(embeddings.double(), values, target, s) for s in splits]
    finite = [s for s in scores if s == s]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def class_probe_score(
    embeddings: torch.Tensor, codes: torch.Tensor, class_count: int, split: ProbeSplit
) -> float:
    """One class probe on explicit codes (for labels that are not a
    CardTarget, such as the game a row belongs to).

    Inputs: embeddings (float [n, D]), codes (int64 [n], >= 0 on the
        split's rows), class_count, split.
    Output: float, normalised lift over the fit rows' majority.
    Side effects: none. Exceptions: none.

    Example:
        >>> class_probe_score(pooled, game_codes, 14, split)
        0.99
    """
    x = embeddings.double()
    fit_x, eval_x = x[split.fit_rows], x[split.eval_rows]
    centre = fit_x.mean(dim=0)
    return _class_score(
        fit_x - centre,
        eval_x - centre,
        codes[split.fit_rows],
        codes[split.eval_rows],
        class_count,
    )


def _split_score(
    embeddings: torch.Tensor,
    values: torch.Tensor,
    target: CardTarget,
    split: ProbeSplit,
) -> float:
    """Private helper - single consumer is probe_score. Fit on the split's
    fit rows, score its eval rows.
    Inputs: embeddings (float64), values (target's, on the device), target,
        split. Output: float. Side effects: none. Exceptions: none."""
    fit_x, eval_x = embeddings[split.fit_rows], embeddings[split.eval_rows]
    centre = fit_x.mean(dim=0)
    fit_x, eval_x = fit_x - centre, eval_x - centre
    if target.kind == TargetKind.CLASSES:
        return _class_score(
            fit_x,
            eval_x,
            values[split.fit_rows],
            values[split.eval_rows],
            target.class_count,
        )
    return _number_score(
        fit_x, eval_x, values[split.fit_rows].double(), values[split.eval_rows].double()
    )


def _class_score(
    fit_x: torch.Tensor,
    eval_x: torch.Tensor,
    fit_codes: torch.Tensor,
    eval_codes: torch.Tensor,
    class_count: int,
) -> float:
    """Private helper - single consumer is _split_score. One-hot ridge;
    (accuracy - majority) / (1 - majority) on the eval rows."""
    one_hot = torch.nn.functional.one_hot(fit_codes, class_count).double()
    prior = one_hot.mean(dim=0)
    weights = _ridge_weights(fit_x, one_hot - prior)
    predicted = (eval_x @ weights + prior).argmax(dim=1)
    accuracy = (predicted == eval_codes).double().mean()
    majority = (eval_codes == prior.argmax()).double().mean()
    if majority >= 1.0:
        return float("nan")
    return float((accuracy - majority) / (1.0 - majority))


def _number_score(
    fit_x: torch.Tensor, eval_x: torch.Tensor, fit_y: torch.Tensor, eval_y: torch.Tensor
) -> float:
    """Private helper - single consumer is _split_score. Ridge regression;
    R^2 of the eval rows against the fit mean."""
    mean = fit_y.mean()
    weights = _ridge_weights(fit_x, (fit_y - mean).unsqueeze(1))
    predicted = (eval_x @ weights).squeeze(1) + mean
    total = ((eval_y - mean) ** 2).sum()
    if total <= 0:
        return float("nan")
    return float(1.0 - ((eval_y - predicted) ** 2).sum() / total)


def _ridge_weights(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Private helper - consumers are _class_score and _number_score.
    Ridge weights [D, k]: exact leave-one-out penalty choice in the dual
    for small fits (n <= _DUAL_MAX_ROWS), GCV in the primal otherwise.
    Side effects: none. Exceptions: none."""
    if x.shape[0] <= _DUAL_MAX_ROWS:
        return _loo_ridge(x, y)
    return _gcv_ridge(x, y)


def _loo_ridge(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Private helper - single consumer is _ridge_weights. Through the n x n
    kernel x x^T = U S^2 U^T: hat matrix H = U diag(h) U^T, leave-one-out
    residuals (y - H y) / (1 - diag H), the penalty with the smallest sum
    of squared leave-one-out residuals among those whose largest leverage
    is at most _MAX_LEVERAGE; weights x^T U diag(1/(s^2+lambda))
    U^T y. Side effects: none. Exceptions: none."""
    kernel = x @ x.T
    s2, u = torch.linalg.eigh(kernel)
    s2 = s2.clamp(min=0.0)
    scale = s2.mean()
    if scale <= 0:
        return torch.zeros(x.shape[1], y.shape[1], dtype=x.dtype, device=x.device)
    uty = u.T @ y
    best, best_factor = float("inf"), _LAMBDA_FACTORS[-1]
    for factor in _LAMBDA_FACTORS:
        shrink = s2 / (s2 + factor * scale)
        fitted = u @ (shrink.unsqueeze(1) * uty)
        leverage = u**2 @ shrink
        if float(leverage.max()) > _MAX_LEVERAGE:
            continue
        loo = (y - fitted) / (1.0 - leverage).unsqueeze(1)
        total = float((loo**2).sum())
        if total < best:
            best, best_factor = total, factor
    return x.T @ (u @ (uty / (s2 + best_factor * scale).unsqueeze(1)))


def _gcv_ridge(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Private helper - single consumer is _ridge_weights.
    Ridge weights [D, k] for centred x [n, D] and centred y [n, k], the
    penalty picked by GCV over _LAMBDA_FACTORS.
    Side effects: none. Exceptions: none (a degenerate x gives zeros).

    Through the D x D Gram matrix's eigendecomposition (x^T x = V S^2 V^T,
    on the device in float64; the GPU's eigh is about 60x faster than
    the CPU's at D = 768): with z = V^T x^T y, the coefficients are
    V diag(1 / (s^2 + lambda)) z and the residual sum of squares is
    |y|^2 - sum_i (2 h_i - h_i^2) |z_i|^2 / s_i^2, h_i = s_i^2 / (s_i^2 +
    lambda), so no n-row product is formed per lambda."""
    zeros = torch.zeros(x.shape[1], y.shape[1], dtype=x.dtype, device=x.device)
    gram = x.T @ x
    s2, v = torch.linalg.eigh(gram)
    s2 = s2.clamp(min=0.0)
    scale = s2.mean()
    if scale <= 0:
        return zeros
    z = v.T @ (x.T @ y)
    kept = s2 > scale * 1e-12
    energy = torch.where(
        kept.unsqueeze(1), z**2 / s2.clamp(min=1e-300).unsqueeze(1), torch.zeros_like(z)
    )
    total = float((y**2).sum())
    n = x.shape[0]
    best, best_factor = float("inf"), None
    for factor in _LAMBDA_FACTORS:
        shrink = torch.where(kept, s2 / (s2 + factor * scale), torch.zeros_like(s2))
        dof = float(shrink.sum())
        if dof >= n - 1:
            continue
        residual = total - float(((2 * shrink - shrink**2).unsqueeze(1) * energy).sum())
        gcv = max(residual, 0.0) / (n - dof) ** 2
        if gcv < best:
            best, best_factor = gcv, factor
    if best_factor is None:
        return zeros
    weights = v @ (z / (s2 + best_factor * scale).unsqueeze(1))
    return weights.to(device=x.device, dtype=x.dtype)
