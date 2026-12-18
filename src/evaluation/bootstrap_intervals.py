"""Percentile bootstrap intervals of a mean: the one definition shared by
the offline deck retrieval summary (intrinsic/deck_retrieval/
deck_auc_summary.py) and the resident final check's deck AUC intervals
(src/training/resident/final_check_scores.py).

Imports only numpy.
"""

import numpy as np

LOWER_PERCENTILE = 2.5
UPPER_PERCENTILE = 97.5


def bootstrap_means(
    values: np.ndarray, draws: int, rng: np.random.Generator
) -> np.ndarray:
    """draws means of values resampled with replacement (kept, so a caller
    can combine draws across groups before taking percentiles).

    Inputs: values (n,), n >= 1; draws (>= 1); rng (advanced).
    Output: float64 (draws,). Side effects: advances rng.
    Exceptions: none (the caller guarantees n >= 1 and draws >= 1).

    Example:
        >>> bootstrap_means(np.array([0.8, 0.9]), 3, np.random.default_rng(0))
        array([0.85, 0.9 , 0.85])
    """
    picks = rng.integers(0, len(values), size=(draws, len(values)))
    return values[picks].mean(axis=1)


def percentile_interval(draw_means: np.ndarray) -> tuple[float, float]:
    """The 2.5th and 97.5th percentiles of draw_means: a 95% interval.

    Inputs: draw_means (draws,), non-empty. Output: (lower, upper).
    Side effects: none. Exceptions: none.

    Example:
        >>> percentile_interval(np.linspace(0, 1, 401))
        (0.025, 0.975)
    """
    lower, upper = np.percentile(draw_means, [LOWER_PERCENTILE, UPPER_PERCENTILE])
    return float(lower), float(upper)


def bootstrap_interval(
    values: np.ndarray, draws: int, rng: np.random.Generator
) -> tuple[float, float]:
    """The 95% percentile bootstrap interval of values' mean:
    percentile_interval(bootstrap_means(values, draws, rng)).

    Inputs: values (n,), n >= 1; draws (>= 1); rng (advanced).
    Output: (lower, upper). Side effects: advances rng.
    Exceptions: ValueError if values is empty or draws < 1.

    Example:
        >>> bootstrap_interval(np.array([0.8, 0.9, 0.7]), 1000, np.random.default_rng(0))
        (0.733, 0.867)
    """
    if len(values) == 0 or draws < 1:
        raise ValueError(
            f"need values and draws >= 1, got {len(values)} values, {draws} draws"
        )
    return percentile_interval(bootstrap_means(values, draws, rng))
