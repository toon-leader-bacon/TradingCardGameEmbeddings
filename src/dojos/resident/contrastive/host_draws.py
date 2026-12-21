"""The device draws of distinct_draws.py in numpy, for the contrastive
drafters (plans/step_planner.md, "Contrastive drafters"): the same
distributions, drawn on the host from a numpy Generator. A numpy draw
never equals its torch form draw for draw; tests compare distributions.

- distinct_positions: uniform over k-subsets of [0, count) per row, by
  Floyd's algorithm vectorized over rows.
- weighted_distinct_columns: k distinct real columns of a padded [n, L]
  weight matrix, without replacement in proportion to the weights
  (exponential keys, the k largest by argpartition, so a row's columns
  come in no particular order).
- row_shuffles: a uniformly random permutation of every row's columns;
  shuffled_rows applies one to every row.
- padded_spans: CSR spans padded to a host width (host_spans.py holds
  the flattened forms).

Every function runs a fixed number of array operations (k steps for
Floyd), never a Python loop over rows.
"""

import numpy as np


def distinct_positions(
    counts: np.ndarray, k: int, generator: np.random.Generator
) -> np.ndarray:
    """k distinct positions in [0, counts[g]) for every g, uniform over
    k-subsets (Floyd: for step i, with j = counts - k + i, draw t uniform
    in [0, j]; take j if t is already chosen, else t).

    The order within a row is not a uniform permutation (later slots lean
    high): a layout that reads slot order shuffles.

    Inputs: counts (int64 [n], each >= k), k (>= 0), generator.
    Output: int64 [n, k]. Side effects: advances generator (k draws of
        n integers). Exceptions: none.

    Example:
        >>> distinct_positions(np.array([5, 3]), 2, np.random.default_rng(0)).shape
        (2, 2)
    """
    result = np.empty((len(counts), k), dtype=np.int64)
    for step in range(k):
        top = counts - k + step
        pick = generator.integers(0, top + 1)
        taken = (result[:, :step] == pick[:, None]).any(axis=1)
        result[:, step] = np.where(taken, top, pick)
    return result


def row_shuffles(rows: int, width: int, generator: np.random.Generator) -> np.ndarray:
    """A uniformly random permutation of [0, width) for each of rows rows
    (argsort of uniform keys).

    Inputs: rows, width (>= 0), generator.
    Output: int64 [rows, width]. Side effects: advances generator (one
        [rows, width] uniform draw). Exceptions: none.

    Example:
        >>> sorted(row_shuffles(1, 3, np.random.default_rng(0))[0].tolist())
        [0, 1, 2]
    """
    keys = generator.random((rows, width))
    return keys.argsort(axis=1).astype(np.int64)


def shuffled_rows(
    rows: np.ndarray, generator: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Each row of rows in a uniformly random order of its own, and the
    permutation used (column order[g, c] of row g went to place c).

    Inputs: rows ([n, w]), generator.
    Output: (shuffled [n, w], order int64 [n, w]).
    Side effects: advances generator (row_shuffles). Exceptions: none.

    Example:
        >>> sorted(shuffled_rows(np.array([[1, 2, 3]]), np.random.default_rng(0))[0][0])
        [1, 2, 3]
    """
    order = row_shuffles(rows.shape[0], rows.shape[1], generator)
    return np.take_along_axis(rows, order, axis=1), order


def padded_spans(
    starts: np.ndarray, lengths: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's span [starts, starts + lengths) padded to width: the
    positions (a padding slot repeats the row's start) and which slots
    are real.

    Inputs: starts, lengths (int64 [n], lengths <= width), width (>= 0).
    Output: (positions int64 [n, width], real bool [n, width]).
    Side effects: none. Exceptions: none.

    Example:
        >>> padded_spans(np.array([0, 5]), np.array([2, 3]), 3)[1].tolist()
        [[True, True, False], [True, True, True]]
    """
    columns = np.arange(width, dtype=np.int64)
    real = columns[None, :] < lengths[:, None]
    positions = np.where(real, starts[:, None] + columns[None, :], starts[:, None])
    return positions.astype(np.int64), real


def weighted_distinct_columns(
    weights: np.ndarray, real: np.ndarray, k: int, generator: np.random.Generator
) -> np.ndarray:
    """k distinct real columns of each row, drawn without replacement in
    proportion to weights (successive sampling), in no particular order.

    Inputs: weights (float32 [n, L], > 0 where real), real (bool [n, L],
        at least k True per row: the caller's guarantee), k (1 <= k <= L),
        generator.
    Output: int64 [n, k] column indices. Side effects: advances
        generator (one [n, L] exponential draw). Exceptions: none.

    Example:
        >>> real = np.ones((2, 4), dtype=bool)
        >>> rng = np.random.default_rng(0)
        >>> weighted_distinct_columns(np.ones((2, 4)), real, 2, rng).shape
        (2, 2)
    """
    exponential = generator.standard_exponential(weights.shape)
    keys = np.where(real, weights / exponential, -1.0)

    # The k largest keys per row (real keys are positive, padding -1)
    return np.argpartition(-keys, k - 1, axis=1)[:, :k].astype(np.int64)
