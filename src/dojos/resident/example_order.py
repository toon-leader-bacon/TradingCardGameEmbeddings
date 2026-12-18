"""A split's fixed example order and the ids a slice of it names.

example_order is a permutation seeded by the split and its example count
alone (no run or dojo seed): dojos with the same example list slice
alike, and a slice names the same examples in every process and run.
Slices are ranges of this order (ExampleSlice); slice_ids gives a
slice's ids ascending, which keeps gathers and per-game spans
contiguous.
"""

import numpy as np

from src.dojos.resident.stage_tier import ExampleSlice
from src.schema.splits import SPLIT_ORDER, Split

# Salts example_order apart from other seeded permutations
_ORDER_SALT = 0x51CE


def example_order(split: Split, count: int) -> np.ndarray:
    """A split's fixed example order: a permutation of [0, count) seeded
    by the split's position in SPLIT_ORDER and count alone.

    Inputs: split, count (>= 0). Output: int64 [count].
    Side effects: none. Exceptions: none.

    Example:
        >>> sorted(example_order(Split.TRAIN, 4))
        [0, 1, 2, 3]
    """
    rng = np.random.default_rng([_ORDER_SALT, SPLIT_ORDER.index(split), count])
    return rng.permutation(count).astype(np.int64)


def slice_ids(order: np.ndarray, example_slice: ExampleSlice) -> np.ndarray:
    """The example ids example_slice names in order, ascending.

    Inputs: order (example_order's), example_slice.
    Output: int64 [example_slice.length]. Side effects: none.
    Exceptions: ValueError for a slice outside the order or empty
        (ExampleSlice.require_within).

    Example:
        >>> slice_ids(example_order(Split.TRAIN, 10), ExampleSlice(0, 3))
        array([1, 4, 8])
    """
    example_slice.require_within(len(order))
    return np.sort(order[example_slice.start : example_slice.stop])
