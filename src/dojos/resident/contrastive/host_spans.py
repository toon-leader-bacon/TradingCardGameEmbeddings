"""Host-side helpers over CSR spans (offsets into a flat array), shared
by the contrastive tables built on the host: deck coverage, staple
frequencies and neighbour lists. The device-side counterpart is
distinct_draws.padded_spans.

- span_positions: every position of a set of spans, flattened.
- entry_capped_blocks: consecutive runs of spans holding about a budget
  of positions each, so per-position temporaries stay bounded.
"""

from collections.abc import Iterator

import numpy as np

# Default positions per block for entry_capped_blocks: 16M int64
# positions (128 MiB per temporary)
DEFAULT_BLOCK_ENTRIES = 1 << 24


def span_positions(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """The positions [starts[i], starts[i] + lengths[i]) of every span i,
    concatenated in span order.

    Inputs: starts, lengths (int64 [n], lengths >= 0).
    Output: int64 [sum(lengths)]. Side effects: none. Exceptions: none.

    Example:
        >>> span_positions(np.array([0, 5]), np.array([2, 3])).tolist()
        [0, 1, 5, 6, 7]
    """
    firsts = np.cumsum(lengths) - lengths
    return np.repeat(starts - firsts, lengths) + np.arange(
        int(lengths.sum()), dtype=np.int64
    )


def entry_capped_blocks(
    lengths: np.ndarray, max_entries: int = DEFAULT_BLOCK_ENTRIES
) -> Iterator[slice]:
    """Consecutive slices of the spans, each holding about max_entries
    positions (a single span longer than that is a block of its own).

    Inputs: lengths (int64 [n]), max_entries (>= 1).
    Output: iterator of slice into the spans, covering [0, n) in order.
    Side effects: none. Exceptions: none.

    Example:
        >>> list(entry_capped_blocks(np.array([2, 2, 2]), 4))
        [slice(0, 2, None), slice(2, 3, None)]
    """
    ends = np.cumsum(lengths)
    total = int(ends[-1]) if len(ends) else 0
    budgets = np.arange(max_entries, total, max_entries)
    edges = np.unique(
        np.concatenate(([0], np.searchsorted(ends, budgets) + 1, [len(lengths)]))
    )
    for first, last in zip(edges[:-1], edges[1:]):
        yield slice(int(first), int(last))
