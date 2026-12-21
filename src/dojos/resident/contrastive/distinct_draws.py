"""Drawing k distinct positions per block row on the device, shared by
the positive sources.

- distinct_positions: uniform over k-subsets of [0, count), by Floyd's
  algorithm run for every row at once (the deck source's plain draw).
- weighted_distinct_columns: k distinct columns of a padded [G, L]
  weight matrix without replacement, in proportion to the weights, by
  exponential keys: the k largest weight / E, E ~ Exp(1), padding below
  every real key (teacher neighbours; staple-thinned deck entries).
- row_shuffles: a uniformly random permutation of every row's columns;
  shuffled_block_rows applies one to every block row (group styles
  shuffle slots with it).
- padded_spans: CSR spans padded to a host width, the [G, L] layout
  weighted_distinct_columns draws from (host_spans.py is the host-side
  counterpart).

None reads a device value on the host.
"""

import torch


def distinct_positions(
    counts: torch.Tensor, k: int, generator: torch.Generator
) -> torch.Tensor:
    """k distinct positions in [0, counts[g]) for every g, uniform over
    k-subsets, by Floyd's algorithm vectorized over g: for step i, with
    j = counts - k + i, draw t uniform in [0, j]; take j if t is already
    chosen, else t.

    The subset is uniform, but the order within a row is not a uniform
    permutation (later slots lean high, and entries are tier-ordered): a
    style that reads slot order (missing card, odd one out) must shuffle.

    Inputs: counts (int64 [G], each >= k, on generator's device), k,
        generator.
    Output: int64 [G, k] on counts' device. Side effects: advances
        generator (k uniform draws of G). Exceptions: none.

    Example:
        >>> distinct_positions(torch.tensor([5, 3]), 2, generator).shape
        torch.Size([2, 2])
    """
    result = torch.empty((counts.shape[0], k), dtype=torch.int64, device=counts.device)
    for step in range(k):
        top = counts - k + step
        uniform = torch.rand(counts.shape, generator=generator, device=counts.device)
        # floor(u (top + 1)) is in [0, top]; the clamp guards float rounding
        pick = torch.minimum((uniform * (top + 1)).long(), top)
        taken = (result[:, :step] == pick.unsqueeze(1)).any(dim=1)
        result[:, step] = torch.where(taken, top, pick)
    return result


def row_shuffles(
    rows: int, width: int, generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    """A uniformly random permutation of [0, width) for each of rows
    rows (argsort of uniform keys).

    Inputs: rows, width (host ints), generator (on device), device.
    Output: int64 [rows, width]. Side effects: advances generator (one
        [rows, width] uniform draw). Exceptions: none.

    Example:
        >>> sorted(row_shuffles(1, 3, generator, cpu)[0].tolist())
        [0, 1, 2]
    """
    keys = torch.rand((rows, width), generator=generator, device=device)
    return keys.argsort(dim=1)


def padded_spans(
    starts: torch.Tensor, lengths: torch.Tensor, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's span [starts, starts + lengths) padded to width: the
    positions (a padding slot repeats the row's start, a valid index for
    any non-empty span) and which slots are real.

    Inputs: starts, lengths (int64 [G], lengths <= width), width (host
        int >= 0).
    Output: (positions int64 [G, width], real bool [G, width]).
    Side effects: device work. Exceptions: none.

    Example:
        >>> padded_spans(torch.tensor([0, 5]), torch.tensor([2, 3]), 3)[1]
        tensor([[True, True, False], [True, True, True]])
    """
    columns = torch.arange(width, device=starts.device)
    real = columns.unsqueeze(0) < lengths.unsqueeze(1)
    positions = torch.where(
        real,
        starts.unsqueeze(1) + columns.unsqueeze(0),
        starts.unsqueeze(1).expand(-1, width),
    )
    return positions, real


def weighted_distinct_columns(
    weights: torch.Tensor, real: torch.Tensor, k: int, generator: torch.Generator
) -> torch.Tensor:
    """k distinct real columns of each row, drawn without replacement in
    proportion to weights (successive sampling).

    Inputs: weights (float32 [G, L], > 0 where real), real (bool [G, L],
        at least k True per row: the caller's guarantee), k (>= 1),
        generator (on weights' device).
    Output: int64 [G, k] column indices. Side effects: advances
        generator (one [G, L] exponential draw). Exceptions: none.

    Example:
        >>> weighted_distinct_columns(torch.ones(2, 4), real, 2, generator).shape
        torch.Size([2, 2])
    """
    exponential = torch.empty(weights.shape, device=weights.device).exponential_(
        generator=generator
    )
    keys = torch.where(real, weights / exponential, torch.full_like(weights, -1.0))
    return keys.topk(k, dim=1).indices


def shuffled_block_rows(rows: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Each block row in a uniformly random order of its own.

    Inputs: rows ([G, k]), generator (on rows' device).
    Output: [G, k] (a new tensor). Side effects: advances generator (one
        [G, k] uniform draw). Exceptions: none.

    Example:
        >>> sorted(shuffled_block_rows(torch.tensor([[1, 2, 3]]), generator)[0].tolist())
        [1, 2, 3]
    """
    groups, width = rows.shape
    return rows.gather(1, row_shuffles(groups, width, generator, rows.device))
