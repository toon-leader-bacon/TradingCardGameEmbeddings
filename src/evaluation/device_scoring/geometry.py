"""Label-free and label-using geometry of one game's embeddings, on the
device: leave-one-out nearest label centroid, variance shares and
effective rank, mean cosine. Each reads only the rows an int64 index
tensor selects (GameScoringSet derives them once), so none indexes by a
mask. Only the SVD in variance_shares waits on the device (torch's
svdvals synchronises on CUDA and ROCm); the rest read nothing back.

These are the one definition of each statistic: the offline
LabelCompactness (nearest_centroid_accuracy, majority_baseline) and
EffectiveRank (variance_shares, effective_rank_of_shares) compute
through them. The offline label analyses sample cards (PerLabelCap); the
in-trainer and offline device drivers use every selected row. The
drivers score unit-length rows, so their effective_rank can differ a
little from EffectiveRank's on raw vectors.
"""

import torch

# A total variance at or below this fraction of the rows' raw energy is
# "no variance" (float rounding in the mean does not count as spread);
# EffectiveRank's tolerance
_RELATIVE_TOLERANCE = 1e-12


def nearest_centroid(
    unit: torch.Tensor, codes: torch.Tensor, label_count: int, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Leave-one-out nearest label centroid over the selected rows: the
    share of rows whose nearest label centroid (squared Euclidean on unit
    vectors) is their own label's, their own centroid computed without
    them. Rows of a label with one selected row have no such centroid and
    are left out, as in LabelCompactness.

    Inputs: unit (float [n, D], unit-length rows), codes (int64 [n], -1 =
        no label), label_count (labels, > every code), rows (int64 [r], the
        rows to score, every one labelled); all on one device.
    Output: (accuracy, majority_baseline), 0-d tensors of unit's dtype;
        both NaN when no label has two selected rows. majority_baseline is
        the largest such label's share of the scored rows.
    Side effects: none (no host read).
    Exceptions: none.

    Example:
        >>> accuracy, baseline = nearest_centroid(unit, column.codes, 9, labelled)
        >>> float(accuracy), float(baseline)
        (0.62, 0.18)
    """
    if rows.shape[0] < 2:
        return _nan_like(unit), _nan_like(unit)

    # The selected rows, their labels, per-label sums and counts
    vectors = unit.index_select(0, rows)
    labels = codes.index_select(0, rows)
    sums, counts = _label_sums_and_counts(vectors, labels, label_count)

    # Distances to every centroid, the own label's left out of its centroid
    distances = _leave_one_out_distances(vectors, labels, sums, counts)

    # Accuracy and the majority baseline over rows whose label has a second
    scored = counts.index_select(0, labels) >= 2
    return _accuracy_and_majority(distances, labels, counts, scored)


def variance_shares(vectors: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Each principal direction's share of the selected rows' centered
    variance (squared singular values), largest first.

    Inputs: vectors (float [n, D]), rows (int64 [r], the rows to use).
    Output: float [min(r, D)], summing to 1; all NaN (length 1 when r < 2)
        with fewer than two rows or no variance (total at or below
        _RELATIVE_TOLERANCE * max(the rows' raw energy, 1)). Check for NaN
        before indexing past the first share.
    Side effects: one device synchronisation (svdvals). Exceptions: none.

    Example:
        >>> variance_shares(vectors, every_row)[:3]
        tensor([0.21, 0.12, 0.08])
    """
    if rows.shape[0] < 2:
        return _nan_like(vectors).reshape(1)
    selected = vectors.index_select(0, rows)
    centered = selected - selected.mean(dim=0, keepdim=True)
    energy = torch.linalg.svdvals(centered) ** 2
    return _shares_or_nan(energy, (selected**2).sum())


def effective_rank(vectors: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """exp(Shannon entropy) of the selected rows' variance shares, zero
    shares contributing nothing: how many directions the rows really use.

    Inputs: vectors (float [n, D]), rows (int64 [r]).
    Output: 0-d tensor of vectors' dtype in [1, D]; NaN with fewer than
        two rows or no variance.
    Side effects: one device synchronisation (variance_shares' SVD).
    Exceptions: none.

    Example:
        >>> float(effective_rank(unit, population_rows))
        41.7
    """
    return effective_rank_of_shares(variance_shares(vectors, rows))


def effective_rank_of_shares(shares: torch.Tensor) -> torch.Tensor:
    """exp(Shannon entropy) of variance shares: zero shares add nothing,
    and NaN shares (variance_shares' "no variance") give NaN.

    Inputs: shares (float [k], summing to 1, or all NaN).
    Output: 0-d tensor of shares' dtype. Side effects: none.
    Exceptions: none.

    Example:
        >>> float(effective_rank_of_shares(torch.tensor([0.5, 0.5])))
        2.0
    """
    terms = torch.where(
        shares == 0, torch.zeros_like(shares), shares * torch.log(shares)
    )
    return torch.exp(-terms.sum())


def mean_cosine(unit: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Mean cosine over the selected rows' distinct pairs, from the sum
    vector: (|sum|^2 - sum of |row|^2) / (k (k - 1)) for k rows, so a
    zero row (score_game leaves one at zero) is cosine 0 to every other.

    Inputs: unit (float [n, D], unit-length rows), rows (int64 [k]).
    Output: 0-d tensor of unit's dtype; NaN with fewer than two rows.
    Side effects: none (no host read). Exceptions: none.

    Example:
        >>> float(mean_cosine(unit, population_rows))
        0.21
    """
    count = rows.shape[0]
    if count < 2:
        return _nan_like(unit)
    selected = unit.index_select(0, rows)
    total = selected.sum(dim=0)
    return (total @ total - (selected**2).sum()) / (count * (count - 1))


def nearest_centroid_work_bytes(
    row_count: int, label_count: int, width: int, element_size: int
) -> int:
    """An upper estimate of the device bytes one nearest_centroid call
    holds at once beyond its inputs, from shapes: up to five [r, D]
    tensors (the selected rows, the own sums, the left-out centroids, the
    differences and their squares), four [r, L] distance tensors and the
    [L, D] sums and centroids.

    Inputs: row_count (r, the labelled rows), label_count (L), width (D),
        element_size (bytes per element of unit's float type).
    Output: int (bytes; 0 with fewer than two rows). Side effects: none.
    Exceptions: none.

    Example:
        >>> nearest_centroid_work_bytes(10_000, 20, 256, 4) // 2**20
        51
    """
    if row_count < 2:
        return 0
    elements = 5 * row_count * width + 4 * row_count * label_count
    elements += 2 * label_count * width
    return elements * element_size + 8 * row_count


def effective_rank_work_bytes(row_count: int, width: int, element_size: int) -> int:
    """An upper estimate of the device bytes one effective_rank call holds
    at once beyond its inputs, from shapes: the selected rows, their
    centered copy and their squares (three [r, D]), and the SVD's own
    copy and workspace (allowed two more [r, D] and a [D, D]).

    Inputs: row_count (r), width (D), element_size (bytes per element).
    Output: int (bytes; 0 with fewer than two rows). Side effects: none.
    Exceptions: none.

    Example:
        >>> effective_rank_work_bytes(10_000, 256, 4) // 2**20
        49
    """
    if row_count < 2:
        return 0
    return (5 * row_count * width + width * width) * element_size


def mean_cosine_work_bytes(row_count: int, width: int, element_size: int) -> int:
    """An upper estimate of the device bytes one mean_cosine call holds at
    once beyond its inputs: the selected rows and their squares (two
    [r, D]).

    Inputs: row_count (r), width (D), element_size (bytes per element).
    Output: int (bytes; 0 with fewer than two rows). Side effects: none.
    Exceptions: none.

    Example:
        >>> mean_cosine_work_bytes(10_000, 256, 4) // 2**20
        19
    """
    if row_count < 2:
        return 0
    return 2 * row_count * width * element_size


def _label_sums_and_counts(
    vectors: torch.Tensor, labels: torch.Tensor, label_count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Private helper - single consumer is nearest_centroid.

    Inputs: vectors [r, D], labels int64 [r] in [0, label_count),
        label_count. Output: (sums [L, D], counts [L], vectors' dtype).
    Side effects: none. Exceptions: none.
    """
    sums = torch.zeros(
        (label_count, vectors.shape[1]), dtype=vectors.dtype, device=vectors.device
    )
    sums.index_add_(0, labels, vectors)
    counts = torch.zeros(label_count, dtype=vectors.dtype, device=vectors.device)
    counts.index_add_(0, labels, torch.ones_like(labels, dtype=vectors.dtype))
    return sums, counts


def _leave_one_out_distances(
    vectors: torch.Tensor,
    labels: torch.Tensor,
    sums: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Private helper - single consumer is nearest_centroid. Squared
    distance from every row to every label centroid, the row's own label's
    centroid recomputed without it ((sum - row) / (count - 1)) where that
    label has a second row; labels with no row never win (+inf).

    Inputs: vectors [r, D], labels [r], sums [L, D], counts [L].
    Output: float [r, L]. Side effects: none. Exceptions: none.
    """
    # Every row to every centroid; a label with no row never wins
    safe_counts = torch.clamp(counts, min=1.0)
    centroids = sums / safe_counts.unsqueeze(1)
    # Exact differences, not cdist's matmul shortcut, so these distances and
    # the own-label ones below agree on near-ties in float32
    result = (
        torch.cdist(vectors, centroids, compute_mode="donot_use_mm_for_euclid_dist")
        ** 2
    )
    result = torch.where(
        counts.unsqueeze(0) > 0, result, torch.full_like(result, float("inf"))
    )

    # Each row's own label: its centroid without the row, where it has a second
    own_counts = counts.index_select(0, labels)
    own_sums = sums.index_select(0, labels) - vectors
    left_out = own_sums / torch.clamp(own_counts - 1, min=1.0).unsqueeze(1)
    own_distance = ((vectors - left_out) ** 2).sum(dim=1)
    current = result.gather(1, labels.unsqueeze(1)).squeeze(1)
    replaced = torch.where(own_counts >= 2, own_distance, current)
    return result.scatter(1, labels.unsqueeze(1), replaced.unsqueeze(1))


def _accuracy_and_majority(
    distances: torch.Tensor,
    labels: torch.Tensor,
    counts: torch.Tensor,
    scored: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Private helper - single consumer is nearest_centroid. Means over
    the scored rows by masked sums (no indexing by a mask).

    Inputs: distances [r, L], labels [r], counts [L], scored bool [r].
    Output: (accuracy, majority baseline), 0-d; NaN when none is scored.
    Side effects: none. Exceptions: none.
    """
    weight = scored.to(distances.dtype)
    scored_count = weight.sum()
    hits = (distances.argmin(dim=1) == labels).to(distances.dtype)
    accuracy = (hits * weight).sum() / scored_count
    majority = (
        torch.where(counts >= 2, counts, torch.zeros_like(counts)).max() / scored_count
    )
    nan = torch.full_like(accuracy, float("nan"))
    has_scored = scored_count > 0
    return torch.where(has_scored, accuracy, nan), torch.where(
        has_scored, majority, nan
    )


def _shares_or_nan(energy: torch.Tensor, raw_energy: torch.Tensor) -> torch.Tensor:
    """Private helper - single consumer is variance_shares. energy /
    energy.sum(), or all NaN when the total is at or below
    _RELATIVE_TOLERANCE * max(raw_energy, 1).

    Inputs: energy (float [k], >= 0), raw_energy (0-d).
    Output: float [k]. Side effects: none. Exceptions: none.
    """
    total = energy.sum()
    floor = _RELATIVE_TOLERANCE * torch.clamp(raw_energy, min=1.0)
    safe_total = torch.where(total > floor, total, torch.ones_like(total))
    return torch.where(
        total > floor, energy / safe_total, torch.full_like(energy, float("nan"))
    )


def _nan_like(reference: torch.Tensor) -> torch.Tensor:
    """Private helper - consumers are nearest_centroid, variance_shares
    and mean_cosine. Inputs: reference. Output: a 0-d NaN of its dtype and
    device. Side effects: none. Exceptions: none."""
    return torch.full((), float("nan"), dtype=reference.dtype, device=reference.device)
