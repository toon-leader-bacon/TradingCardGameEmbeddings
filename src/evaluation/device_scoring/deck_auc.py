"""Same-deck retrieval AUC on the device, in four views.

For an anchor card in a deck: the probability that a deck-mate is closer
(cosine) to it than a negative, ties counted 1/2 (Mann-Whitney); 0.5 is
chance. Anchors average into a deck's AUC. A view chooses which members
anchor, which are mates and which rows are negatives (DeckAucView).

anchor_aucs is the project's one definition of the per-anchor statistic;
the offline DeckRetrievalAuc calls it too.
"""

from enum import StrEnum
from typing import NamedTuple, assert_never

import torch

from src.evaluation.device_scoring.scoring_sets import ScoringDecks, ScoringRows

# Cosine entries (anchors x rows) per chunk. anchor_aucs holds about ten
# [a, n] work tensors at once (cosines, masks, the sorted copy and its
# int64 indices, two int64 search results), so 2^22 entries is roughly
# 0.2 GB at float32, whatever the game's size
_CHUNK_ENTRIES = 1 << 22
# Upper counts of the [a, n] work tensors deck_aucs and anchor_aucs hold at
# once, by element type: float (cosines, the +inf fill, the masked copy,
# the sorted values, two for wins), int64 (sort indices, two search
# results, their difference) and bool (membership, own, mates, negatives,
# two temporaries). deck_auc_work_bytes is the one estimate from them;
# change it with anchor_aucs.
_FLOAT_WORK_TENSORS = 6
_INT64_WORK_TENSORS = 4
_BOOL_WORK_TENSORS = 6


class DeckAucView(StrEnum):
    """Which deck members anchor, which are mates, which rows are negatives.

    ALL: every member anchors; mates are its other members; negatives are
        the negative pool minus the deck.
    HELDOUT_ANCHOR: as ALL, but only non-TRAIN-tier members anchor (cards
        no training example held: cold start).
    TRAIN_TIER: anchors, mates and negatives all TRAIN-tier rows (an AUC
        untouched by where untrained cards sit).
    PLAYED: as ALL, but negatives limited to played rows (cards some
        TRAIN deck plays), so "never played" is not what separates them.
    """

    ALL = "all"
    HELDOUT_ANCHOR = "heldout_anchor"
    TRAIN_TIER = "train_tier"
    PLAYED = "played"


def anchor_aucs(
    cosines: torch.Tensor, mates: torch.Tensor, negatives: torch.Tensor
) -> torch.Tensor:
    """Each anchor's Mann-Whitney AUC: over every (mate, negative) pair, 1
    when the mate's cosine is higher, 1/2 on a tie, 0 otherwise, divided by
    the pair count.

    Per anchor the negatives' cosines are sorted once (non-negatives set
    to +inf, so they sort last and are never below a finite cosine) and
    every mate's wins and ties counted by torch.searchsorted: about a x n
    log n. Runs in cosines' dtype and device.

    Inputs: cosines float [a, n] (anchor i's cosine to every row); mates,
        negatives bool [a, n], disjoint, the anchor's own column in
        neither.
    Output: float [a], cosines' dtype; NaN for an anchor with no mate or
        no negative.
    Side effects: none.
    Exceptions: ValueError if the three shapes differ or the masks are not
        bool.

    Example:
        >>> anchor_aucs(unit[anchors] @ unit.T, mates, negatives)
        tensor([0.91, 0.84, 0.88])
    """
    # Validate inputs: aligned [a, n] tensors, bool masks
    _require_anchor_inputs(cosines, mates, negatives)

    # Each anchor's negatives in ascending order; everything else last
    infinity = torch.full_like(cosines, float("inf"))
    sorted_negatives = torch.where(negatives, cosines, infinity).sort(dim=1).values

    # Every column's wins (negatives below) and ties against them
    below = torch.searchsorted(sorted_negatives, cosines.contiguous(), side="left")
    at_or_below = torch.searchsorted(
        sorted_negatives, cosines.contiguous(), side="right"
    )
    wins = below.to(cosines.dtype) + 0.5 * (at_or_below - below).to(cosines.dtype)

    # Only the mates' columns count; divide by the pairs
    mate_wins = torch.where(mates, wins, torch.zeros_like(wins)).sum(dim=1)
    pairs = mates.sum(dim=1).to(cosines.dtype) * negatives.sum(dim=1).to(cosines.dtype)
    return _divided_or_nan(mate_wins, pairs)


class ViewMasks(NamedTuple):
    """One view's row roles, each bool [n]: anchor_rows may anchor,
    mate_rows may be a mate, negative_rows may be a negative (before the
    anchor's own deck is taken out)."""

    anchor_rows: torch.Tensor
    mate_rows: torch.Tensor
    negative_rows: torch.Tensor


def view_masks(rows: ScoringRows, view: DeckAucView) -> ViewMasks:
    """The one definition of what each DeckAucView means, as row masks.

    Inputs: rows, view. Output: ViewMasks on rows' device.
    Side effects: none. Exceptions: none.

    Example:
        >>> view_masks(rows, DeckAucView.PLAYED).negative_rows.sum()
        tensor(812)
    """
    every_row = torch.ones_like(rows.negative_pool)
    match view:
        case DeckAucView.ALL:
            return ViewMasks(every_row, every_row, rows.negative_pool)
        case DeckAucView.HELDOUT_ANCHOR:
            return ViewMasks(~rows.train_tier, every_row, rows.negative_pool)
        case DeckAucView.TRAIN_TIER:
            train = rows.train_tier
            return ViewMasks(train, train, rows.negative_pool & train)
        case DeckAucView.PLAYED:
            return ViewMasks(every_row, every_row, rows.negative_pool & rows.played)
        case _:
            assert_never(view)


def deck_aucs(
    unit: torch.Tensor, decks: ScoringDecks, rows: ScoringRows, view: DeckAucView
) -> torch.Tensor:
    """Each deck's mean anchor AUC in view.

    Every member entry is processed, in chunks of about
    _CHUNK_ENTRIES / n entries: one cosine block [a, n] per chunk, each
    entry's mate and negative masks from its deck (decks.padded) and the
    view's masks, then anchor_aucs; an entry the view does not let anchor
    adds nothing. Per-deck sums of the finite anchor AUCs and their counts
    accumulate on the device. Loop bounds are host ints fixed at the
    decks' construction, and no mask is used to index, so nothing is read
    back from the device.

    Inputs: unit (float [n, D], unit-length rows in the decks' row space),
        decks, rows (same row space and device), view.
    Output: float [g], unit's dtype; NaN for a deck with no anchor in the
        view that has both a mate and a negative.
    Side effects: none (no host read).
    Exceptions: ValueError if unit's row count differs from rows.row_count.

    Example:
        >>> deck_aucs(unit, decks, rows, DeckAucView.HELDOUT_ANCHOR)
        tensor([0.81, nan, 0.77])
    """
    sums = torch.zeros(decks.deck_count, dtype=unit.dtype, device=unit.device)
    counts = torch.zeros_like(sums)

    # Validate inputs: the embeddings cover the rows
    _require_unit_rows(unit, rows)
    masks = view_masks(rows, view)

    # Each chunk of member entries: cosines, masks, AUCs, per-deck sums
    chunk_size = max(1, _CHUNK_ENTRIES // rows.row_count)
    for start in range(0, decks.member_count, chunk_size):
        stop = min(start + chunk_size, decks.member_count)
        anchors = decks.members[start:stop]
        owners = decks.member_decks[start:stop]
        in_deck = _deck_membership(decks.padded[owners], rows.row_count)
        mates, negatives = _anchor_masks(anchors, in_deck, masks)
        aucs = anchor_aucs(unit[anchors] @ unit.T, mates, negatives)
        _add_finite_by_deck(sums, counts, aucs, owners)
    return _divided_or_nan(sums, counts)


def deck_auc_work_bytes(
    row_count: int,
    member_count: int,
    widest_deck: int,
    width: int,
    element_size: int,
) -> int:
    """An upper estimate of the device bytes one deck_aucs call holds at
    once beyond its inputs, from shapes: one chunk's work tensors (a = the
    chunk's member entries), never the whole game's: the [a, n] ones by
    element type, the anchors' rows [a, D] and their decks' padded rows
    and membership columns (two int64 [a, k_max]).

    Inputs: row_count (n, >= 1), member_count (decks.member_count),
        widest_deck (k_max, decks.padded's width), width (D),
        element_size (bytes per element of unit's float type).
    Output: int (bytes; 0 without members). Side effects: none.
    Exceptions: none.

    Example:
        >>> deck_auc_work_bytes(30_000, 500_000, 100, 256, 4) // 2**20
        246
    """
    if member_count == 0:
        return 0
    anchors = min(member_count, max(1, _CHUNK_ENTRIES // row_count))
    per_entry = (
        _FLOAT_WORK_TENSORS * element_size
        + _INT64_WORK_TENSORS * 8
        + _BOOL_WORK_TENSORS
    )
    per_anchor = (row_count + 1) * per_entry
    per_anchor += width * element_size + 2 * widest_deck * 8
    return anchors * per_anchor


def _require_anchor_inputs(
    cosines: torch.Tensor, mates: torch.Tensor, negatives: torch.Tensor
) -> None:
    """Private helper - single consumer is anchor_aucs.

    Inputs: cosines, mates, negatives. Output: none. Side effects: none.
    Exceptions: ValueError if the shapes differ, cosines is not 2-D, or a
        mask is not bool.
    """
    if (
        cosines.dim() != 2
        or mates.shape != cosines.shape
        or negatives.shape != cosines.shape
    ):
        raise ValueError(
            f"cosines, mates and negatives must share one [a, n] shape, got "
            f"{tuple(cosines.shape)}, {tuple(mates.shape)}, {tuple(negatives.shape)}"
        )
    if mates.dtype != torch.bool or negatives.dtype != torch.bool:
        raise ValueError(
            f"mates and negatives must be bool, got {mates.dtype}, {negatives.dtype}"
        )


def _require_unit_rows(unit: torch.Tensor, rows: ScoringRows) -> None:
    """Private helper - single consumer is deck_aucs.

    Inputs: unit, rows. Output: none. Side effects: none.
    Exceptions: ValueError unless unit is 2-D with rows.row_count rows.
    """
    if unit.dim() != 2 or unit.shape[0] != rows.row_count:
        raise ValueError(
            f"{rows.game.value} embeddings are {tuple(unit.shape)}, want "
            f"[{rows.row_count} rows, D]"
        )


def _deck_membership(padded: torch.Tensor, row_count: int) -> torch.Tensor:
    """Private helper - single consumer is deck_aucs. bool [a, n]: row r is
    in anchor i's deck.

    Inputs: padded (int64 [a, k_max], -1 = padding), row_count (n).
    Output: bool [a, n]. Side effects: none. Exceptions: none.
    """
    # Padding (-1) is sent to an extra column, dropped after the scatter
    result = torch.zeros(
        (padded.shape[0], row_count + 1), dtype=torch.bool, device=padded.device
    )
    columns = torch.where(padded >= 0, padded, torch.full_like(padded, row_count))
    result.scatter_(1, columns, True)
    return result[:, :row_count]


def _anchor_masks(
    anchors: torch.Tensor, in_deck: torch.Tensor, masks: ViewMasks
) -> tuple[torch.Tensor, torch.Tensor]:
    """Private helper - single consumer is deck_aucs. Mates: the deck's
    other members the view allows; negatives: the view's negative rows
    outside the deck. A row the view does not let anchor gets no mate, so
    its AUC is NaN and adds nothing.

    Inputs: anchors (int64 [a], each entry's row), in_deck (bool [a, n]),
        masks (the view's).
    Output: (mates bool [a, n], negatives bool [a, n]), disjoint, the
        anchor's own column off. Side effects: none. Exceptions: none.
    """
    own = torch.zeros_like(in_deck)
    own.scatter_(1, anchors.unsqueeze(1), True)
    can_anchor = masks.anchor_rows.index_select(0, anchors).unsqueeze(1)
    mates = in_deck & ~own & masks.mate_rows.unsqueeze(0) & can_anchor
    negatives = ~in_deck & masks.negative_rows.unsqueeze(0)
    return mates, negatives


def _add_finite_by_deck(
    sums: torch.Tensor, counts: torch.Tensor, aucs: torch.Tensor, owners: torch.Tensor
) -> None:
    """Private helper - single consumer is deck_aucs. Add each finite
    anchor AUC into its deck's sum and count.

    Inputs: sums, counts (float [g], mutated), aucs (float [a], NaN
        allowed), owners (int64 [a]).
    Output: none. Side effects: updates sums and counts in place.
    Exceptions: none.
    """
    finite = torch.isfinite(aucs)
    sums.index_add_(0, owners, torch.where(finite, aucs, torch.zeros_like(aucs)))
    counts.index_add_(0, owners, finite.to(counts.dtype))


def _divided_or_nan(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """Private helper - consumers are anchor_aucs and deck_aucs.
    numerator / denominator, NaN where the denominator is 0.

    Inputs: two float tensors of one shape. Output: float tensor.
    Side effects: none. Exceptions: none.
    """
    nan = torch.full_like(numerator, float("nan"))
    safe = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    return torch.where(denominator > 0, numerator / safe, nan)
