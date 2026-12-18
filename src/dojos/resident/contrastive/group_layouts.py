"""The pooled group styles' layouts (UnitLayout Strategies for
PooledUnitsStyle). Each takes a [G, k] draw of distinct entries per
block row (a deck's), shuffles every block row (the draw's slot order
is not a uniform permutation), and lays it out as groups that attend
together. The examples below use decks A and B.

- MissingCardLayout (k >= 2): per deck, one card out and the other
  k - 1 as a slice: [a2 a3 a4] -> context_A, [a1] -> card_A alone.
  Units are the G slice means and the G lone cards; a context's positive
  is the card missing from it (and any deck missing the same card), both
  directions; contexts are never compared with contexts, nor cards with
  cards. The slice never holds the missing card (entries are distinct).
- CrossSliceCardLayout (even k): two disjoint slices of k / 2 per deck.
  Units are the cards; a card's positives are the other slice's cards,
  its own slice's are ignored, as is the same card elsewhere.
- SliceMatchLayout (even k): the same slices; units are the slice
  means; the deck's other slice is the positive, and a slice of exactly
  the same cards elsewhere is ignored.
- CardInContextsLayout (odd k >= 3): one anchor fronting two disjoint
  slices of (k - 1) / 2 others, [a1 a2 a3] and [a1 a4 a5]; units are
  the anchor's two outputs, each the other's positive, the same anchor
  card elsewhere ignored. An evaluation-leaning style: attention that
  ignores context wins it outright.

A unit's position inside its group (an anchor first, a lone card in a
group of its own) leaks nothing: encoders are permutation-equivariant
within a group.
"""

import torch
from torch import Tensor

from src.dojos.resident.contrastive.distinct_draws import row_shuffles
from src.dojos.resident.contrastive.pair_objectives import PairMasks
from src.dojos.resident.contrastive.pooled_units_style import LaidOutGroups, UnitTask


class MissingCardLayout:
    """Satisfies UnitLayout: a slice per deck and its missing card."""

    def rows_per_block(self, per_group: int) -> int:
        """See UnitLayout: k (k - 1 slice cards and the missing one).

        Example:
            >>> MissingCardLayout().rows_per_block(9)
            9
        """
        return per_group

    def require_per_group(self, per_group: int) -> None:
        """See UnitLayout: k >= 2.

        Example:
            >>> MissingCardLayout().require_per_group(9)
        """
        if per_group < 2:
            raise ValueError(f"missing card needs per_group >= 2, got {per_group}")

    def laid_out(self, rows: Tensor, generator: torch.Generator) -> LaidOutGroups:
        """See UnitLayout: G slices of k - 1, then G lone cards.

        Example:
            >>> MissingCardLayout().laid_out(rows, generator).sizes
            (2, 2, 1, 1)
        """
        groups, per_group = rows.shape
        slice_size = per_group - 1
        shuffled = shuffled_block_rows(rows, generator)
        missing, slices = shuffled[:, 0], shuffled[:, 1:]

        # The slices, then the missing cards, each its own group
        order_rows = torch.cat([slices.reshape(-1), missing])
        sizes = (slice_size,) * groups + (1,) * groups

        # Units: each slice's mean, then each lone card
        members, weights = _missing_card_units(groups, slice_size, rows.device)
        masks = _missing_card_masks(missing)
        return LaidOutGroups(order_rows, sizes, UnitTask(members, weights, masks))


class CrossSliceCardLayout:
    """Satisfies UnitLayout: two slices per deck, cards matched across."""

    def rows_per_block(self, per_group: int) -> int:
        """See UnitLayout: k.

        Example:
            >>> CrossSliceCardLayout().rows_per_block(8)
            8
        """
        return per_group

    def require_per_group(self, per_group: int) -> None:
        """See UnitLayout: an even k >= 2.

        Example:
            >>> CrossSliceCardLayout().require_per_group(8)
        """
        _require_even(per_group, "cross-slice card match")

    def laid_out(self, rows: Tensor, generator: torch.Generator) -> LaidOutGroups:
        """See UnitLayout: 2G slices of k / 2; every card a unit.

        Example:
            >>> CrossSliceCardLayout().laid_out(rows, generator).sizes
            (4, 4, 4, 4)
        """
        order_rows, sizes = two_slices(rows, generator)
        count = int(order_rows.shape[0])
        members = torch.arange(count, device=rows.device).unsqueeze(1)
        weights = torch.ones((count, 1), device=rows.device)
        masks = _cross_slice_masks(order_rows, rows.shape[1])
        return LaidOutGroups(order_rows, sizes, UnitTask(members, weights, masks))


class SliceMatchLayout:
    """Satisfies UnitLayout: two slices per deck, slices matched."""

    def rows_per_block(self, per_group: int) -> int:
        """See UnitLayout: k.

        Example:
            >>> SliceMatchLayout().rows_per_block(8)
            8
        """
        return per_group

    def require_per_group(self, per_group: int) -> None:
        """See UnitLayout: an even k >= 2.

        Example:
            >>> SliceMatchLayout().require_per_group(8)
        """
        _require_even(per_group, "slice match")

    def laid_out(self, rows: Tensor, generator: torch.Generator) -> LaidOutGroups:
        """See UnitLayout: 2G slices of k / 2; every slice's mean a unit.

        Example:
            >>> SliceMatchLayout().laid_out(rows, generator).task.members.shape
            torch.Size([4, 4])
        """
        order_rows, sizes = two_slices(rows, generator)
        slice_size = rows.shape[1] // 2
        slices = order_rows.reshape(-1, slice_size)
        members = torch.arange(int(order_rows.shape[0]), device=rows.device)
        members = members.reshape(-1, slice_size)
        weights = torch.full(members.shape, 1.0 / slice_size, device=rows.device)
        masks = _paired_unit_masks(_same_multisets(slices))
        return LaidOutGroups(order_rows, sizes, UnitTask(members, weights, masks))


class CardInContextsLayout:
    """Satisfies UnitLayout: one anchor in two contexts per deck."""

    def rows_per_block(self, per_group: int) -> int:
        """See UnitLayout: k + 1 (the anchor appears twice).

        Example:
            >>> CardInContextsLayout().rows_per_block(15)
            16
        """
        return per_group + 1

    def require_per_group(self, per_group: int) -> None:
        """See UnitLayout: an odd k >= 3.

        Example:
            >>> CardInContextsLayout().require_per_group(15)
        """
        if per_group < 3 or per_group % 2 == 0:
            raise ValueError(
                f"card in contexts needs an odd per_group >= 3, got {per_group}"
            )

    def laid_out(self, rows: Tensor, generator: torch.Generator) -> LaidOutGroups:
        """See UnitLayout: 2G slices of (k + 1) / 2, each fronted by its
        deck's anchor; the anchors' outputs are the units.

        Example:
            >>> CardInContextsLayout().laid_out(rows, generator).sizes
            (2, 2, 2, 2)
        """
        groups, per_group = rows.shape
        slice_size = (per_group + 1) // 2
        shuffled = shuffled_block_rows(rows, generator)
        anchors = shuffled[:, :1]

        # Per deck: [anchor, first others], [anchor, second others]
        first = torch.cat([anchors, shuffled[:, 1:slice_size]], dim=1)
        second = torch.cat([anchors, shuffled[:, slice_size:]], dim=1)
        order_rows = torch.stack([first, second], dim=1).reshape(-1)
        sizes = (slice_size,) * (2 * groups)

        # Units: each slice's first position (its anchor)
        starts = torch.arange(2 * groups, device=rows.device) * slice_size
        members = starts.unsqueeze(1)
        weights = torch.ones((2 * groups, 1), device=rows.device)
        anchor_rows = anchors.squeeze(1).repeat_interleave(2)
        masks = _paired_unit_masks(anchor_rows.unsqueeze(1) == anchor_rows.unsqueeze(0))
        return LaidOutGroups(order_rows, sizes, UnitTask(members, weights, masks))


def shuffled_block_rows(rows: Tensor, generator: torch.Generator) -> Tensor:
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


def two_slices(
    rows: Tensor, generator: torch.Generator
) -> tuple[Tensor, tuple[int, ...]]:
    """Each block row shuffled and cut into two slices of k / 2: the
    order rows (deck after deck, its first slice then its second) and
    the 2G group sizes.

    Inputs: rows (int64 [G, k], k even), generator.
    Output: (int64 [G * k], sizes). Side effects: advances generator.
    Exceptions: none.

    Example:
        >>> two_slices(torch.tensor([[1, 2, 3, 4]]), generator)[1]
        (2, 2)
    """
    groups, per_group = rows.shape
    shuffled = shuffled_block_rows(rows, generator)
    return shuffled.reshape(-1), (per_group // 2,) * (2 * groups)


def _require_even(per_group: int, style: str) -> None:
    """Raise unless per_group is even and >= 2.

    Private helper - callers are the two slice layouts' require_per_group.
    Inputs: per_group, style (its name, for the message). Output: none.
    Side effects: none. Exceptions: ValueError.
    """
    if per_group < 2 or per_group % 2:
        raise ValueError(f"{style} needs an even per_group >= 2, got {per_group}")


def _missing_card_units(
    groups: int, slice_size: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Members and weights of missing card's units: G slice means (the
    slices fill the first G * slice_size positions), then G lone cards
    (one position each, the rest of the row zero-weight filler).

    Private helper - single caller is MissingCardLayout.laid_out.
    Inputs: groups (G), slice_size (k - 1 >= 1), device.
    Output: (int64 [2G, slice_size], float32 [2G, slice_size]).
    Side effects: allocates on device. Exceptions: none.
    """
    slices = torch.arange(groups * slice_size, device=device).reshape(groups, -1)
    cards = torch.zeros((groups, slice_size), dtype=torch.int64, device=device)
    cards[:, 0] = groups * slice_size + torch.arange(groups, device=device)
    slice_weights = torch.full((groups, slice_size), 1.0 / slice_size, device=device)
    card_weights = torch.zeros((groups, slice_size), device=device)
    card_weights[:, 0] = 1.0
    return torch.cat([slices, cards]), torch.cat([slice_weights, card_weights])


def _missing_card_masks(missing: Tensor) -> PairMasks:
    """Masks over [contexts, cards] (2G units): context i and card j are
    positive when their decks miss the same card (i's own card always);
    every context-context and card-card pair is ignored.

    Private helper - single caller is MissingCardLayout.laid_out.
    Inputs: missing (int64 [G]). Output: PairMasks [2G, 2G].
    Side effects: device work. Exceptions: none.
    """
    groups = int(missing.shape[0])
    keys = torch.cat([missing, missing])
    sides = torch.arange(2 * groups, device=missing.device) >= groups
    same_side = sides.unsqueeze(1) == sides.unsqueeze(0)
    positive = ~same_side & (keys.unsqueeze(1) == keys.unsqueeze(0))
    return PairMasks(positive.to(torch.float32), same_side)


def _cross_slice_masks(order_rows: Tensor, per_group: int) -> PairMasks:
    """Masks over every card of two_slices' order: positives are the
    pairs of one deck in different slices; ignored are pairs of one
    slice (the diagonal included) and the same card in another deck.

    Private helper - single caller is CrossSliceCardLayout.laid_out.
    Inputs: order_rows (int64 [G * k]), per_group (k).
    Output: PairMasks [G k, G k]. Side effects: device work.
    Exceptions: none.
    """
    positions = torch.arange(int(order_rows.shape[0]), device=order_rows.device)
    blocks = positions // per_group
    slices = positions // (per_group // 2)
    same_block = blocks.unsqueeze(1) == blocks.unsqueeze(0)
    same_slice = slices.unsqueeze(1) == slices.unsqueeze(0)
    positive = same_block & ~same_slice
    same_card = order_rows.unsqueeze(1) == order_rows.unsqueeze(0)
    ignored = same_slice | (same_card & ~positive)
    return PairMasks(positive.to(torch.float32), ignored)


def _paired_unit_masks(same_identity: Tensor) -> PairMasks:
    """Masks over 2G units laid out in deck pairs (units 2g and 2g + 1
    are deck g's): each unit's partner is its positive; ignored are the
    diagonal and other pairs of the same identity.

    Private helper - callers are SliceMatchLayout and
    CardInContextsLayout.laid_out.
    Inputs: same_identity (bool [2G, 2G]). Output: PairMasks.
    Side effects: device work. Exceptions: none.
    """
    count = int(same_identity.shape[0])
    units = torch.arange(count, device=same_identity.device)
    itself = units.unsqueeze(1) == units.unsqueeze(0)
    blocks = units // 2
    positive = (blocks.unsqueeze(1) == blocks.unsqueeze(0)) & ~itself
    ignored = itself | (same_identity & ~positive)
    return PairMasks(positive.to(torch.float32), ignored)


def _same_multisets(slices: Tensor) -> Tensor:
    """Whether two slices hold the same cards, in any order.

    Private helper - single caller is SliceMatchLayout.laid_out.
    Inputs: slices (int64 [m, s]). Output: bool [m, m].
    Side effects: device work ([m, m, s] temporary). Exceptions: none.
    """
    ordered = slices.sort(dim=1).values
    return (ordered.unsqueeze(1) == ordered.unsqueeze(0)).all(dim=2)
