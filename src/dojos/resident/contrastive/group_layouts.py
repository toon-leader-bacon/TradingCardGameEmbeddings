"""The pooled group styles' layouts (UnitLayout Strategies for
PooledUnitsStyle). Each takes a [G, k] draw of distinct entries per
block row (a deck's); the style shuffles every block row (the draw's
slot order is not a uniform permutation), and the layout arranges each
shuffled row as its example's groups, consecutive (example_columns,
example_groups), and builds the units over those example-major rows
(units_of): the host lays the rows out and the device task builds the
units. The examples below use decks A and B.

- MissingCardLayout (k >= 2): per deck, one card out and the other
  k - 1 as a slice: [a2 a3 a4] -> context_A, then [a1] -> card_A alone.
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

import numpy as np
import torch
from torch import Tensor

from src.dojos.resident.contrastive.contrastive_lessons import (
    PooledLessons,
    SliceMatchLessons,
    card_units,
)
from src.dojos.resident.contrastive.contrastive_style import LessonPlan, UnitRead
from src.dojos.resident.contrastive.pair_objectives import PairMasks
from src.schema.game_id import GameId
from src.dojos.resident.contrastive.pooled_units_style import UnitTask


class MissingCardLayout:
    """Satisfies UnitLayout: a slice per deck and its missing card."""

    def require_per_group(self, per_group: int) -> None:
        """See UnitLayout: k >= 2.

        Example:
            >>> MissingCardLayout().require_per_group(9)
        """
        if per_group < 2:
            raise ValueError(f"missing card needs per_group >= 2, got {per_group}")

    def example_columns(self, per_group: int) -> np.ndarray:
        """See UnitLayout: the slice (columns 1 to k - 1), then the
        missing card (column 0).

        Example:
            >>> MissingCardLayout().example_columns(3).tolist()
            [1, 2, 0]
        """
        return np.concatenate([np.arange(1, per_group), [0]]).astype(np.int64)

    def example_groups(self, per_group: int) -> tuple[int, ...]:
        """See UnitLayout: the slice, then the lone card.

        Example:
            >>> MissingCardLayout().example_groups(3)
            (2, 1)
        """
        return (per_group - 1, 1)

    def lesson_plan(self, per_group: int, game: GameId) -> LessonPlan:
        """See UnitLayout: the slice's deck, then the missing card (the example's last row)."""
        return PooledLessons(
            type(self).__name__, (UnitRead(True, 0), UnitRead(False, per_group - 1))
        )

    def units_of(self, arranged: Tensor) -> UnitTask:
        """See UnitLayout: the G slice means, then the G lone cards.

        Example:
            >>> MissingCardLayout().units_of(arranged).masks.positives.shape
            torch.Size([4, 4])
        """
        groups, per_group = arranged.shape
        members, weights = _missing_card_units(groups, per_group, arranged.device)
        return UnitTask(members, weights, _missing_card_masks(arranged[:, -1]))


class CrossSliceCardLayout:
    """Satisfies UnitLayout: two slices per deck, cards matched across."""

    def require_per_group(self, per_group: int) -> None:
        """See UnitLayout: an even k >= 2.

        Example:
            >>> CrossSliceCardLayout().require_per_group(8)
        """
        _require_even(per_group, "cross-slice card match")

    def example_columns(self, per_group: int) -> np.ndarray:
        """See UnitLayout: as shuffled (the first half one slice).

        Example:
            >>> CrossSliceCardLayout().example_columns(4).tolist()
            [0, 1, 2, 3]
        """
        return np.arange(per_group, dtype=np.int64)

    def example_groups(self, per_group: int) -> tuple[int, ...]:
        """See UnitLayout: two slices of k / 2.

        Example:
            >>> CrossSliceCardLayout().example_groups(4)
            (2, 2)
        """
        return (per_group // 2, per_group // 2)

    def lesson_plan(self, per_group: int, game: GameId) -> LessonPlan:
        """See UnitLayout: every card."""
        return PooledLessons(type(self).__name__, card_units(per_group))

    def units_of(self, arranged: Tensor) -> UnitTask:
        """See UnitLayout: every card a unit.

        Example:
            >>> CrossSliceCardLayout().units_of(arranged).members.shape
            torch.Size([8, 1])
        """
        rows = arranged.reshape(-1)
        count = int(rows.shape[0])
        members = torch.arange(count, device=rows.device).unsqueeze(1)
        weights = torch.ones((count, 1), device=rows.device)
        masks = _cross_slice_masks(rows, int(arranged.shape[1]))
        return UnitTask(members, weights, masks)


class SliceMatchLayout:
    """Satisfies UnitLayout: two slices per deck, slices matched."""

    def require_per_group(self, per_group: int) -> None:
        """See UnitLayout: an even k >= 2.

        Example:
            >>> SliceMatchLayout().require_per_group(8)
        """
        _require_even(per_group, "slice match")

    def example_columns(self, per_group: int) -> np.ndarray:
        """See UnitLayout: as shuffled.

        Example:
            >>> SliceMatchLayout().example_columns(4).tolist()
            [0, 1, 2, 3]
        """
        return np.arange(per_group, dtype=np.int64)

    def example_groups(self, per_group: int) -> tuple[int, ...]:
        """See UnitLayout: two slices of k / 2.

        Example:
            >>> SliceMatchLayout().example_groups(4)
            (2, 2)
        """
        return (per_group // 2, per_group // 2)

    def lesson_plan(self, per_group: int, game: GameId) -> LessonPlan:
        """See UnitLayout: the two slices' decks, keyed by their cards."""
        return SliceMatchLessons(type(self).__name__, per_group, game)

    def units_of(self, arranged: Tensor) -> UnitTask:
        """See UnitLayout: every slice's mean a unit.

        Example:
            >>> SliceMatchLayout().units_of(arranged).members.shape
            torch.Size([4, 2])
        """
        slice_size = int(arranged.shape[1]) // 2
        slices = arranged.reshape(-1, slice_size)
        members = torch.arange(int(arranged.numel()), device=arranged.device)
        members = members.reshape(-1, slice_size)
        weights = torch.full(members.shape, 1.0 / slice_size, device=arranged.device)
        masks = _paired_unit_masks(_same_multisets(slices))
        return UnitTask(members, weights, masks)


class CardInContextsLayout:
    """Satisfies UnitLayout: one anchor in two contexts per deck."""

    def require_per_group(self, per_group: int) -> None:
        """See UnitLayout: an odd k >= 3.

        Example:
            >>> CardInContextsLayout().require_per_group(15)
        """
        if per_group < 3 or per_group % 2 == 0:
            raise ValueError(
                f"card in contexts needs an odd per_group >= 3, got {per_group}"
            )

    def example_columns(self, per_group: int) -> np.ndarray:
        """See UnitLayout: [anchor, first others], [anchor, second others]
        (the anchor, column 0, twice).

        Example:
            >>> CardInContextsLayout().example_columns(5).tolist()
            [0, 1, 2, 0, 3, 4]
        """
        slice_size = (per_group + 1) // 2
        first = np.arange(slice_size)
        second = np.concatenate([[0], np.arange(slice_size, per_group)])
        return np.concatenate([first, second]).astype(np.int64)

    def example_groups(self, per_group: int) -> tuple[int, ...]:
        """See UnitLayout: two slices of (k + 1) / 2.

        Example:
            >>> CardInContextsLayout().example_groups(5)
            (3, 3)
        """
        slice_size = (per_group + 1) // 2
        return (slice_size, slice_size)

    def lesson_plan(self, per_group: int, game: GameId) -> LessonPlan:
        """See UnitLayout: the anchor at the front of each context."""
        second = (per_group + 1) // 2
        anchors = (UnitRead(False, 0), UnitRead(False, second))
        return PooledLessons(type(self).__name__, anchors)

    def units_of(self, arranged: Tensor) -> UnitTask:
        """See UnitLayout: each slice's first position (its anchor).

        Example:
            >>> CardInContextsLayout().units_of(arranged).members.shape
            torch.Size([4, 1])
        """
        groups, width = arranged.shape
        slice_size = width // 2
        starts = torch.arange(2 * groups, device=arranged.device) * slice_size
        members = starts.unsqueeze(1)
        weights = torch.ones((2 * groups, 1), device=arranged.device)
        anchor_rows = arranged[:, 0].repeat_interleave(2)
        masks = _paired_unit_masks(anchor_rows.unsqueeze(1) == anchor_rows.unsqueeze(0))
        return UnitTask(members, weights, masks)


def _require_even(per_group: int, style: str) -> None:
    """Raise unless per_group is even and >= 2.

    Private helper - callers are the two slice layouts' require_per_group.
    Inputs: per_group, style (its name, for the message). Output: none.
    Side effects: none. Exceptions: ValueError.
    """
    if per_group < 2 or per_group % 2:
        raise ValueError(f"{style} needs an even per_group >= 2, got {per_group}")


def _missing_card_units(
    groups: int, per_group: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Members and weights of missing card's units over example-major
    rows (deck g's slice at g k .. g k + k - 2, its lone card at g k + k - 1):
    G slice means, then G lone cards (one position each, the rest of the
    row zero-weight filler).

    Private helper - single caller is MissingCardLayout.units_of.
    Inputs: groups (G), per_group (k >= 2), device.
    Output: (int64 [2G, k - 1], float32 [2G, k - 1]).
    Side effects: allocates on device. Exceptions: none.
    """
    slice_size = per_group - 1
    starts = torch.arange(groups, device=device) * per_group
    slices = starts.unsqueeze(1) + torch.arange(slice_size, device=device)
    cards = torch.zeros((groups, slice_size), dtype=torch.int64, device=device)
    cards[:, 0] = starts + slice_size
    slice_weights = torch.full((groups, slice_size), 1.0 / slice_size, device=device)
    card_weights = torch.zeros((groups, slice_size), device=device)
    card_weights[:, 0] = 1.0
    return torch.cat([slices, cards]), torch.cat([slice_weights, card_weights])


def _missing_card_masks(missing: Tensor) -> PairMasks:
    """Masks over [contexts, cards] (2G units): context i and card j are
    positive when their decks miss the same card (i's own card always);
    every context-context and card-card pair is ignored.

    Private helper - single caller is MissingCardLayout.units_of.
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

    Private helper - single caller is CrossSliceCardLayout.units_of.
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
    CardInContextsLayout.units_of.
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

    Private helper - single caller is SliceMatchLayout.units_of.
    Inputs: slices (int64 [m, s]). Output: bool [m, m].
    Side effects: device work ([m, m, s] temporary). Exceptions: none.
    """
    ordered = slices.sort(dim=1).values
    return (ordered.unsqueeze(1) == ordered.unsqueeze(0)).all(dim=2)
