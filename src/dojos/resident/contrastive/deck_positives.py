"""DeckPositives: a game's main-box decks as positives. A block row is k
distinct visible entries of one deck.

On split S a deck is usable when it is one of the table's
split_decks[S] and holds at least k visible entries
(host_visible_counts[S]); the usable deck ids are this source's own
tables (SplitIds). The example on S is the deck, so every visible entry
of an S deck may be drawn, lower-tier cards included (a VALIDATION
deck's TRAIN-tier cards); cards of a higher tier than S are never
visible on S, so nothing leaks downward.

A draw takes G usable decks uniformly with replacement, then k distinct
positions in each deck's visible prefix: uniform over entries (not
weighted by copies), with Floyd's algorithm run for every deck at once
on the device; or, with staple subsampling (keep_weights), without
replacement in proportion to each entry's card's keep weight
(staple_frequencies.py), over the prefix padded to the split's longest
usable one: [G, longest] per step, longest at most 292 entries across
the 2026-12 deck snapshots (MTG; most games under 70). The Unknown
sentinel is never visible, so never drawn. The shared DeckTable is read
through the table at each draw (its tensors move with the StageManager).

HostDeckPositives is its host half (the step planner's drafters): the
same draw from the table's host arrays (host_draws.py).
HostDeckMembership is the membership test on the host: a binary search
of each deck's card rows, sorted once (a fixed number of array
operations whatever the longest deck), built on first request since
only odd one out asks.
"""

from dataclasses import dataclass, field
from typing import Mapping, NamedTuple

import numpy as np
import torch
from torch import Tensor

from src.dojos.resident.contrastive import host_draws
from src.dojos.resident.contrastive.positive_source import (
    BlockDraw,
    HostBlock,
    PositiveLayout,
)
from src.dojos.resident.contrastive.distinct_draws import (
    distinct_positions,
    padded_spans,
    weighted_distinct_columns,
)
from src.dojos.resident.contrastive.host_spans import (
    DEFAULT_BLOCK_ENTRIES,
    entry_capped_blocks,
    span_positions,
)
from src.dojos.resident.split_tensors import SplitTensors, drawn_positions
from src.dojos.resident.table_slicers import RowSlicer
from src.dojos.resident.orders import StepDraws
from src.dojos.resident.resident_dojo import ResidentFootprint
from src.dojos.resident.stage_tier import (
    NO_SLICES,
    DojoPart,
    ExampleSlice,
    PartSlices,
    StageTier,
)
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.device_copy import pinned_host_tensor

# Visible entries per block when marking covered rows (bounds the
# temporaries, as DeckTable's build blocks do)
_COVERAGE_BLOCK_ENTRIES = DEFAULT_BLOCK_ENTRIES


class DeckPositives:
    """Satisfies PositiveSource and ExampleMembership: decks of one deck
    table (a draw's example_ids are its deck ids)."""

    def __init__(
        self,
        table: DeckTable,
        card_count: int,
        per_group: int,
        device: torch.device,
        *,
        keep_weights: np.ndarray | None = None,
    ) -> None:
        """Choose each split's usable decks and the rows they cover.

        Inputs: table (the game's main-box table), card_count (rows of
            the game's card snapshot), per_group (k >= 1), device;
            keep_weights (float32 [card_count] in (0, 1], staple
            subsampling) or None for a uniform draw, keyword-only.
        Output: none. Side effects: reads the table's host arrays once.
        Exceptions: ValueError for k < 1 or keep_weights of another
            shape.

        Example:
            >>> DeckPositives(context.deck_tables.table_of(source), cards.card_count, 2, device)
        """
        # Validate inputs
        if per_group < 1:
            raise ValueError(f"per_group must be >= 1, got {per_group}")
        _require_keep_weights(keep_weights, card_count)
        self._table = table
        self._per_group = per_group

        # Per split: the decks with at least k visible entries, the card
        # rows their visible entries cover, and their longest prefix
        usable = {split: _usable_decks(table, split, per_group) for split in Split}
        self._covered = {
            split: _covered_rows(table, split, decks, card_count)
            for split, decks in usable.items()
        }
        self._longest_deck = _longest_deck(table)
        self._host = HostDeckPositives(
            game=table.source.game,
            per_group=per_group,
            usable=usable,
            offsets=table.host_offsets,
            card_rows=table.host_card_rows,
            visible={split: table.host_visible_counts[split] for split in Split},
            keep=keep_weights,
        )
        self._membership: HostDeckMembership | None = None
        keep = (
            None if keep_weights is None else pinned_host_tensor(keep_weights, device)
        )
        self._tensors = SplitTensors(
            {
                split: _DeckTensors(pinned_host_tensor(decks, device), keep)
                for split, decks in usable.items()
            },
            device,
            # A slice is a set of usable deck ids; keep is per card (whole)
            RowSlicer(frozenset({"decks"})),
        )

    @property
    def game(self) -> GameId:
        """See PositiveSource.

        Example:
            >>> source.game
            <GameId.MTG: 'mtg'>
        """
        return self._table.source.game

    @property
    def layout(self) -> PositiveLayout:
        """See PositiveSource: CLIQUE (any two cards of a deck).

        Example:
            >>> source.layout
            <PositiveLayout.CLIQUE: 'clique'>
        """
        return PositiveLayout.CLIQUE

    @property
    def per_group(self) -> int:
        """See PositiveSource.

        Example:
            >>> source.per_group
            2
        """
        return self._per_group

    def draw(self, split: Split, groups: int, draws: StepDraws) -> BlockDraw:
        """See PositiveSource: G usable decks with replacement, k distinct
        visible entries of each.

        Example:
            >>> source.draw(Split.TRAIN, 512, draws).rows.shape
            torch.Size([512, 2])
        """
        generator = draws.device
        tensors = self._tensors.of(split)

        # G decks, uniformly with replacement
        picks = drawn_positions(
            tensors.decks.shape[0], groups, generator, tensors.decks.device
        )
        deck_ids = tensors.decks[picks]

        # k distinct positions in each deck's visible prefix
        visible = self._table.visible_counts(split)[deck_ids].long()
        starts = self._table.offsets[deck_ids]
        if tensors.keep is None:
            positions = distinct_positions(visible, self._per_group, generator)
        else:
            positions = self._kept_positions(
                tensors.keep, starts, visible, self._host.longest[split], generator
            )

        # Positions -> entries -> card rows; the decks are the examples
        rows = self._table.card_rows[starts.unsqueeze(1) + positions].long()
        return BlockDraw(rows, example_ids=deck_ids)

    def holds(self, example_ids: Tensor, rows: Tensor) -> Tensor:
        """See ExampleMembership: whether deck example_ids[g] holds
        rows[g, c] in any entry (every tier), over the decks' entries
        padded to the table's longest deck.

        Example:
            >>> source.holds(draw.example_ids, candidates).shape
            torch.Size([128, 4])
        """
        starts = self._table.offsets[example_ids]
        lengths = self._table.offsets[example_ids + 1] - starts
        entries, real = padded_spans(starts, lengths, self._longest_deck)
        cards = torch.where(
            real, self._table.card_rows[entries].long(), torch.full_like(entries, -1)
        )
        return (cards.unsqueeze(1) == rows.unsqueeze(2)).any(dim=2)

    def host_positives(self) -> "HostDeckPositives":
        """See PositiveSource: built once from the table's host arrays.

        Example:
            >>> source.host_positives().layout
            <PositiveLayout.CLIQUE: 'clique'>
        """
        return self._host

    def host_membership(self) -> "HostDeckMembership":
        """See ExampleMembership: sorted on first request.

        Example:
            >>> source.host_membership().holds(np.array([12]), np.array([[3]]))
            array([[ True]])
        """
        if self._membership is None:
            self._membership = HostDeckMembership.of(
                self._table.host_offsets, self._table.host_card_rows
            )
        return self._membership

    def device_targets(self, split: Split) -> torch.Tensor | None:
        """See PositiveSource: None (no teacher).

        Example:
            >>> source.device_targets(Split.TRAIN) is None
            True
        """
        return None

    def resident_ids(self, split: Split) -> np.ndarray | None:
        """See PositiveSource.

        Example:
            >>> source.resident_ids(Split.VALIDATION) is None
            True
        """
        return self._tensors.resident_ids(split)

    def example_count(self, split: Split) -> int:
        """See PositiveSource: usable decks.

        Example:
            >>> source.example_count(Split.TRAIN)
            1289627
        """
        return self._tensors.example_count(split)

    def card_rows_used(self, split: Split) -> np.ndarray:
        """See PositiveSource: rows in a usable deck's visible prefix.

        Example:
            >>> source.card_rows_used(Split.TRAIN).sum()
            21004
        """
        return self._covered[split]

    def deck_sources(self) -> frozenset[DeckSourceId]:
        """See PositiveSource: its one table's source.

        Example:
            >>> source.deck_sources()
            frozenset({DeckSourceId(game=<GameId.MTG: 'mtg'>, box='main')})
        """
        return frozenset({self._table.source})

    def footprint(self) -> ResidentFootprint:
        """See PositiveSource: its usable deck ids (the deck table is a
        unit of its own).

        Example:
            >>> source.footprint().train_table_bytes
            10317016
        """
        return self._tensors.footprint()

    def slice_bytes(self, part: DojoPart, example_slice: ExampleSlice) -> int:
        """See PositiveSource.

        Example:
            >>> source.slice_bytes(DojoPart.TRAIN_TABLES, ExampleSlice(0, 1000))
            8000
        """
        return self._tensors.slice_bytes(part, example_slice)

    def move_to(
        self,
        tier: StageTier,
        parts: frozenset[DojoPart],
        slices: PartSlices = NO_SLICES,
    ) -> None:
        """See PositiveSource.

        Example:
            >>> source.move_to(StageTier.DEVICE, frozenset(DojoPart))
        """
        self._tensors.move_to(tier, parts, slices)

    def _kept_positions(
        self,
        keep: torch.Tensor,
        starts: torch.Tensor,
        visible: torch.Tensor,
        longest: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """k distinct positions per deck in its visible prefix, drawn in
        proportion to the entries' cards' keep weights.

        Private helper - single caller is draw.
        Inputs: keep (float32 [card rows]), starts and visible (int64
        [G]: each deck's first entry and visible count), longest (host
        int, the split's longest usable prefix), generator.
        Output: int64 [G, k]. Side effects: advances generator.
        Exceptions: none.
        """
        entries, real = padded_spans(starts, visible, longest)
        weights = keep[self._table.card_rows[entries].long()]
        return weighted_distinct_columns(weights, real, self._per_group, generator)


@dataclass(frozen=True, eq=False)
class HostDeckPositives:
    """Satisfies HostPositives: DeckPositives' host half. An example id
    is a position in usable[split].

    game, per_group (k); usable: per split, the usable deck ids (int64,
    ascending); offsets (int64 [decks + 1]), card_rows (int32 [entries])
    and visible (per split, int32 [decks]) are the deck table's host
    arrays (views, never written); keep: float32 [card rows] keep
    weights or None (uniform). longest (per split, the longest usable
    visible prefix: the keep-weighted draw's width) is derived.
    """

    game: GameId
    per_group: int
    usable: Mapping[Split, np.ndarray]
    offsets: np.ndarray
    card_rows: np.ndarray
    visible: Mapping[Split, np.ndarray]
    keep: np.ndarray | None
    longest: Mapping[Split, int] = field(init=False)

    def __post_init__(self) -> None:
        """Derive longest from usable and visible.
        Inputs: none. Output: none. Side effects: sets longest.
        Exceptions: none.

        Example:
            >>> host.longest[Split.TRAIN]
            4
        """
        longest = {
            split: int(self.visible[split][decks].max()) if len(decks) else 0
            for split, decks in self.usable.items()
        }
        object.__setattr__(self, "longest", longest)

    @property
    def layout(self) -> PositiveLayout:
        """See HostPositives: CLIQUE.

        Example:
            >>> host.layout
            <PositiveLayout.CLIQUE: 'clique'>
        """
        return PositiveLayout.CLIQUE

    def example_count(self, split: Split) -> int:
        """See HostPositives.

        Example:
            >>> host.example_count(Split.TEST)
            1
        """
        return len(self.usable[split])

    def block_of(
        self, split: Split, example_ids: np.ndarray, generator: np.random.Generator
    ) -> HostBlock:
        """See HostPositives: k distinct visible entries of each deck,
        uniform or in proportion to the keep weights; membership_ids are
        the deck ids.

        Example:
            >>> rng = np.random.default_rng(0)
            >>> host.block_of(Split.TRAIN, np.array([0, 4]), rng).membership_ids
            array([12, 57])
        """
        deck_ids = self.usable[split][example_ids]
        visible = self.visible[split][deck_ids].astype(np.int64)
        starts = self.offsets[deck_ids]

        # k distinct positions in each deck's visible prefix
        if self.keep is None:
            positions = host_draws.distinct_positions(
                visible, self.per_group, generator
            )
        else:
            positions = self._kept_positions(starts, visible, split, generator)

        # Positions -> entries -> card rows; the decks are the members
        rows = self.card_rows[starts[:, None] + positions].astype(np.int64)
        return HostBlock(rows, membership_ids=deck_ids)

    def _kept_positions(
        self,
        starts: np.ndarray,
        visible: np.ndarray,
        split: Split,
        generator: np.random.Generator,
    ) -> np.ndarray:
        """k distinct positions per deck in its visible prefix, in
        proportion to the entries' cards' keep weights.

        Private helper - single caller is block_of.
        Inputs: starts, visible (int64 [n]), split (its longest prefix),
        generator. Output: int64 [n, k]. Side effects: advances
        generator. Exceptions: none.
        """
        assert self.keep is not None
        entries, real = host_draws.padded_spans(starts, visible, self.longest[split])
        weights = self.keep[self.card_rows[entries]]
        return host_draws.weighted_distinct_columns(
            weights, real, self.per_group, generator
        )


@dataclass(frozen=True, eq=False)
class HostDeckMembership:
    """Satisfies HostMembership: whether a deck holds a card row, by
    binary search of its entries' card rows sorted within each deck.

    offsets: int64 [decks + 1] (the table's); sorted_rows: int32
    [entries], each deck's card rows ascending in its own span.
    """

    offsets: np.ndarray
    sorted_rows: np.ndarray

    @classmethod
    def of(cls, offsets: np.ndarray, card_rows: np.ndarray) -> "HostDeckMembership":
        """Sort card_rows within each deck's span: one sort of the keys
        deck * (rows + 1) + row, whose decks already ascend (seconds for a
        hundred million entries, once).

        Inputs: offsets (int64 [decks + 1]), card_rows (int32 [entries]).
        Output: HostDeckMembership. Side effects: none.
        Exceptions: none.

        Example:
            >>> HostDeckMembership.of(np.array([0, 2]), np.array([5, 3], np.int32)).sorted_rows
            array([3, 5], dtype=int32)
        """
        lengths = np.diff(offsets)
        width = int(card_rows.max()) + 1 if len(card_rows) else 1
        keys = np.repeat(np.arange(len(lengths), dtype=np.int64) * width, lengths)
        keys += card_rows
        keys.sort()
        return cls(offsets, (keys % width).astype(np.int32))

    def holds(self, membership_ids: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """See HostMembership: a vectorized lower-bound search in each
        deck's sorted span (log2 of the longest deck's steps, each over
        [n, C]).

        Example:
            >>> membership.holds(np.array([0]), np.array([[3, 4]]))
            array([[ True, False]])
        """
        low = np.broadcast_to(self.offsets[membership_ids][:, None], rows.shape)
        high = np.broadcast_to(self.offsets[membership_ids + 1][:, None], rows.shape)
        found = _lower_bounds(self.sorted_rows, low, high, rows)
        inside = found < high
        result = np.zeros(rows.shape, dtype=bool)
        result[inside] = self.sorted_rows[found[inside]] == rows[inside]
        return result


def _lower_bounds(
    values: np.ndarray, low: np.ndarray, high: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """For each cell, the first position in [low, high) whose value is
    >= target (high when none), values ascending within each range.

    Private helper - single caller is HostDeckMembership.holds.
    Inputs: values (sorted within each range), low, high, targets (same
    shape, int64; low and high may be read-only views: copied here).
    Output: int64 positions. Side effects: none.
    Exceptions: none.
    """
    low, high = low.copy(), high.copy()
    # Halve every range at once until each is empty
    while True:
        open_ = low < high
        if not open_.any():
            return low
        middle = (low + high) // 2
        below = np.zeros(low.shape, dtype=bool)
        below[open_] = values[middle[open_]] < targets[open_]
        low = np.where(open_ & below, middle + 1, low)
        high = np.where(open_ & ~below, middle, high)


def _usable_decks(table: DeckTable, split: Split, per_group: int) -> np.ndarray:
    """split's deck ids with at least per_group visible entries.

    Private helper - single caller is DeckPositives.__init__.
    Inputs: table, split, per_group. Output: int64 [n] (ascending).
    Side effects: none. Exceptions: none.
    """
    decks = np.asarray(table.split_decks[split], dtype=np.int64)
    visible = table.host_visible_counts[split][decks]
    return decks[visible >= per_group]


def _covered_rows(
    table: DeckTable, split: Split, decks: np.ndarray, card_count: int
) -> np.ndarray:
    """Which card rows appear in the visible prefix of any of decks,
    marked in blocks of decks holding about _COVERAGE_BLOCK_ENTRIES
    visible entries (one deck alone may exceed it).

    Private helper - single caller is DeckPositives.__init__.
    Inputs: table, split, decks (int64 ids), card_count.
    Output: bool [card_count]. Side effects: none. Exceptions: none.
    """
    result = np.zeros(card_count, dtype=bool)
    all_lengths = table.host_visible_counts[split][decks].astype(np.int64)

    # Each block's visible entries: its decks' starts plus places in prefixes
    for block in entry_capped_blocks(all_lengths, _COVERAGE_BLOCK_ENTRIES):
        starts = table.host_offsets[decks[block]]
        entries = span_positions(starts, all_lengths[block])
        result[table.host_card_rows[entries]] = True
    return result


class _DeckTensors(NamedTuple):
    """One split's own tables: usable deck ids (int64 [n]) and the keep
    weights (float32 [card rows], one pinned host tensor shared by every
    split; each split's part copies it to the device) or None."""

    decks: torch.Tensor
    keep: torch.Tensor | None


def _longest_deck(table: DeckTable) -> int:
    """The most entries any deck of table holds (0 for none).

    Private helper - single caller is DeckPositives.__init__.
    Inputs: table. Output: int. Side effects: none. Exceptions: none.
    """
    if not table.deck_count:
        return 0
    return int(np.diff(table.host_offsets).max())


def _require_keep_weights(keep_weights: np.ndarray | None, card_count: int) -> None:
    """Raise unless keep_weights is None or float32 [card_count] in (0, 1].

    Private helper - single caller is DeckPositives.__init__.
    Inputs: keep_weights, card_count. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    if keep_weights is None:
        return
    if keep_weights.dtype != np.float32 or keep_weights.shape != (card_count,):
        raise ValueError(
            f"keep_weights must be float32 [{card_count}], got "
            f"{keep_weights.dtype} {keep_weights.shape}"
        )
    if not ((keep_weights > 0) & (keep_weights <= 1)).all():
        raise ValueError("keep_weights must lie in (0, 1]")
