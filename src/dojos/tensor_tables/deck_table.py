"""Shared deck tables: one deck source's decks as card rows, built once per
run and read by every dojo that names the source.

A DeckTable holds the decks of one deck snapshot in CSR form: deck d's
entries (one per distinct card) are card_rows[offsets[d]:offsets[d + 1]].
Within each deck the entries are ordered by card tier: TRAIN cards
first, then VALIDATION, then TEST, then the Unknown sentinel. Since the
tiers a split sees are nested (holdout.visible_tiers: TRAIN within
VALIDATION within TEST), split S's visible entries of deck d are its
first visible_counts[S][d] entries, so no per-split mask is stored.
Within one tier, entries keep the snapshot's order (ascending card row).
The Unknown sentinel is never visible. Each entry's copy count is kept
on the host only (host_copies, gathered in the same per-block pass), for
metric deck inputs; ids_of maps deck uuids to deck ids.

Each deck's split is computed once (the shelf's DeckSplitIndex, cached on
disk). A deck of more than MAX_DECK_CARDS distinct cards is in no
split's list (NO_SPLIT: no dojo draws it, its id stays), because a step
packs each deck whole into one attention bin of BIN_WIDTH positions
(an interim cap, decided 2026-12-28: src/data_refinement/deck_box/TODO.md;
it drops 2 of MTG's 7.16M decks, and none of any other game's).

Host copies of the offsets and visible counts make every size a host
decision. A table is a StageManager unit of its own: dojos refer to
its decks by id, never copy them, and read its device tensors through
the table at each step (move_to replaces them).

DeckTables is the run's registry: it builds a source's table on the
first request and hands the same table to every later one, until
built() hands every table to the StageManager; after that it refuses a
new source (a table built later would be outside the StageManager).
"""

import logging
from functools import cached_property
from pathlib import Path
from typing import Mapping, NamedTuple, Protocol

import numpy as np
import torch

from src.data_refinement.deck_box.deck_box_catalog import MAIN_BOX
from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.deck_snapshot import DeckSnapshot
from src.data_refinement.snapshots.stamps import DeckSnapshotStamp
from src.dojos.file_managers.deck_split_index import DeckSplitIndex
from src.dojos.resident.stage_tier import StageTier
from src.dojos.tensor_tables.card_row_index import positions_of, sortable_keys
from src.dojos.tensor_tables.card_tiers import UNKNOWN_RANK, tier_ranks
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.holdout import TIER_ORDER, HoldoutSpec
from src.schema.splits import NO_SPLIT, SPLIT_ORDER, Split
from src.utils.device_copy import pinned_host_tensor
from src.utils.step_planning.step_input import BIN_WIDTH

_LOGGER = logging.getLogger(__name__)

# The most distinct cards a deck may hold to be drawn: one attention bin
MAX_DECK_CARDS = BIN_WIDTH

# Entries ordered per block of decks: the build's per-entry temporaries
# are one block long, beside the full-length int32 card rows it returns
_BLOCK_ENTRIES = 1 << 24


class DeckSnapshotShelf(Protocol):
    """What opens deck snapshots and their splits once per process
    (CardShelf, from the training layer, satisfies it)."""

    def deck_snapshot(
        self, game: GameId, deck_box_path: Path, box: str = MAIN_BOX
    ) -> DeckSnapshot:
        """game's deck snapshot of the catalog box named box (from
        DeckSnapshot.default_directory(game, box)), opened once and
        checked against the live box at deck_box_path and game's card
        snapshot.

        Inputs: game, deck_box_path, box. Output: DeckSnapshot.
        Side effects: opens the box and maps the snapshot (first call).
        Exceptions: FileNotFoundError for a missing box;
            StaleSnapshotError for a missing or stale snapshot.
        """
        ...

    def deck_split_index(
        self, snapshot: DeckSnapshot, holdout: HoldoutSpec
    ) -> DeckSplitIndex:
        """snapshot's deck split under holdout, computed once (cached).

        Inputs: snapshot, holdout. Output: DeckSplitIndex.
        Side effects: may read or write the split cache.
        Exceptions: UnknownDeckSplitError for a holdout without a deck
            split; OSError.
        """
        ...


class _DeckTensors(NamedTuple):
    """A table's tensors on one tier.

    offsets: int64 [decks + 1]. card_rows: int32 [entries].
    visible_counts: per split, int32 [decks].
    """

    offsets: torch.Tensor
    card_rows: torch.Tensor
    visible_counts: Mapping[Split, torch.Tensor]


class DeckTable:
    """One deck source's decks (module docstring). Not frozen: move_to
    replaces its tensors.

    source, stamp: what it was built from. host_offsets: int64
    [decks + 1]. split_decks: per split, host int64 deck ids (ascending).
    host_visible_counts: per split, host int32 [decks]. host_copies:
    uint8 [entries], each entry's copy count, in card_rows' order (host
    only). The host arrays are read-only. offsets, card_rows,
    visible_counts: on the table's current tier.
    """

    def __init__(
        self,
        source: DeckSourceId,
        stamp: DeckSnapshotStamp,
        host_offsets: np.ndarray,
        card_rows: np.ndarray,
        host_copies: np.ndarray,
        deck_uuid_bytes: np.ndarray,
        split_decks: Mapping[Split, np.ndarray],
        host_visible_counts: Mapping[Split, np.ndarray],
        device: torch.device,
    ) -> None:
        """Hold already-built arrays; use of() to build one.

        Inputs: as the class docstring; card_rows host int32 [entries]
            (tier-ordered within each deck); deck_uuid_bytes uint8
            [decks, 16], ascending (the snapshot's); device (where DEVICE
            is).
        Output: none. Side effects: makes the host arrays read-only;
            copies them into host tensors, pinned when device is a GPU;
            the table starts PINNED.
        Exceptions: ValueError for inconsistent shapes (offsets not
            ending at the entry count, copies not one per entry, uuids or
            a split's counts not one per deck).
        """
        # Validate the arrays agree with one another
        _require_consistent(host_offsets, card_rows, host_visible_counts)
        _require_per_deck_lookups(host_offsets, card_rows, host_copies, deck_uuid_bytes)
        self.source = source
        self.stamp = stamp
        self.host_offsets = host_offsets
        self.host_copies = host_copies
        self._deck_keys = sortable_keys(deck_uuid_bytes)
        self.split_decks = split_decks
        self.host_visible_counts = host_visible_counts
        self._device = device

        # The host copies stay for life; the current tensors move
        self._pinned = _pinned_tensors(
            host_offsets, card_rows, host_visible_counts, device
        )
        for array in (
            host_offsets,
            host_copies,
            *split_decks.values(),
            *host_visible_counts.values(),
        ):
            array.setflags(write=False)
        self._current = self._pinned
        self._tier = StageTier.PINNED

    @classmethod
    def of(
        cls,
        source: DeckSourceId,
        deck_snapshot: DeckSnapshot,
        split_index: DeckSplitIndex,
        holdout: HoldoutSpec,
        device: torch.device,
    ) -> "DeckTable":
        """Build source's table on the host from its snapshot.

        Inputs: source, deck_snapshot (source's, opened against the live
            box), split_index (deck_snapshot's under holdout), holdout,
            device.
        Output: DeckTable, PINNED.
        Side effects: one tier lookup per card row, a few vectorized
            passes over the entries (about 176M for MTG's main box).
            Decks over MAX_DECK_CARDS are in no split (logged).
        Exceptions: ValueError if split_index numbers another snapshot,
            or holdout's visible tiers do not nest in TIER_ORDER.

        Example:
            >>> table = DeckTable.of(source, decks, splits, holdout, device)
        """
        # Validate: the split numbers these decks, the visible tiers nest
        if split_index.snapshot_stamp != deck_snapshot.stamp:
            raise ValueError(
                f"deck source {source.label()}: the deck split numbers another "
                "deck snapshot"
            )
        rank_limits = _visible_rank_limits(holdout)

        # Each card row's tier rank, then the entries ordered by it
        offsets = deck_snapshot.deck_offsets.astype(np.int64)
        ranks = tier_ranks(deck_snapshot.card_snapshot, holdout)
        card_rows, copies, rank_counts = _tier_ordered_rows(
            offsets, deck_snapshot.card_indices, deck_snapshot.card_counts, ranks
        )

        # Per split: its decks (none over the cap), each deck's visible prefix
        split_decks = _capped_split_decks(source, offsets, split_index)
        visible = {
            split: _visible_counts(rank_counts, limit)
            for split, limit in rank_limits.items()
        }
        return cls(
            source,
            deck_snapshot.stamp,
            offsets,
            card_rows,
            copies,
            deck_snapshot.deck_uuid_bytes,
            split_decks,
            visible,
            device,
        )

    @property
    def deck_count(self) -> int:
        """Decks in the table. Inputs: none. Output: int. Side effects:
        none. Exceptions: none.

        Example:
            >>> table.deck_count
            1612034
        """
        return len(self.host_offsets) - 1

    @property
    def tier(self) -> StageTier:
        """Where the tensors are now. Inputs: none. Output: StageTier.
        Side effects: none. Exceptions: none.

        Example:
            >>> table.tier
            <StageTier.PINNED: 'pinned'>
        """
        return self._tier

    @property
    def offsets(self) -> torch.Tensor:
        """int64 [decks + 1] on the current tier. Inputs: none. Output:
        Tensor. Side effects: none. Exceptions: none.

        Example:
            >>> starts = table.offsets[deck_ids]
        """
        return self._current.offsets

    @property
    def host_card_rows(self) -> np.ndarray:
        """int32 [entries] on the host whatever the tier (a view of the
        pinned copy, kept for life; never write it). For build-time host
        work, such as which rows a dojo's decks cover.
        Inputs: none. Output: ndarray. Side effects: none.
        Exceptions: none.

        Example:
            >>> table.host_card_rows[table.host_offsets[0]:table.host_offsets[1]]
        """
        return self._pinned.card_rows.numpy()

    @property
    def card_rows(self) -> torch.Tensor:
        """int32 [entries] on the current tier (widen when gathering).
        Inputs: none. Output: Tensor. Side effects: none.
        Exceptions: none.

        Example:
            >>> rows = table.card_rows[entries].long()
        """
        return self._current.card_rows

    def visible_counts(self, split: Split) -> torch.Tensor:
        """int32 [decks] on the current tier: each deck's visible prefix
        on split.

        Inputs: split. Output: Tensor. Side effects: none.
        Exceptions: none.

        Example:
            >>> table.visible_counts(Split.TRAIN)[deck_ids]
        """
        return self._current.visible_counts[split]

    def ids_of(self, uuid_bytes: np.ndarray) -> np.ndarray:
        """Each deck uuid's deck id in this table (decks are ordered by
        uuid bytes, so a lookup is a binary search).

        Inputs: uuid_bytes (uint8 [n, 16]).
        Output: int64 [n], the deck id or -1 for a deck the table lacks.
        Side effects: none.
        Exceptions: ValueError for uuid_bytes of another dtype or shape.

        Example:
            >>> table.ids_of(uuid_bytes)
            array([1022,   -1])
        """
        return positions_of(self._deck_keys, uuid_bytes)

    @cached_property
    def split_codes(self) -> np.ndarray:
        """Each deck's split as uint8 [decks], an index into
        SPLIT_ORDER (src/schema/splits.py); NO_SPLIT for a deck in no
        split's list.

        Inputs: none. Output: read-only ndarray. Side effects: computed
            once. Exceptions: none.

        Example:
            >>> table.split_codes[deck_ids]
            array([0, 2], dtype=uint8)
        """
        result = np.full(self.deck_count, NO_SPLIT, dtype=np.uint8)
        for code, split in enumerate(SPLIT_ORDER):
            result[self.split_decks[split]] = code
        result.setflags(write=False)
        return result

    def nbytes(self) -> int:
        """The bytes the table occupies on the device: offsets, card rows
        and every split's visible counts, from shapes.

        Inputs: none. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> table.nbytes()
            926000000
        """
        tensors = self._pinned
        counts = list(tensors.visible_counts.values())
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (tensors.offsets, tensors.card_rows, *counts)
        )

    def move_to(self, tier: StageTier) -> None:
        """Put the tensors on tier: DEVICE copies the pinned tensors to the
        device (non-blocking); PINNED drops the device copies and points
        back at the pinned ones (the table is read-only, so nothing is
        copied back). Idempotent.

        Inputs: tier. Output: none.
        Side effects: replaces the current tensors.
        Exceptions: torch.OutOfMemoryError.

        Example:
            >>> table.move_to(StageTier.DEVICE)
        """
        if tier is self._tier:
            return
        if tier is StageTier.DEVICE:
            self._current = _on_device(self._pinned, self._device)
        else:
            self._current = self._pinned
        self._tier = tier


class DeckTables:
    """The run's deck table registry: builds each source's table on the
    first request, then hands out the same table."""

    def __init__(
        self,
        shelf: DeckSnapshotShelf,
        card_snapshots: Mapping[GameId, CardSnapshot],
        holdout: HoldoutSpec,
        device: torch.device,
    ) -> None:
        """Inputs: shelf (opens deck snapshots and splits), card_snapshots
            (every run game's: X's rows), holdout (the run's), device.
        Output: none (constructor). Side effects: none (nothing is built
            until asked). Exceptions: none.

        Example:
            >>> deck_tables = DeckTables(shelf, card_snapshots, holdout, device)
        """
        self._shelf = shelf
        self._card_snapshots = card_snapshots
        self._holdout = holdout
        self._device = device
        self._tables: dict[DeckSourceId, DeckTable] = {}
        self._handed_out = False

    def table_of(self, source: DeckSourceId) -> DeckTable:
        """source's table, built on the first request.

        Inputs: source.
        Output: DeckTable (the same object on every request).
        Side effects: on the first request, opens the live box and the
            snapshot through the shelf, and builds the table (DeckTable.of).
        Exceptions: ValueError if source's game is not a run game (before
            any I/O), its deck snapshot points into another card snapshot
            than the run's, or source is new after built() was taken;
            KeyError for a box the catalog does not know;
            StaleSnapshotError, FileNotFoundError from the shelf.

        Example:
            >>> table = context.deck_tables.table_of(DeckSourceId.main(GameId.MTG))
        """
        if source in self._tables:
            return self._tables[source]

        # Validate before any I/O: a run game, and the registry still open
        self._require_new_source_allowed(source)

        # Open the snapshot and its split, checked against the run's cards
        snapshot = self._shelf.deck_snapshot(
            source.game, source.deck_box_path(), source.box
        )
        self._require_run_cards(source, snapshot)
        split_index = self._shelf.deck_split_index(snapshot, self._holdout)

        # Build and keep it
        result = DeckTable.of(
            source, snapshot, split_index, self._holdout, self._device
        )
        self._tables[source] = result
        return result

    def built(self) -> Mapping[DeckSourceId, DeckTable]:
        """Every table built so far (for the StageManager). From here on,
        table_of refuses a source not already built.

        Inputs: none. Output: Mapping (a copy).
        Side effects: closes the registry to new sources.
        Exceptions: none.

        Example:
            >>> stage = StageManager(budget, fixed, dojos, heads, deck_tables.built())
        """
        self._handed_out = True
        return dict(self._tables)

    def _require_new_source_allowed(self, source: DeckSourceId) -> None:
        """Raise unless source's game is a run game and built() has not
        been taken.

        Private helper - single caller is table_of.
        Inputs: source. Output: none. Side effects: none.
        Exceptions: ValueError naming the source.
        """
        if source.game not in self._card_snapshots:
            games = sorted(game.value for game in self._card_snapshots)
            raise ValueError(
                f"deck source {source.label()}: {source.game.value} is not a run game "
                f"(the run's games are {games})"
            )
        if self._handed_out:
            raise ValueError(
                f"deck source {source.label()} was requested after the deck tables "
                "were handed to the StageManager; a dojo asks for its deck tables "
                "while it is built"
            )

    def _require_run_cards(self, source: DeckSourceId, snapshot: DeckSnapshot) -> None:
        """Raise unless snapshot's card snapshot stamp is the run's card
        snapshot's for source's game (its card indices are X's rows).

        Private helper - single caller is table_of.
        Inputs: source, snapshot. Output: none. Side effects: none.
        Exceptions: ValueError naming the source.
        """
        if snapshot.card_snapshot.stamp != self._card_snapshots[source.game].stamp:
            raise ValueError(
                f"deck source {source.label()}: its deck snapshot points into another "
                "card snapshot than the run's; rebuild the snapshots"
            )


def _visible_rank_limits(holdout: HoldoutSpec) -> dict[Split, int]:
    """Per split, the highest tier rank it sees: split S sees ranks
    0..limit. Requires holdout.visible_tiers(S) to be a prefix of
    TIER_ORDER for every split (the prefix layout's guard).

    Private helper - single caller is DeckTable.of.
    Inputs: holdout. Output: dict over every Split.
    Side effects: none.
    Exceptions: ValueError naming a split whose visible tiers are not a
        prefix of TIER_ORDER.
    """
    result: dict[Split, int] = {}
    for split in Split:
        visible = holdout.visible_tiers(split)
        limit = len(visible) - 1
        if visible != frozenset(TIER_ORDER[: limit + 1]):
            raise ValueError(
                f"split {split.value} sees tiers {sorted(visible)}, not a prefix of "
                f"{[tier.value for tier in TIER_ORDER]}: deck tables keep each "
                "split's visible entries as a prefix of the deck"
            )
        result[split] = limit
    return result


def _tier_ordered_rows(
    offsets: np.ndarray,
    card_indices: np.ndarray,
    card_counts: np.ndarray,
    ranks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The entries' card rows and copy counts in within-deck rank order
    (stable), and each deck's entry count per rank. Decks are taken in
    blocks of about _BLOCK_ENTRIES entries: each block's ranks and order
    are computed and its card rows and counts gathered before the next,
    so the only full-length arrays are the results.

    Private helper - single caller is DeckTable.of.
    Inputs: offsets (int64 [decks + 1]), card_indices ([entries], the
        snapshot's card rows in snapshot order), card_counts (uint8
        [entries], parallel), ranks (uint8 [card rows], each <=
        UNKNOWN_RANK).
    Output: (card_rows int32 [entries]; copies uint8 [entries];
        rank_counts int32 [decks, UNKNOWN_RANK + 1]).
    Side effects: reads card_indices and card_counts once (they may be
        memory-mapped).
    Exceptions: none.
    """
    card_rows = np.empty(len(card_indices), dtype=np.int32)
    copies = np.empty(len(card_indices), dtype=np.uint8)
    rank_counts = np.empty((len(offsets) - 1, UNKNOWN_RANK + 1), dtype=np.int32)

    # Order each block of whole decks on its own, and gather its rows
    for first, last in _deck_blocks(offsets, _BLOCK_ENTRIES):
        start, stop = offsets[first], offsets[last]
        block_rows = np.asarray(card_indices[start:stop])
        local_order, counts = _block_order(
            offsets[first : last + 1] - start, ranks[block_rows]
        )
        card_rows[start:stop] = block_rows[local_order]
        copies[start:stop] = np.asarray(card_counts[start:stop])[local_order]
        rank_counts[first:last] = counts
    return card_rows, copies, rank_counts


def _capped_split_decks(
    source: DeckSourceId, offsets: np.ndarray, split_index: DeckSplitIndex
) -> dict[Split, np.ndarray]:
    """Each split's deck ids, without the decks of more than
    MAX_DECK_CARDS distinct cards (module docstring).

    Private helper - single caller is DeckTable.of.
    Inputs: source (for the log), offsets (int64 [decks + 1]),
        split_index. Output: Split -> int64 deck ids (ascending).
    Side effects: logs how many decks the cap took, when any.
    Exceptions: none.
    """
    wide = np.diff(offsets) > MAX_DECK_CARDS
    result: dict[Split, np.ndarray] = {}
    for split in Split:
        rows = split_index.rows_of(split)
        result[split] = rows[~wide[rows]]
    if wide.any():
        _LOGGER.info(
            "deck source %s: %d decks over %d distinct cards are in no split",
            source.label(),
            int(wide.sum()),
            MAX_DECK_CARDS,
        )
    return result


def _deck_blocks(offsets: np.ndarray, max_entries: int) -> list[tuple[int, int]]:
    """Consecutive deck ranges [first, last) covering every deck, each
    holding at most max_entries entries unless one deck alone holds more.

    Private helper - single caller is _tier_ordered_rows.
    Inputs: offsets (int64 [decks + 1]), max_entries (>= 1).
    Output: list of (first, last) deck indices. Side effects: none.
    Exceptions: none.
    """
    result: list[tuple[int, int]] = []
    decks = len(offsets) - 1
    first = 0
    while first < decks:
        # The last deck whose end stays within the block, at least one deck
        limit = offsets[first] + max_entries
        last = int(np.searchsorted(offsets, limit, side="right")) - 1
        last = min(max(last, first + 1), decks)
        result.append((first, last))
        first = last
    return result


def _block_order(
    offsets: np.ndarray, ranks: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The rank order of one block of decks, by a counting sort: an entry's new
    position is its deck's start, plus its deck's entries of lower rank,
    plus its place among its deck's entries of the same rank.

    Private helper - single caller is _tier_ordered_rows.
    Inputs: offsets (int64 [decks + 1], from 0), ranks (uint8 [entries]).
    Output: (order int64 [entries], rank_counts int32 [decks, ranks]).
    Side effects: none. Exceptions: none.
    """
    rank_kinds = UNKNOWN_RANK + 1
    decks = len(offsets) - 1
    lengths = np.diff(offsets)
    deck_of = np.repeat(np.arange(decks, dtype=np.int64), lengths)

    # Each (deck, rank)'s count, and where its run starts in the new order
    counts = np.bincount(
        deck_of * rank_kinds + ranks, minlength=decks * rank_kinds
    ).reshape(decks, rank_kinds)
    starts = offsets[:-1, None] + np.cumsum(counts, axis=1) - counts

    # Each entry's place among its deck's entries of its rank
    positions = np.empty(len(ranks), dtype=np.int64)
    for rank in range(rank_kinds):
        is_rank = ranks == rank
        seen = np.concatenate(([0], np.cumsum(is_rank, dtype=np.int64)))
        place = seen[1:] - 1 - seen[offsets[:-1]][deck_of]
        positions[is_rank] = (starts[deck_of, rank] + place)[is_rank]

    # Invert: the old entry at each new position
    order = np.empty(len(ranks), dtype=np.int64)
    order[positions] = np.arange(len(ranks), dtype=np.int64)
    return order, counts.astype(np.int32)


def _visible_counts(rank_counts: np.ndarray, limit: int) -> np.ndarray:
    """Per deck, how many entries have rank <= limit (its visible prefix,
    entries being rank-ordered).

    Private helper - single caller is DeckTable.of.
    Inputs: rank_counts (int32 [decks, ranks]), limit (>= -1).
    Output: int32 [decks]. Side effects: none. Exceptions: none.
    """
    return rank_counts[:, : limit + 1].sum(axis=1, dtype=np.int32)


def _require_consistent(
    host_offsets: np.ndarray,
    card_rows: np.ndarray,
    host_visible_counts: Mapping[Split, np.ndarray],
) -> None:
    """Raise unless offsets start at 0 and end at the entry count and every
    split has one visible count per deck.

    Private helper - single caller is DeckTable.__init__.
    Inputs: the arrays. Output: none. Side effects: none.
    Exceptions: ValueError naming the mismatch.
    """
    entries = len(card_rows)
    if host_offsets.ndim != 1 or len(host_offsets) == 0:
        raise ValueError("deck offsets must be a 1-d array of decks + 1 values")
    if host_offsets[0] != 0 or host_offsets[-1] != entries:
        raise ValueError(
            f"deck offsets run from {host_offsets[0]} to {host_offsets[-1]}, "
            f"not 0 to the {entries} entries"
        )
    decks = len(host_offsets) - 1
    for split in Split:
        counts = host_visible_counts.get(split)
        if counts is None or counts.shape != (decks,):
            raise ValueError(
                f"split {split.value}: need one visible count per deck ({decks})"
            )


def _require_per_deck_lookups(
    host_offsets: np.ndarray,
    card_rows: np.ndarray,
    host_copies: np.ndarray,
    deck_uuid_bytes: np.ndarray,
) -> None:
    """Raise unless copies are one per entry and uuids one per deck.

    Private helper - single caller is DeckTable.__init__.
    Inputs: the arrays. Output: none. Side effects: none.
    Exceptions: ValueError naming the mismatch.
    """
    if host_copies.shape != card_rows.shape:
        raise ValueError(f"need one copy count per entry ({len(card_rows)})")
    if deck_uuid_bytes.shape != (len(host_offsets) - 1, 16):
        raise ValueError(f"need one 16-byte uuid per deck ({len(host_offsets) - 1})")


def _pinned_tensors(
    host_offsets: np.ndarray,
    card_rows: np.ndarray,
    host_visible_counts: Mapping[Split, np.ndarray],
    device: torch.device,
) -> _DeckTensors:
    """The arrays as host tensors, pinned when device is a GPU
    (device_copy.pinned_host_tensor).

    Private helper - single caller is DeckTable.__init__.
    Inputs: the arrays, device. Output: _DeckTensors on the host.
    Side effects: as pinned_host_tensor. Exceptions: none.
    """
    return _DeckTensors(
        pinned_host_tensor(host_offsets, device),
        pinned_host_tensor(card_rows, device),
        {
            split: pinned_host_tensor(counts, device)
            for split, counts in host_visible_counts.items()
        },
    )


def _on_device(tensors: _DeckTensors, device: torch.device) -> _DeckTensors:
    """tensors copied to device, non-blocking.

    Private helper - single caller is DeckTable.move_to.
    Inputs: tensors (pinned), device. Output: _DeckTensors on device.
    Side effects: allocates device memory. Exceptions:
        torch.OutOfMemoryError.
    """
    return _DeckTensors(
        tensors.offsets.to(device, non_blocking=True),
        tensors.card_rows.to(device, non_blocking=True),
        {
            split: counts.to(device, non_blocking=True)
            for split, counts in tensors.visible_counts.items()
        },
    )
