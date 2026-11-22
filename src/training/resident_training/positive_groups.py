"""The positive structures: which cards are positives for each other, as
CSR over card rows.

A **group** is a set of cards that are positives for each other. Decks
are cliques (every pair of a deck's cards is positive); teacher
neighbours are stars (one anchor and its neighbours; only
anchor-neighbour pairs are positive). Both share one CSR core, CsrRows.
Single-card groups (SingleCardGroups) hold one card each; their sampler
repeats it k times under distinct variant slots (self pairs).

Every deck and star group holds at least the sampler's k cards: smaller
groups are dropped here, at build time, and counted in `dropped`; each
of those structures states the smallest group it holds in cards
(min_cards_per_group), and its sampler checks it against k once
(require_fits), so a step never checks a group's size. Groups are
gathered with numpy segment operations (no per-group Python loop);
anchors are the rows CardRows.anchored marks. Builds return CPU
tensors; assembly moves them to the device once (moved_to).
"""

import dataclasses
from dataclasses import dataclass, field
from typing import Protocol, Self, TypeVar

import numpy as np
import torch

from src.data_refinement.snapshots.deck_snapshot import DeckSnapshot
from src.dojos.file_managers.deck_split_index import DeckSplitIndex
from src.schema.splits import Split
from src.teacher.teacher_cache import Teacher
from src.training.resident_training.card_rows import CardRows
from src.training.resident_training.teacher_placement import (
    TeacherPlacement,
    teacher_placement_of,
)

# The smallest neighbour weight: a teacher cosine of 0 or below (a
# confident all-zero row, or a far top-K neighbour) is raised to it, so
# every weighted draw key log(w) is finite and above the padding's -inf
NEIGHBOUR_WEIGHT_FLOOR = 1e-6

# Decks gathered per pass in build_deck_groups: bounds the per-slot
# temporaries (several int64 arrays per card slot) for millions of decks
_DECK_CHUNK = 262_144


@dataclass(frozen=True, eq=False)
class CsrRows:
    """Groups of card rows, CSR.

    offsets: int64 [groups + 1], offsets[0] == 0, non-decreasing, last ==
        len(members).
    members: int32 [m], card rows; group g is members[offsets[g]:
        offsets[g + 1]], distinct within a group.
    weights: float32 [m] aligned with members, or None.
    group_count, min_group_size, max_group_size: host ints derived from
        offsets once in __post_init__ (not constructor arguments), so a
        sampler never reads the device for them; both sizes are 0 when
        there is no group (an empty structure is representable, so --check
        can report it; SplitPositives refuses it).
    """

    offsets: torch.Tensor
    members: torch.Tensor
    weights: torch.Tensor | None
    group_count: int = field(init=False)
    min_group_size: int = field(init=False)
    max_group_size: int = field(init=False)

    def __post_init__(self) -> None:
        """Refuse a malformed CSR, then derive the host sizes (rule 2: once,
        at construction).

        Inputs: none. Output: none.
        Side effects: reads offsets to the host once; sets the derived
            fields (object.__setattr__).
        Exceptions: ValueError for wrong dtypes or ranks, tensors on
            different devices, offsets that do not start at 0, decrease or
            end at len(members), or weights of another length.
        """
        offsets, members, weights = self.offsets, self.members, self.weights
        # Validate: dtypes, ranks and one device
        if offsets.dtype != torch.int64 or offsets.dim() != 1 or offsets.shape[0] < 1:
            raise ValueError("offsets must be int64 [groups + 1]")
        if members.dtype != torch.int32 or members.dim() != 1:
            raise ValueError("members must be int32 [m]")
        if weights is not None and (
            weights.dtype != torch.float32 or weights.shape != members.shape
        ):
            raise ValueError("weights must be float32, aligned with members")
        devices = {offsets.device, members.device}
        if weights is not None:
            devices.add(weights.device)
        if len(devices) != 1:
            raise ValueError(f"the CSR tensors are on several devices: {devices}")
        # Validate the offsets once on the host, then derive the sizes
        host = offsets.cpu()
        sizes = host.diff()
        if (
            int(host[0]) != 0
            or int(host[-1]) != members.shape[0]
            or bool((sizes < 0).any())
        ):
            raise ValueError(
                "offsets must start at 0, never decrease, and end at len(members)"
            )
        object.__setattr__(self, "group_count", int(sizes.shape[0]))
        object.__setattr__(
            self, "min_group_size", int(sizes.min()) if len(sizes) else 0
        )
        object.__setattr__(
            self, "max_group_size", int(sizes.max()) if len(sizes) else 0
        )

    @property
    def device(self) -> torch.device:
        """Where the tensors are (one device, checked at construction).
        Inputs: none. Output: torch.device. Side effects: none.
        Exceptions: none."""
        return self.offsets.device

    def moved_to(self, device: torch.device) -> "CsrRows":
        """The same groups on device. Inputs: device. Output: CsrRows.
        Side effects: copies the tensors to device. Exceptions: none.

        Example:
            >>> groups.decks.moved_to(torch.device("cuda")).device.type
            'cuda'
        """
        weights = None if self.weights is None else self.weights.to(device)
        return CsrRows(self.offsets.to(device), self.members.to(device), weights)


class PositiveStructures(Protocol):
    """One split's groups of one kind, as SplitPositives, GameTensors,
    structure_counts, coverage and the samplers read them. DeckGroups,
    NeighbourLists and SingleCardGroups satisfy it with their fields and
    properties.

    Invariant every implementation keeps: no group holds a card twice (a
    star's anchor counted). It is about the structures: a sampler may
    repeat a card on purpose (the self-pair sampler's copies). A deck is
    a multiset, but a deck group is its distinct cards (counts dropped;
    build_deck_groups refuses a snapshot listing a card twice in a deck);
    NeighbourLists checks it at construction; a single-card group holds
    one card. The samplers' positive rule relies on it.
    """

    @property
    def rows(self) -> CardRows:
        """The row space. Inputs: none. Output: CardRows.
        Side effects: none. Exceptions: none."""
        ...

    @property
    def split(self) -> Split:
        """The split. Inputs: none. Output: Split. Side effects: none.
        Exceptions: none."""
        ...

    @property
    def group_count(self) -> int:
        """Groups kept (host int). Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        ...

    @property
    def dropped(self) -> int:
        """Groups removed at build. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        ...

    @property
    def max_cards_per_group(self) -> int:
        """The largest group in distinct cards; 0 when empty. Inputs: none.
        Output: int. Side effects: none. Exceptions: none."""
        ...

    @property
    def device(self) -> torch.device:
        """Where the tensors are. Inputs: none. Output: torch.device.
        Side effects: none. Exceptions: none."""
        ...

    def moved_to(self, device: torch.device) -> Self:
        """The same groups on device. Inputs: device. Output: Self.
        Side effects: copies the tensors. Exceptions: none."""
        ...


class SizedGroups(PositiveStructures, Protocol):
    """Structures whose every group holds at least min_cards_per_group
    cards (DeckGroups, NeighbourLists): what require_groups_hold_k reads."""

    @property
    def min_cards_per_group(self) -> int:
        """The fewest cards any group holds. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        ...


@dataclass(frozen=True, eq=False)
class DeckGroups:
    """One split's decks as cliques: group g is one deck's distinct card
    rows visible in the split.

    rows: the row space. split: the deck split. decks: no weights.
    dropped: decks removed for having fewer than the build's min_members
        visible distinct cards (printed by --check).
    """

    rows: CardRows
    split: Split
    decks: CsrRows
    dropped: int

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if decks has weights."""
        if self.decks.weights is not None:
            raise ValueError("deck groups carry no weights")

    @property
    def group_count(self) -> int:
        """Decks kept. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return self.decks.group_count

    @property
    def min_cards_per_group(self) -> int:
        """The fewest cards any group holds: decks.min_group_size.
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return self.decks.min_group_size

    @property
    def max_cards_per_group(self) -> int:
        """The most cards any group holds: decks.max_group_size (0 when
        empty). Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return self.decks.max_group_size

    @property
    def device(self) -> torch.device:
        """decks' device. Inputs: none. Output: torch.device.
        Side effects: none. Exceptions: none."""
        return self.decks.device

    def moved_to(self, device: torch.device) -> "DeckGroups":
        """The same groups on device. Inputs: device. Output: DeckGroups.
        Side effects: copies the tensors. Exceptions: none.

        Example:
            >>> groups.moved_to(torch.device("cuda")).device.type
            'cuda'
        """
        return dataclasses.replace(self, decks=self.decks.moved_to(device))


@dataclass(frozen=True, eq=False)
class NeighbourLists:
    """One split's teacher neighbour groups as stars: group g is anchor
    anchors[g] and its teacher neighbours visible in the split.

    rows: the row space. split: the teacher's split.
    anchors: int32 [groups], card rows.
    neighbours: CsrRows; group g holds anchors[g]'s neighbours (never the
        anchor); weights are the teacher cosines, floored at
        NEIGHBOUR_WEIGHT_FLOOR.
    covered_only: anchors and neighbours were limited to covered rows (a
        non-zero teacher vector), as a KL source needs.
    dropped: anchors removed for having fewer than the build's
        min_neighbours allowed neighbours.
    """

    rows: CardRows
    split: Split
    anchors: torch.Tensor
    neighbours: CsrRows
    covered_only: bool
    dropped: int

    def __post_init__(self) -> None:
        """Inputs: none. Output: none.
        Side effects: reads the weights' minimum to the host once.
        Exceptions: ValueError if anchors is not int32 [neighbours.
            group_count] on neighbours' device, or neighbours has no
            weights, or a weight is not finite and >=
            NEIGHBOUR_WEIGHT_FLOOR, or a group repeats a card (an anchor
            among its own neighbours, or a neighbour twice; two more host
            reads)."""
        neighbours, anchors = self.neighbours, self.anchors
        weights = neighbours.weights
        if weights is None:
            raise ValueError("neighbour lists need weights (the teacher cosines)")
        if (
            anchors.dtype != torch.int32
            or tuple(anchors.shape) != (neighbours.group_count,)
            or anchors.device != neighbours.device
        ):
            raise ValueError(
                f"anchors must be int32 [{neighbours.group_count}] on "
                f"{neighbours.device}, got {anchors.dtype} {tuple(anchors.shape)} "
                f"on {anchors.device}"
            )
        floor = torch.tensor(NEIGHBOUR_WEIGHT_FLOOR, dtype=torch.float32)
        if weights.numel() and not bool(
            (torch.isfinite(weights) & (weights >= floor.to(weights.device))).all()
        ):
            raise ValueError(
                f"neighbour weights must be finite and >= {NEIGHBOUR_WEIGHT_FLOOR}"
            )
        # A star never repeats a card (PositiveStructures' invariant)
        _require_no_repeated_card(anchors, neighbours)

    @property
    def group_count(self) -> int:
        """Anchors kept. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return self.neighbours.group_count

    @property
    def min_cards_per_group(self) -> int:
        """The fewest cards any group holds: its anchor plus
        neighbours.min_group_size. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        # The anchor plus its neighbours; no group, no size
        if self.neighbours.group_count == 0:
            return 0
        return self.neighbours.min_group_size + 1

    @property
    def max_cards_per_group(self) -> int:
        """The most cards any group holds: its anchor plus
        neighbours.max_group_size (0 when empty). Inputs: none.
        Output: int. Side effects: none. Exceptions: none."""
        if self.neighbours.group_count == 0:
            return 0
        return self.neighbours.max_group_size + 1

    @property
    def device(self) -> torch.device:
        """The tensors' device. Inputs: none. Output: torch.device.
        Side effects: none. Exceptions: none."""
        return self.neighbours.device

    def moved_to(self, device: torch.device) -> "NeighbourLists":
        """The same groups on device. Inputs: device.
        Output: NeighbourLists. Side effects: copies the tensors.
        Exceptions: none.

        Example:
            >>> lists.moved_to(torch.device("cuda")).anchors.device.type
            'cuda'
        """
        return dataclasses.replace(
            self,
            anchors=self.anchors.to(device),
            neighbours=self.neighbours.moved_to(device),
        )


@dataclass(frozen=True, eq=False)
class SingleCardGroups:
    """Satisfies PositiveStructures: one split's selected cards, each its
    own group of one card (the self-pair kinds'; their sampler repeats a
    card k times in the batch).

    rows: the row space. split: TRAIN or TEST.
    cards: int32 [groups], distinct card rows, ascending, within the row
        space and never the sentinel.
    group_count: len(cards), a host int derived once (not a constructor
        argument).
    """

    rows: CardRows
    split: Split
    cards: torch.Tensor
    group_count: int = field(init=False)

    def __post_init__(self) -> None:
        """Refuse malformed cards, then derive group_count (rule 2: once).

        Inputs: none. Output: none.
        Side effects: reads cards to the host once (at assembly, and again
            on moved_to); sets group_count (object.__setattr__).
        Exceptions: ValueError unless cards is int32 [m], strictly
            ascending, within [0, rows.count), and never rows.unknown_row.
        """
        cards = self.cards
        if cards.dtype != torch.int32 or cards.dim() != 1:
            raise ValueError("cards must be int32 [groups]")
        host = cards.cpu().numpy()
        if len(host) and (host.min() < 0 or host.max() >= self.rows.count):
            raise ValueError(f"cards must be rows in [0, {self.rows.count})")
        if bool(np.any(np.diff(host) <= 0)):
            raise ValueError("cards must be strictly ascending (distinct)")
        if bool(np.any(host == self.rows.unknown_row)):
            raise ValueError("cards hold the sentinel row")
        object.__setattr__(self, "group_count", int(len(host)))

    @property
    def dropped(self) -> int:
        """Always 0: a selected card is a group whatever k is.
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return 0

    @property
    def max_cards_per_group(self) -> int:
        """1, or 0 when empty. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return 1 if self.group_count else 0

    @property
    def device(self) -> torch.device:
        """cards' device. Inputs: none. Output: torch.device.
        Side effects: none. Exceptions: none."""
        return self.cards.device

    def moved_to(self, device: torch.device) -> "SingleCardGroups":
        """The same groups on device. Inputs: device.
        Output: SingleCardGroups. Side effects: copies cards.
        Exceptions: none.

        Example:
            >>> groups.moved_to(torch.device("cuda")).device.type
            'cuda'
        """
        return SingleCardGroups(self.rows, self.split, self.cards.to(device))


# The positive structure a source, its sampler and its tensors share
P = TypeVar("P", bound=PositiveStructures)


def _require_no_repeated_card(anchors: torch.Tensor, neighbours: CsrRows) -> None:
    """Private helper - single consumer is NeighbourLists.__post_init__.
    Keys each (group, card) pair, the anchor included, as group * n +
    card (n = one more than the largest card row present) and requires
    the keys unique: torch.unique on the tensors' device.

    Inputs: anchors (int32 [groups]), neighbours (CsrRows, same device,
        groups aligned with anchors).
    Output: none.
    Side effects: two host reads (the largest card, the unique count;
        none when there is no group).
    Exceptions: ValueError when a group repeats a card.
    """
    if neighbours.group_count == 0:
        return
    sizes = neighbours.offsets.diff()
    groups = torch.arange(neighbours.group_count, device=neighbours.device)
    member_groups = groups.repeat_interleave(sizes)
    group_ids = torch.cat([groups, member_groups])
    cards = torch.cat([anchors, neighbours.members]).long()
    span = int(cards.max()) + 1
    keys = group_ids * span + cards
    if torch.unique(keys).numel() != keys.numel():
        raise ValueError(
            "a neighbour group repeats a card (an anchor among its own "
            "neighbours, or a neighbour twice)"
        )


def build_deck_groups(
    snapshot: DeckSnapshot,
    split_index: DeckSplitIndex,
    rows: CardRows,
    split: Split,
    min_members: int,
) -> DeckGroups:
    """split's decks as groups of distinct, visible card rows, dropping
    decks with fewer than min_members. Card counts are ignored. The deck
    snapshot already holds one ascending entry per distinct card; that is
    checked (linearly), not re-derived. Decks are gathered _DECK_CHUNK at
    a time, so memory stays bounded however many decks the split has.

    Inputs: snapshot (the game's deck snapshot; its card_indices are rows'
        rows), split_index (built for snapshot under rows.holdout), rows,
        split (TRAIN or TEST), min_members (k, >= 2).
    Output: DeckGroups on the CPU.
    Side effects: none.
    Exceptions: ValueError if snapshot indexes another card snapshot or
        game, split_index numbers another deck snapshot or holdout,
        min_members < 2, or a deck repeats a card or lists its cards out of
        order (the snapshot's invariant broken). No deck left is not an
        error here (see CsrRows).

    Example:
        >>> groups = build_deck_groups(decks, index, rows, Split.TRAIN, 2)
        >>> groups.group_count, groups.dropped
        (41200, 312)
    """
    # Validate: the deck snapshot and split index belong to this row space
    if min_members < 2:
        raise ValueError(f"min_members must be at least 2, got {min_members}")
    require_deck_snapshot_of(snapshot, split_index, rows)

    deck_rows = split_index.rows_of(split)
    visible = rows.visible[split]
    kept_sizes: list[np.ndarray] = []
    kept_members: list[np.ndarray] = []

    # Each chunk of decks: its card slots, checked distinct, visible ones
    # only (the sentinel never is), then the decks with enough of them
    for start in range(0, len(deck_rows), _DECK_CHUNK):
        chunk = deck_rows[start : start + _DECK_CHUNK]
        group_ids, card_rows = _deck_card_slots(snapshot, chunk)
        _require_distinct_ascending(group_ids, card_rows, rows)
        keep = visible[card_rows]
        sizes, members, _, _ = _large_groups(
            group_ids[keep], card_rows[keep], len(chunk), min_members
        )
        kept_sizes.append(sizes)
        kept_members.append(members)

    # One CSR over every chunk's kept decks, in deck order
    decks = _csr_of(kept_sizes, kept_members, None)
    return DeckGroups(rows, split, decks, len(deck_rows) - decks.group_count)


def build_neighbour_lists(
    teacher: Teacher,
    rows: CardRows,
    split: Split,
    min_neighbours: int,
    require_covered: bool,
) -> NeighbourLists:
    """split's anchors and their teacher neighbours, in card rows.

    Anchors are the teacher's confident rows whose card tier is
    anchor_tier(split) (rows.anchored; the neighbour dealer's rule). Each anchor's
    neighbours are limited to card rows visible in split; with
    require_covered (a KL source), anchors and neighbours are also limited
    to covered rows. Anchors left with fewer than min_neighbours are
    dropped. Weights are the cosines, floored at NEIGHBOUR_WEIGHT_FLOOR.

    Inputs: teacher (split's teacher), rows, split (TRAIN or TEST),
        min_neighbours (k - 1, >= 1), require_covered.
    Output: NeighbourLists on the CPU.
    Side effects: none.
    Exceptions: ValueError as teacher_placement_of, or min_neighbours < 1.
        No anchor left is not an error here (see CsrRows).

    Example:
        >>> lists = build_neighbour_lists(teacher, rows, Split.TRAIN, 1, False)
        >>> lists.group_count
        7800
    """
    # Validate, then place the teacher's rows in card rows once
    if min_neighbours < 1:
        raise ValueError(f"min_neighbours must be at least 1, got {min_neighbours}")
    placement = teacher_placement_of(teacher, rows)
    allowed = rows.visible[split].copy()
    if require_covered:
        allowed &= placement.covered

    # The split's anchors, as teacher rows
    anchor_teacher_rows = _anchor_teacher_rows(teacher, rows, placement, split, allowed)

    # Each anchor's neighbours, remapped and limited to allowed card rows
    group_ids, slots = _neighbour_slots(teacher, anchor_teacher_rows)
    card_rows = placement.card_rows[teacher.neighbours.indices[slots]]
    weights = np.maximum(teacher.neighbours.cosines[slots], NEIGHBOUR_WEIGHT_FLOOR)
    keep = allowed[card_rows]

    # Keep the anchors with enough neighbours, as CSR plus their anchors
    neighbours, dropped, kept_groups = _csr_of_large_groups(
        group_ids[keep],
        card_rows[keep],
        weights[keep],
        len(anchor_teacher_rows),
        min_neighbours,
    )
    anchors = placement.card_rows[anchor_teacher_rows[kept_groups]]
    return NeighbourLists(
        rows,
        split,
        torch.from_numpy(anchors.astype(np.int32)),
        neighbours,
        require_covered,
        dropped,
    )


def build_single_card_groups(
    rows: CardRows, split: Split, selected: np.ndarray
) -> SingleCardGroups:
    """The selected rows as single-card groups, on the CPU.

    Inputs: rows, split (TRAIN or TEST), selected (bool [rows.count]).
    Output: SingleCardGroups (cards ascending; empty allowed: SplitPositives
        refuses it later, named by the source).
    Side effects: none.
    Exceptions: ValueError if selected is not bool [rows.count], or
        SingleCardGroups' (the sentinel selected).

    Example:
        >>> build_single_card_groups(rows, Split.TRAIN, mask).group_count
        450
    """
    # Validate the mask against the row space
    if selected.dtype != np.bool_ or selected.shape != (rows.count,):
        raise ValueError(
            f"selected must be bool [{rows.count}], got {selected.dtype} "
            f"{selected.shape}"
        )
    # One group per selected row, ascending
    cards = torch.from_numpy(np.flatnonzero(selected).astype(np.int32))
    return SingleCardGroups(rows, split, cards)


def require_deck_snapshot_of(
    snapshot: DeckSnapshot, split_index: DeckSplitIndex, rows: CardRows
) -> None:
    """Refuse a deck snapshot or split index built for another row space:
    the snapshot must index rows' game and card snapshot, and the split
    index must number that snapshot under rows' holdout. build_deck_groups
    and the scoring sets (game_scoring) both check this before reading.

    Inputs: snapshot, split_index, rows. Output: none. Side effects: none.
    Exceptions: ValueError if snapshot.source_game != rows.game,
        snapshot.stamp.card_snapshot != rows.snapshot_stamp,
        split_index.snapshot_stamp != snapshot.stamp, or
        split_index.deck_split_key != rows.holdout.deck_split_key(game).

    Example:
        >>> require_deck_snapshot_of(decks, split_index, rows)
    """
    game = rows.game
    if snapshot.source_game != game:
        raise ValueError(
            f"the deck snapshot is {snapshot.source_game.value}'s, not {game.value}'s"
        )
    if snapshot.stamp.card_snapshot != rows.snapshot_stamp:
        raise ValueError(
            f"the {game.value} deck snapshot indexes another card snapshot "
            f"({snapshot.stamp.card_snapshot}) than the rows ({rows.snapshot_stamp})"
        )
    if split_index.snapshot_stamp != snapshot.stamp:
        raise ValueError(
            f"the {game.value} deck split index numbers another deck snapshot"
        )
    if split_index.deck_split_key != rows.holdout.deck_split_key(game):
        raise ValueError(
            f"the {game.value} deck split index was built under another holdout"
        )


def deck_member_mask(
    snapshot: DeckSnapshot, deck_rows: np.ndarray, row_count: int
) -> np.ndarray:
    """bool [row_count]: the card rows that appear in at least one of
    deck_rows' decks, gathered _DECK_CHUNK decks at a time. Not filtered
    by any split's visibility (a caller masks it; the sentinel can be
    marked when a deck lists the Unknown card).

    Inputs: snapshot, deck_rows (int64), row_count (the card snapshot's).
    Output: bool numpy array. Side effects: reads the mapped snapshot.
    Exceptions: none.

    Example:
        >>> deck_member_mask(snapshot, split_index.rows_of(Split.TRAIN), rows.count).sum()
        24811
    """
    result = np.zeros(row_count, dtype=bool)
    for start in range(0, len(deck_rows), _DECK_CHUNK):
        _, card_rows = _deck_card_slots(
            snapshot, deck_rows[start : start + _DECK_CHUNK]
        )
        result[card_rows] = True
    return result


def _deck_card_slots(
    snapshot: DeckSnapshot, deck_rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Private helper - consumers are build_deck_groups and
    deck_member_mask. Gathers the
    CSR segments of deck_rows in one pass (np.repeat over segment
    lengths, no per-deck loop).

    Inputs: snapshot, deck_rows (int64, the split's deck rows).
    Output: (group_ids int64 [slots]: position of the slot's deck in
        deck_rows, ascending; card_rows int64 [slots]:
        snapshot.card_indices there).
    Side effects: none. Exceptions: none.
    """
    group_ids, positions = _segment_positions(snapshot.deck_offsets, deck_rows)
    return group_ids, snapshot.card_indices[positions].astype(np.int64)


def _require_distinct_ascending(
    group_ids: np.ndarray, card_rows: np.ndarray, rows: CardRows
) -> None:
    """Private helper - single consumer is build_deck_groups. The deck
    snapshot's invariant, checked in one linear pass: within a deck, card
    rows strictly increase (so none repeats).

    Inputs: group_ids (ascending), card_rows (parallel), rows (for the
        message).
    Output: none. Side effects: none.
    Exceptions: ValueError if any deck repeats a card or is out of order.
    """
    same_deck = group_ids[1:] == group_ids[:-1]
    if bool(np.any(same_deck & (card_rows[1:] <= card_rows[:-1]))):
        raise ValueError(
            f"the {rows.game.value} deck snapshot lists a deck's cards out of "
            "order or twice; rebuild it"
        )


def _neighbour_slots(
    teacher: Teacher, anchor_teacher_rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Private helper - single consumer is build_neighbour_lists. The
    positions of each anchor's neighbours in teacher.neighbours'
    indices/cosines, in one pass (as _deck_card_slots).

    Inputs: teacher, anchor_teacher_rows (int64).
    Output: (group_ids int64: the anchor's position in
        anchor_teacher_rows, ascending; slots int64: positions into
        indices/cosines), cosine-descending within each anchor.
    Side effects: none. Exceptions: none.
    """
    return _segment_positions(teacher.neighbours.offsets, anchor_teacher_rows)


def _segment_positions(
    offsets: np.ndarray, segments: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Private helper - consumers are _deck_card_slots and _neighbour_slots.
    Every position of the chosen CSR segments, in one pass: np.repeat over
    the segment lengths, no per-segment loop.

    Inputs: offsets (a CSR's [segments + 1] offsets), segments (int64,
        the segments wanted, in order).
    Output: (group_ids int64: each position's index into segments,
        ascending; positions int64 into the CSR's values).
    Side effects: none. Exceptions: none.
    """
    bounds = np.asarray(offsets, dtype=np.int64)
    starts = bounds[segments]
    lengths = bounds[segments + 1] - starts
    group_ids = np.repeat(np.arange(len(segments), dtype=np.int64), lengths)
    # Each position's offset within its own segment
    segment_starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
    within = np.arange(int(lengths.sum()), dtype=np.int64) - segment_starts
    return group_ids, np.repeat(starts, lengths) + within


def _anchor_teacher_rows(
    teacher: Teacher,
    rows: CardRows,
    placement: TeacherPlacement,
    split: Split,
    allowed: np.ndarray,
) -> np.ndarray:
    """Private helper - single consumer is build_neighbour_lists. The
    teacher rows that anchor split: confident, card tier
    anchor_tier(split) (rows.anchored[split]), and their card row allowed
    (visible, and covered when required). Ascending.

    Inputs: teacher, rows, placement, split, allowed (bool [n]).
    Output: int64 teacher rows.
    Side effects: none. Exceptions: none.
    """
    confident = np.flatnonzero(teacher.table.confident)
    card_rows = placement.card_rows[confident]
    # Confident rows whose card is allowed and anchors the split
    keep = allowed[card_rows] & rows.anchored[split][card_rows]
    return confident[keep].astype(np.int64)


def _large_groups(
    group_ids: np.ndarray, members: np.ndarray, group_count: int, min_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Private helper - consumers are build_deck_groups and
    _csr_of_large_groups. The groups with at least min_size members, in
    order.

    Inputs: group_ids (int64, sorted ascending; ids in [0,
        group_count)), members (parallel), group_count (groups before the
        filter; a group with no member counts too), min_size.
    Output: (kept groups' sizes int64, their members int32 in order, the
        mask of member slots kept, the kept group ids int64 ascending).
    Side effects: none. Exceptions: none.
    """
    sizes = np.bincount(group_ids, minlength=group_count)
    large = sizes >= min_size
    keep_slot = large[group_ids]
    # Kept groups stay contiguous and in order (group_ids is sorted)
    kept_members = members[keep_slot].astype(np.int32)
    return sizes[large], kept_members, keep_slot, np.flatnonzero(large)


def _csr_of(
    sizes: list[np.ndarray], members: list[np.ndarray], weights: np.ndarray | None
) -> CsrRows:
    """Private helper - consumers are build_deck_groups and
    _csr_of_large_groups. One CsrRows from groups given in order, possibly
    in several chunks.

    Inputs: sizes (per chunk, each group's size), members (per chunk,
        int32, parallel), weights (float32 over every member, or None).
    Output: CsrRows on the CPU.
    Side effects: none. Exceptions: as CsrRows.
    """
    all_sizes = np.concatenate(sizes) if sizes else np.zeros(0, dtype=np.int64)
    offsets = np.zeros(len(all_sizes) + 1, dtype=np.int64)
    np.cumsum(all_sizes, out=offsets[1:])
    all_members = np.concatenate(members) if members else np.zeros(0, dtype=np.int32)
    return CsrRows(
        torch.from_numpy(offsets),
        torch.from_numpy(all_members),
        None if weights is None else torch.from_numpy(weights.astype(np.float32)),
    )


def _csr_of_large_groups(
    group_ids: np.ndarray,
    members: np.ndarray,
    weights: np.ndarray | None,
    group_count: int,
    min_size: int,
) -> tuple[CsrRows, int, np.ndarray]:
    """Private helper - single consumer is build_neighbour_lists. The
    groups with at least min_size members, as CSR, renumbered in order; a
    group with no member at all counts as dropped too.

    Inputs: group_ids (int64, sorted ascending; ids in [0,
        group_count)), members (int64, parallel), weights (float32,
        parallel, or None), group_count (groups before the filter),
        min_size.
    Output: (CsrRows on the CPU, dropped = group_count - kept, kept
        group ids int64 ascending).
    Side effects: none. Exceptions: none.
    """
    sizes, kept_members, keep_slot, kept = _large_groups(
        group_ids, members, group_count, min_size
    )
    kept_weights = None if weights is None else weights[keep_slot]
    csr = _csr_of([sizes], [kept_members], kept_weights)
    return csr, group_count - len(kept), kept.astype(np.int64)
