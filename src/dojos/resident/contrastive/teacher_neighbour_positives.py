"""TeacherNeighbourPositives: a game's teacher neighbours as stars. A
block row is an anchor (column 0) and k - 1 distinct neighbours of it,
drawn uniformly or in proportion to the teacher cosines.

The tables (NeighbourTables, neighbour_tables.py) follow the anchor
rule: anchors on split S are cards of tier S only, neighbours visible
on S, each split from its own teacher view. One example is an anchor;
coverage is anchors and neighbours.

The draw runs on the device: G anchors uniformly with replacement, then
k - 1 neighbours of each without replacement
(distinct_draws.weighted_distinct_columns) over the anchor's list padded
to the split's longest (a host int fixed at build), weight 1 for a
uniform draw. With weighted_positives
the draw's weights are 1 for the anchor and the neighbour's cosine
weight for each neighbour; with targets (teacher-KL) each row's teacher
vector is gathered from the split's target table.

HostTeacherNeighbours is its host half (the step planner's drafters):
the same draw from the lists' host copies (host_draws.py). Its blocks
carry no targets: a planned dojo gathers them on the device from the
block's card rows.
"""

from dataclasses import dataclass, field
from typing import Mapping, NamedTuple

import numpy as np
import torch

from src.dojos.resident.contrastive import host_draws
from src.dojos.resident.contrastive.distinct_draws import (
    padded_spans,
    weighted_distinct_columns,
)
from src.dojos.resident.contrastive.neighbour_tables import (
    NeighbourLists,
    NeighbourTables,
)
from src.dojos.resident.contrastive.positive_source import (
    BlockDraw,
    HostBlock,
    PositiveLayout,
)
from src.dojos.resident.split_tensors import SplitTensors, drawn_positions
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
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.device_copy import pinned_host_tensor


class NeighbourTensors(NamedTuple):
    """One split's tables as tensors (host pinned, or on the device).

    anchors: int64 [A]. offsets: int64 [A + 1]. members: int64 [m].
    weights: float32 [m]. targets: float32 [card rows, D] or None.
    """

    anchors: torch.Tensor
    offsets: torch.Tensor
    members: torch.Tensor
    weights: torch.Tensor
    targets: torch.Tensor | None


class NeighbourSlicer:
    """Satisfies TableSlicer[NeighbourTensors]: a slice is a set of
    anchors with their neighbour lists (members and weights re-packed,
    offsets rebuilt); targets (per card row) stay whole."""

    def require_shaped(self, tensors: NeighbourTensors) -> None:
        """See TableSlicer: offsets one longer than anchors, members and
        weights as long as the last offset.

        Example:
            >>> NeighbourSlicer().require_shaped(tensors)
        """
        anchors = int(tensors.anchors.shape[0])
        if tensors.offsets.shape != (anchors + 1,):
            raise ValueError(f"{anchors} anchors need {anchors + 1} offsets")
        entries = int(tensors.offsets[-1])
        if tensors.members.shape != (entries,) or tensors.weights.shape != (entries,):
            raise ValueError(f"members and weights need {entries} entries")

    def example_count(self, tensors: NeighbourTensors) -> int:
        """See TableSlicer: the anchors.

        Example:
            >>> NeighbourSlicer().example_count(tensors)
            7800
        """
        return int(tensors.anchors.shape[0])

    def sliced(self, tensors: NeighbourTensors, ids: torch.Tensor) -> NeighbourTensors:
        """See TableSlicer: anchors ids with their lists, in ids order.

        Example:
            >>> NeighbourSlicer().sliced(tensors, torch.tensor([0, 3])).anchors
            tensor([17, 402])
        """
        starts = tensors.offsets[ids]
        lengths = tensors.offsets[ids + 1] - starts
        offsets = torch.zeros(len(ids) + 1, dtype=tensors.offsets.dtype)
        offsets[1:] = torch.cumsum(lengths, 0)

        # Each kept entry's source position: its list's start plus its rank
        shift = torch.repeat_interleave(starts - offsets[:-1], lengths)
        entries = shift + torch.arange(int(offsets[-1]), dtype=shift.dtype)
        return NeighbourTensors(
            anchors=tensors.anchors[ids],
            offsets=offsets,
            members=tensors.members[entries],
            weights=tensors.weights[entries],
            targets=tensors.targets,
        )

    def sliced_bytes(self, tensors: NeighbourTensors, ids: torch.Tensor) -> int:
        """See TableSlicer: from the offsets (no copy).

        Example:
            >>> NeighbourSlicer().sliced_bytes(tensors, torch.tensor([0, 3]))
            112
        """
        entries = int((tensors.offsets[ids + 1] - tensors.offsets[ids]).sum())
        result = len(ids) * tensors.anchors.element_size()
        result += (len(ids) + 1) * tensors.offsets.element_size()
        result += entries * (
            tensors.members.element_size() + tensors.weights.element_size()
        )
        if tensors.targets is not None:
            result += tensors.targets.numel() * tensors.targets.element_size()
        return result


class TeacherNeighbourPositives:
    """Satisfies PositiveSource: stars of teacher neighbours."""

    def __init__(
        self,
        game: GameId,
        tables: NeighbourTables,
        card_count: int,
        per_group: int,
        device: torch.device,
        *,
        weighted_draw: bool,
        weighted_positives: bool,
    ) -> None:
        """Inputs: game, tables (built with min_neighbours = per_group -
            1), card_count (the game's card rows), per_group (k >= 2),
            device; weighted_draw (neighbours in proportion to the
            cosines) and weighted_positives (anchor-neighbour pairs
            weighted by the cosines), keyword-only.
        Output: none. Side effects: copies the tables into host tensors
            (pinned_host_tensor).
        Exceptions: ValueError for k < 2, or a split with an anchor of
            fewer than k - 1 neighbours (tables built for another k).

        Example:
            >>> TeacherNeighbourPositives(GameId.MTG, tables, 35000, 2, device,
            ...     weighted_draw=False, weighted_positives=False)
        """
        # Validate inputs: k, and every anchor holding k - 1 neighbours
        if per_group < 2:
            raise ValueError(f"per_group must be >= 2, got {per_group}")
        _require_lists_hold(tables, per_group - 1)

        self._game = game
        self._per_group = per_group
        self._weighted_draw = weighted_draw
        self._weighted_positives = weighted_positives

        # Host facts read once; the tables live on as tensors only
        self._coverage = {
            split: tables.card_rows_used(split, card_count) for split in Split
        }
        self._tensors = SplitTensors(
            {split: _tensors_of(tables, split, device) for split in Split},
            device,
            NeighbourSlicer(),
        )
        self._host = HostTeacherNeighbours(
            game=game,
            per_group=per_group,
            lists={split: _host_lists(self._tensors.host(split)) for split in Split},
            weighted_draw=weighted_draw,
            weighted_positives=weighted_positives,
        )

    @property
    def game(self) -> GameId:
        """See PositiveSource.

        Example:
            >>> source.game
            <GameId.MTG: 'mtg'>
        """
        return self._game

    @property
    def layout(self) -> PositiveLayout:
        """See PositiveSource: STAR.

        Example:
            >>> source.layout
            <PositiveLayout.STAR: 'star'>
        """
        return PositiveLayout.STAR

    @property
    def per_group(self) -> int:
        """See PositiveSource.

        Example:
            >>> source.per_group
            2
        """
        return self._per_group

    def draw(self, split: Split, groups: int, draws: StepDraws) -> BlockDraw:
        """See PositiveSource: G anchors with replacement, then k - 1
        distinct neighbours each (module docstring).

        Example:
            >>> source.draw(Split.TRAIN, 512, draws).rows.shape
            torch.Size([512, 2])
        """
        tensors = self._tensors.of(split)

        # G anchors, uniformly with replacement (positions in the list)
        picks = drawn_positions(
            tensors.anchors.shape[0], groups, draws.device, tensors.anchors.device
        )

        # k - 1 distinct neighbours of each, by exponential keys
        slots = _neighbour_slots(
            tensors,
            picks,
            self._host.max_neighbours[split],
            self._per_group - 1,
            draws.device,
            weighted=self._weighted_draw,
        )

        # The block rows, their weights and targets
        rows = torch.cat(
            [tensors.anchors[picks].unsqueeze(1), tensors.members[slots]], dim=1
        )
        weights = None
        if self._weighted_positives:
            weights = _star_weights(tensors.weights[slots])
        targets = None if tensors.targets is None else tensors.targets[rows]
        return BlockDraw(rows, weights, targets)

    def host_positives(self) -> "HostTeacherNeighbours":
        """See PositiveSource: the lists' host copies.

        Example:
            >>> source.host_positives().layout
            <PositiveLayout.STAR: 'star'>
        """
        return self._host

    def device_targets(self, split: Split) -> torch.Tensor | None:
        """See PositiveSource: the split's target table (teacher-KL), on
        its part's tier.

        Example:
            >>> source.device_targets(Split.TRAIN).shape
            torch.Size([13, 4])
        """
        return self._tensors.of(split).targets

    def resident_ids(self, split: Split) -> np.ndarray | None:
        """See PositiveSource.

        Example:
            >>> source.resident_ids(Split.TRAIN) is None
            True
        """
        return self._tensors.resident_ids(split)

    def example_count(self, split: Split) -> int:
        """See PositiveSource: split's anchors.

        Example:
            >>> source.example_count(Split.TRAIN)
            7800
        """
        return self._tensors.example_count(split)

    def card_rows_used(self, split: Split) -> np.ndarray:
        """See PositiveSource: split's anchors and their neighbours.

        Example:
            >>> source.card_rows_used(Split.TRAIN).sum()
            8120
        """
        return self._coverage[split]

    def deck_sources(self) -> frozenset[DeckSourceId]:
        """See PositiveSource: none (the teacher read the decks).

        Example:
            >>> source.deck_sources()
            frozenset()
        """
        return frozenset()

    def footprint(self) -> ResidentFootprint:
        """See PositiveSource: its lists (and targets).

        Example:
            >>> source.footprint().train_table_bytes
            412000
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


@dataclass(frozen=True, eq=False)
class HostTeacherNeighbours:
    """Satisfies HostPositives: TeacherNeighbourPositives' host half. An
    example id is a position in lists[split].anchors.

    lists: per split, the NeighbourLists (host arrays, views of the
    source's pinned copies); weighted_draw, weighted_positives: as the
    source's. max_neighbours (per split, the longest list: the weighted
    draw's width) is derived.
    """

    game: GameId
    per_group: int
    lists: Mapping[Split, NeighbourLists]
    weighted_draw: bool
    weighted_positives: bool
    max_neighbours: Mapping[Split, int] = field(init=False)

    def __post_init__(self) -> None:
        """Derive max_neighbours from lists.
        Inputs: none. Output: none. Side effects: sets max_neighbours.
        Exceptions: none.

        Example:
            >>> host.max_neighbours[Split.TRAIN]
            4
        """
        longest = {split: lists.max_neighbours for split, lists in self.lists.items()}
        object.__setattr__(self, "max_neighbours", longest)

    @property
    def layout(self) -> PositiveLayout:
        """See HostPositives: STAR.

        Example:
            >>> host.layout
            <PositiveLayout.STAR: 'star'>
        """
        return PositiveLayout.STAR

    def example_count(self, split: Split) -> int:
        """See HostPositives.

        Example:
            >>> host.example_count(Split.TEST)
            1
        """
        return len(self.lists[split].anchors)

    def block_of(
        self, split: Split, example_ids: np.ndarray, generator: np.random.Generator
    ) -> HostBlock:
        """See HostPositives: each anchor, then k - 1 distinct neighbours
        of it (uniform, or in proportion to the cosines); with
        weighted_positives, weights 1 for the anchor and the cosines. A
        uniform draw is Floyd's over each list (the device form's
        exponential keys of weight 1 draw the same subsets).

        Example:
            >>> rng = np.random.default_rng(0)
            >>> host.block_of(Split.TRAIN, np.array([0, 0]), rng).rows[:, 0]
            array([17, 17])
        """
        lists = self.lists[split]
        count = self.per_group - 1
        starts = lists.offsets[example_ids]
        lengths = lists.offsets[example_ids + 1] - starts

        # k - 1 distinct neighbours of each: by the cosines, or uniformly
        if self.weighted_draw:
            positions, real = host_draws.padded_spans(
                starts, lengths, self.max_neighbours[split]
            )
            chosen = host_draws.weighted_distinct_columns(
                lists.weights[positions], real, count, generator
            )
            slots = np.take_along_axis(positions, chosen, axis=1)
        else:
            picks = host_draws.distinct_positions(lengths, count, generator)
            slots = starts[:, None] + picks

        # The block rows and, with weighted positives, their weights
        rows = np.concatenate(
            [lists.anchors[example_ids][:, None], lists.members[slots]], axis=1
        )
        star = None
        if self.weighted_positives:
            star = _host_star_weights(lists.weights[slots])
        return HostBlock(rows.astype(np.int64), star)


def _host_lists(tensors: NeighbourTensors) -> NeighbourLists:
    """Views of a split's pinned host tensors as NeighbourLists (no copy:
    the host half shares the source's host tables).

    Private helper - single caller is TeacherNeighbourPositives.__init__.
    Inputs: tensors (SplitTensors.host's). Output: NeighbourLists.
    Side effects: none. Exceptions: none.
    """
    return NeighbourLists(
        anchors=tensors.anchors.numpy(),
        offsets=tensors.offsets.numpy(),
        members=tensors.members.numpy(),
        weights=tensors.weights.numpy(),
    )


def _host_star_weights(neighbour_weights: np.ndarray) -> np.ndarray:
    """[n, k] weights: 1 for the anchor column, then the neighbours'.

    Private helper - single caller is HostTeacherNeighbours.block_of.
    Inputs: neighbour_weights (float32 [n, k - 1]). Output: float32
    [n, k]. Side effects: none. Exceptions: none.
    """
    anchors = np.ones((len(neighbour_weights), 1), dtype=np.float32)
    return np.concatenate([anchors, neighbour_weights.astype(np.float32)], axis=1)


def _neighbour_slots(
    tensors: NeighbourTensors,
    picks: torch.Tensor,
    max_neighbours: int,
    count: int,
    generator: torch.Generator,
    *,
    weighted: bool,
) -> torch.Tensor:
    """count distinct positions in members per picked anchor, by
    exponential keys over its list padded to max_neighbours.

    Private helper - single caller is TeacherNeighbourPositives.draw.
    Inputs: tensors (the split's), picks (int64 [G], anchor positions),
    max_neighbours (host int >= count), count (k - 1), generator,
    weighted (keyword). Output: int64 [G, count], positions into members.
    Side effects: advances generator. Exceptions: none.
    """
    starts = tensors.offsets[picks]
    lengths = tensors.offsets[picks + 1] - starts

    # Every anchor's list, padded: positions and which are real
    positions, real = padded_spans(starts, lengths, max_neighbours)

    # count real columns, in proportion to the weights (or uniformly)
    if weighted:
        weights = tensors.weights[positions]
    else:
        weights = torch.ones(real.shape, device=picks.device)
    chosen = weighted_distinct_columns(weights, real, count, generator)
    return positions.gather(1, chosen)


def _star_weights(neighbour_weights: torch.Tensor) -> torch.Tensor:
    """[G, k] weights: 1 for the anchor column, then the neighbours'.

    Private helper - single caller is TeacherNeighbourPositives.draw.
    Inputs: neighbour_weights (float32 [G, k - 1]). Output: float32
    [G, k]. Side effects: none. Exceptions: none.
    """
    anchors = neighbour_weights.new_ones((neighbour_weights.shape[0], 1))
    return torch.cat([anchors, neighbour_weights], dim=1)


def _tensors_of(
    tables: NeighbourTables, split: Split, device: torch.device
) -> NeighbourTensors:
    """split's tables as pinned host tensors.

    Private helper - single caller is TeacherNeighbourPositives.__init__.
    Inputs: tables, split, device. Output: NeighbourTensors.
    Side effects: copies (pinned_host_tensor). Exceptions: none.
    """
    lists = tables.lists[split]
    targets = None
    if tables.targets is not None:
        targets = pinned_host_tensor(tables.targets[split], device)
    return NeighbourTensors(
        anchors=pinned_host_tensor(lists.anchors, device),
        offsets=pinned_host_tensor(lists.offsets, device),
        members=pinned_host_tensor(lists.members, device),
        weights=pinned_host_tensor(lists.weights, device),
        targets=targets,
    )


def _require_lists_hold(tables: NeighbourTables, count: int) -> None:
    """Raise unless every anchor of every split has at least count
    neighbours.

    Private helper - single caller is TeacherNeighbourPositives.__init__.
    Inputs: tables, count (k - 1). Output: none. Side effects: none.
    Exceptions: ValueError naming the split.
    """
    for split, lists in tables.lists.items():
        lengths = np.diff(lists.offsets)
        if len(lengths) and int(lengths.min()) < count:
            raise ValueError(
                f"split {split.value}: an anchor has {int(lengths.min())} neighbours, "
                f"fewer than k - 1 = {count} (tables built for another k)"
            )
