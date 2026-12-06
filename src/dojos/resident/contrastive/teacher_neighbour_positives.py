"""TeacherNeighbourPositives: a game's teacher neighbours as stars. A
block row is an anchor (column 0) and k - 1 distinct neighbours of it,
drawn uniformly or in proportion to the teacher cosines.

The tables (NeighbourTables, neighbour_tables.py) follow the anchor
rule: anchors on split S are cards of tier S only, neighbours visible
on S, each split from its own teacher view. One example is an anchor;
coverage is anchors and neighbours.

The draw runs on the device: G anchors uniformly with replacement, then
k - 1 neighbours of each without replacement by exponential keys over
the anchor's list padded to the split's longest (a host int fixed at
build): the k - 1 largest weight / E, E ~ Exp(1) (weight 1 for a
uniform draw), padding below every real key. With weighted_positives
the draw's weights are 1 for the anchor and the neighbour's cosine
weight for each neighbour; with targets (teacher-KL) each row's teacher
vector is gathered from the split's target table.
"""

from typing import NamedTuple

import numpy as np
import torch

from src.dojos.resident.contrastive.neighbour_tables import NeighbourTables
from src.dojos.resident.contrastive.positive_source import BlockDraw, PositiveLayout
from src.dojos.resident.contrastive.split_tensors import SplitTensors, drawn_positions
from src.dojos.resident.orders import StepDraws
from src.dojos.resident.resident_dojo import ResidentFootprint
from src.dojos.resident.stage_tier import DojoPart, StageTier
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
        self._max_neighbours = {
            split: tables.lists[split].max_neighbours for split in Split
        }
        self._coverage = {
            split: tables.card_rows_used(split, card_count) for split in Split
        }
        self._tensors = SplitTensors(
            {split: _tensors_of(tables, split, device) for split in Split}, device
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
            self._max_neighbours[split],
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

    def example_count(self, split: Split) -> int:
        """See PositiveSource: split's anchors.

        Example:
            >>> source.example_count(Split.TRAIN)
            7800
        """
        return int(self._tensors.host(split).anchors.shape[0])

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

    def move_to(self, tier: StageTier, parts: frozenset[DojoPart]) -> None:
        """See PositiveSource.

        Example:
            >>> source.move_to(StageTier.DEVICE, frozenset(DojoPart))
        """
        self._tensors.move_to(tier, parts)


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
    device = picks.device
    starts = tensors.offsets[picks]
    lengths = tensors.offsets[picks + 1] - starts

    # Every anchor's list, padded: positions and which are real
    columns = torch.arange(max_neighbours, device=device)
    real = columns.unsqueeze(0) < lengths.unsqueeze(1)
    positions = torch.where(
        real,
        starts.unsqueeze(1) + columns.unsqueeze(0),
        torch.zeros_like(real, dtype=torch.int64),
    )

    # Keys weight / E; padding below every real key (which is > 0)
    exponential = torch.empty(real.shape, device=device).exponential_(
        generator=generator
    )
    weights = tensors.weights[positions] if weighted else torch.ones_like(exponential)
    keys = torch.where(real, weights / exponential, torch.full_like(exponential, -1.0))
    chosen = keys.topk(count, dim=1).indices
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
