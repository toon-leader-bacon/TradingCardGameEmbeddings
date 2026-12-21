"""SelfPairPositives: a game's cards as their own positives. A block row
is one anchor card repeated k times; the dojo's task chain (its variant
mods, drawn per row) makes the copies differ, so recognising a card
under mods is the task.

Anchors on split S are the cards of S's own tier (holdout.own_tier:
VALIDATION anchors are cards never trained on), never the Unknown
sentinel; drawn uniformly with replacement. Self pairs cover no rows
(card_rows_used is all False), so a self-pair dojo never empties a
misfit one. Misfits are self pairs whose anchors also leave out the
rows other dojos cover (excluded: DojoBuildContext.covered_rows).

HostSelfPairs is its host half (the step planner's drafters): an
example's block row is its anchor k times, no draw.
"""

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.dojos.resident.contrastive.positive_source import (
    BlockDraw,
    HostBlock,
    PositiveLayout,
)
from src.dojos.resident.split_tensors import SplitIds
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
from src.schema.holdout import HoldoutSpec, own_tier
from src.schema.splits import Split


class SelfPairPositives:
    """Satisfies PositiveSource: each split's own-tier cards (less the
    excluded ones)."""

    def __init__(
        self,
        card_snapshot: CardSnapshot,
        holdout: HoldoutSpec,
        per_group: int,
        device: torch.device,
        excluded: Mapping[Split, np.ndarray] | None = None,
    ) -> None:
        """Inputs: card_snapshot (the game's, X's rows), holdout,
            per_group (k >= 1), device, excluded (per split, bool [card
            rows]: rows never anchors; None leaves none out).
        Output: none. Side effects: one tier lookup per card and tier
            (tier_mask).
        Exceptions: ValueError for k < 1, or an excluded mask of another
            shape or missing a split.

        Example:
            >>> SelfPairPositives(cards, holdout, 2, device)
        """
        if per_group < 1:
            raise ValueError(f"per_group must be >= 1, got {per_group}")
        self._game = card_snapshot.source_game
        self._per_group = per_group
        self._card_count = card_snapshot.card_count
        anchors = {
            split: _anchor_rows(card_snapshot, holdout, split, excluded)
            for split in Split
        }
        self._anchors = SplitIds(anchors, device)
        self._host = HostSelfPairs(self._game, per_group, anchors)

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
        """See PositiveSource: CLIQUE (a block row's copies are positives).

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
        """See PositiveSource: G anchors with replacement, each k times.

        Example:
            >>> rows = source.draw(Split.VALIDATION, 4, draws).rows
            >>> bool((rows[:, 0] == rows[:, 1]).all())
            True
        """
        # G anchors, uniformly with replacement, each repeated k times
        anchors = self._anchors.drawn(split, groups, draws.device)
        rows = anchors.unsqueeze(1).expand(groups, self._per_group)
        return BlockDraw(rows.contiguous())

    def host_positives(self) -> "HostSelfPairs":
        """See PositiveSource: the anchor rows.

        Example:
            >>> source.host_positives().per_group
            2
        """
        return self._host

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
            >>> source.resident_ids(Split.TRAIN) is None
            True
        """
        return self._anchors.resident_ids(split)

    def example_count(self, split: Split) -> int:
        """See PositiveSource: anchor cards of split's own tier.

        Example:
            >>> source.example_count(Split.VALIDATION)
            3466
        """
        return self._anchors.count(split)

    def card_rows_used(self, split: Split) -> np.ndarray:
        """See PositiveSource: all False.

        Example:
            >>> source.card_rows_used(Split.TRAIN).any()
            False
        """
        return np.zeros(self._card_count, dtype=bool)

    def deck_sources(self) -> frozenset[DeckSourceId]:
        """See PositiveSource: none.

        Example:
            >>> source.deck_sources()
            frozenset()
        """
        return frozenset()

    def footprint(self) -> ResidentFootprint:
        """See PositiveSource: its anchor rows.

        Example:
            >>> source.footprint().train_table_bytes
            221864
        """
        return self._anchors.footprint()

    def slice_bytes(self, part: DojoPart, example_slice: ExampleSlice) -> int:
        """See PositiveSource.

        Example:
            >>> source.slice_bytes(DojoPart.TRAIN_TABLES, ExampleSlice(0, 1000))
            8000
        """
        return self._anchors.slice_bytes(part, example_slice)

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
        self._anchors.move_to(tier, parts, slices)


@dataclass(frozen=True, eq=False)
class HostSelfPairs:
    """Satisfies HostPositives: SelfPairPositives' host half. An example
    id is a position in anchors[split] (int64 card rows, ascending)."""

    game: GameId
    per_group: int
    anchors: Mapping[Split, np.ndarray]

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
        return len(self.anchors[split])

    def block_of(
        self, split: Split, example_ids: np.ndarray, generator: np.random.Generator
    ) -> HostBlock:
        """See HostPositives: each anchor k times; draws nothing.

        Example:
            >>> host.block_of(Split.TRAIN, np.array([0]), np.random.default_rng(0)).rows
            array([[17, 17]])
        """
        anchors = self.anchors[split][example_ids]
        return HostBlock(np.repeat(anchors[:, None], self.per_group, axis=1))


def _anchor_rows(
    card_snapshot: CardSnapshot,
    holdout: HoldoutSpec,
    split: Split,
    excluded: Mapping[Split, np.ndarray] | None,
) -> np.ndarray:
    """The rows of split's own tier that are not excluded, never the
    Unknown sentinel (tier_mask excludes it).

    Private helper - single caller is SelfPairPositives.__init__.
    Inputs: card_snapshot, holdout, split, excluded.
    Output: int64 [n] ascending. Side effects: none.
    Exceptions: ValueError for an excluded mask missing split or of
    another shape than [card rows].
    """
    mask = card_snapshot.tier_mask(holdout, frozenset({own_tier(split)}))
    if excluded is not None:
        left_out = excluded.get(split)
        if left_out is None or left_out.shape != mask.shape:
            raise ValueError(
                f"split {split.value}: the excluded rows must be bool "
                f"[{card_snapshot.card_count}], got "
                f"{None if left_out is None else left_out.shape}"
            )
        mask &= ~left_out
    return np.flatnonzero(mask).astype(np.int64)
