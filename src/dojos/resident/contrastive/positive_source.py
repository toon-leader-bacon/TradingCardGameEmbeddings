"""What a contrastive dojo's positives come from (PositiveSource) and what
one draw gives (BlockDraw).

Every source returns the same draw shape, a [G, k] block of one game's
card rows with each block row one group and one example, so a style
never branches on its source. Which pairs inside a block row are
positive is the style's: the single card style makes each block row a
clique. k is fixed when the source is built (a deck source drops decks
with fewer than k visible entries then); the spec requires k >= 2.

Sources hold their own per-split tables (SplitIds) and report the
shared deck tables they read; neither the style nor the trainer sees
them.
"""

from typing import NamedTuple, Protocol

import numpy as np
from torch import Tensor

from src.dojos.resident.orders import StepDraws
from src.dojos.resident.resident_dojo import ResidentFootprint
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.splits import Split


class BlockDraw(NamedTuple):
    """One draw: rows int64 [G, k] on the device, card snapshot rows of
    the source's game, each block row one group (never the Unknown
    sentinel)."""

    rows: Tensor

    @property
    def examples(self) -> int:
        """G, one example per block row (tensor metadata, no device read).
        Inputs: none. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> BlockDraw(torch.zeros(3, 2, dtype=torch.long)).examples
            3
        """
        return int(self.rows.shape[0])


class PositiveSource(Protocol):
    """Strategy: what belongs together on each split."""

    @property
    def game(self) -> GameId:
        """The game whose card rows it draws. Inputs: none.
        Output: GameId. Side effects: none. Exceptions: none.

        Example:
            >>> source.game
            <GameId.MTG: 'mtg'>
        """
        ...

    @property
    def per_group(self) -> int:
        """k, the rows of each block row (fixed at build). Inputs: none.
        Output: int >= 1. Side effects: none. Exceptions: none.

        Example:
            >>> source.per_group
            2
        """
        ...

    def draw(self, split: Split, groups: int, draws: StepDraws) -> BlockDraw:
        """groups block rows of split, drawn with replacement on the
        device.

        Inputs: split (example_count(split) >= 1: the caller's check),
            groups (G >= 1, a host int), draws (device generator used).
        Output: BlockDraw with rows [groups, per_group].
        Side effects: advances draws.device; no host read.
        Exceptions: none (an empty split fails inside torch).

        Example:
            >>> source.draw(Split.TRAIN, 512, draws).rows.shape
            torch.Size([512, 2])
        """
        ...

    def example_count(self, split: Split) -> int:
        """split's examples (usable decks, anchor cards), from the host.
        Inputs: split. Output: int >= 0. Side effects: none.
        Exceptions: none.

        Example:
            >>> source.example_count(Split.TRAIN)
            48213
        """
        ...

    def card_rows_used(self, split: Split) -> np.ndarray:
        """Which of the game's card rows its task data covers on split
        (host bool [card rows]); all False for a source that covers
        nothing (self pairs). Inputs: split. Output: bool array.
        Side effects: none. Exceptions: none.

        Example:
            >>> source.card_rows_used(Split.TRAIN).sum()
            8021
        """
        ...

    def deck_sources(self) -> frozenset[DeckSourceId]:
        """The shared deck tables it reads. Inputs: none.
        Output: frozenset. Side effects: none. Exceptions: none.

        Example:
            >>> source.deck_sources()
            frozenset({DeckSourceId(game=<GameId.MTG: 'mtg'>, box='main')})
        """
        ...

    def footprint(self) -> ResidentFootprint:
        """Its own tables' sizes (head_parameters 0). Inputs: none.
        Output: ResidentFootprint. Side effects: none. Exceptions: none.

        Example:
            >>> source.footprint().head_parameters
            0
        """
        ...

    def move_to(self, tier: StageTier, parts: frozenset[DojoPart]) -> None:
        """Move its own tables' parts to tier (HEAD ignored). Inputs:
        tier, parts. Output: none. Side effects: host/device copies.
        Exceptions: torch.OutOfMemoryError.

        Example:
            >>> source.move_to(StageTier.DEVICE, frozenset(DojoPart))
        """
        ...
