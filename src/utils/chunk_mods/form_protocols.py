"""The chunk mods' own contracts on top of the planner's (HostSelection,
HostPointerMod in ../step_planning/): ChunkPointerMod, a stage-2 form a
StagedChain holds, which also says which keys it masks on every card;
and ChunkSelection, a configured selection's form, which builds the
stage-2 mask over itself. They live here, apart from the forms, so
StagedChain and the specs depend on contracts only, and the planner
never sees them.
"""

from typing import Mapping, Protocol

import numpy as np

from src.schema.game_id import GameId
from src.utils.step_planning.host_selections import HostSelection
from src.utils.step_planning.pointer_mods import HostPointerMod


class ChunkPointerMod(HostPointerMod, Protocol):
    """Strategy: a stage-2 form in a chain (DropChunks, MaskChunks,
    SubtreeMask, ShuffleChunks)."""

    def certainly_masked_keys(self, game: GameId) -> frozenset[int]:
        """Registry ids whose whole subtree this mod collapses into one
        masked chunk on every card of game, whatever the generator draws:
        what an expansion in the same chain should leave closed. Only a
        subtree mask counts: a drop or a slot mask removes or masks slots
        without collapsing a subtree, so opening it still changes what
        survives.

        Inputs: game. Output: frozenset of registry ids (empty for every
            form but SubtreeMask over a certain group).
        Side effects: none. Exceptions: none.
        """
        ...


class ChunkSelection(HostSelection, Protocol):
    """Strategy: a configured selection's form (RateSelection,
    CountSelection, OneChunkByChance, KeyGroupSelection), what a
    SelectionSpec builds."""

    def mask_over(self, masked: Mapping[GameId, np.ndarray]) -> ChunkPointerMod:
        """The stage-2 mask over this selection (double dispatch, so
        MaskEdit asks the selection instead of testing its type): a slot
        mask for a selection of slots, a subtree mask for key groups.

        Inputs: masked (run_wide_masked_ids).
        Output: ChunkPointerMod. Side effects: none. Exceptions: none.
        """
        ...
