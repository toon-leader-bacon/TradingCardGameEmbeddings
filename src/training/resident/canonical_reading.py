"""CanonicalCardReader: fixed card lists read through the step planner at
one base depth with no mods, embedded block by block (plans/
step_planner.md, "One path"): how round scoring and the final check get
their cards' embeddings. Each list is a FixedCardsCursor under the one
empty chain; each block is planned into one bay (B_max = embed_rows,
W_max = the widest card at the depth), assembled on the device
(PlannedAssembler) and embedded, and only its kept cards' rows kept.

The assembler's copy is synchronous and never shares the bay's storage,
so each block's fill may follow the last block's assembly at once; the
bay is pageable (a pinned one buys nothing for a blocking copy).
"""

from typing import Mapping, Protocol

import numpy as np
import torch

from src.data_refinement.card_chunking.frontier_depth import FrontierDepth
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.schema.game_id import GameId
from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.chain_planning import planned_chains_of
from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.chunk_mods.planned_assembly import PlannedAssembler
from src.utils.chunk_mods.staged_chain import EMPTY_CHAIN
from src.utils.step_planning.example_cursors import FixedCardsCursor
from src.utils.step_planning.forest_shapes import ForestShapes, forest_shapes_of
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import StepPlanner

# The canonical chain draws nothing, so one fixed seed serves every block
_SEEDS = np.random.SeedSequence(0)


class BatchEmbedder(Protocol):
    """What CanonicalCardReader runs blocks through: one float embedding
    row per card of a batch. A ChunkedCardModel is one; so are the final
    check's controls (final_encoders.FrozenMeanEmbedder)."""

    def __call__(self, batch: ChunkBatch, groups: CardGroups) -> torch.Tensor:
        """Inputs: batch, groups (one row per card). Output: float
        [batch.card_count, D]. Side effects: device work. Exceptions:
        the embedder's."""
        ...


class CanonicalCardReader:
    """Embeds card rows of X's games, unmodified, at one base depth."""

    def __init__(
        self,
        tables: ChunkTables,
        chunk_snapshots: Mapping[GameId, ChunkSnapshot],
        depth: FrontierDepth,
        embed_rows: int,
    ) -> None:
        """Inputs: tables (X), chunk_snapshots (the ones X was built
            from, every game of X), depth (the model's canonical depth;
            any base depth, -1 included), embed_rows (cards per model
            call, >= 1: the run's step budget).
        Output: none. Side effects: builds the forest shapes at depth
            (host); allocates one bay.
        Exceptions: ValueError for embed_rows < 1, snapshots other than
            X's (forest_shapes_of), or a depth a game cannot be read at.

        Example:
            >>> reader = CanonicalCardReader(tables, snapshots, FIELD_DEPTH, 1024)
        """
        if embed_rows < 1:
            raise ValueError(f"embed_rows must be >= 1, got {embed_rows}")
        shapes = forest_shapes_of(chunk_snapshots, tables, (depth,))

        # One empty chain at depth, a bay as wide as its widest card
        chains, vector_mods = planned_chains_of((EMPTY_CHAIN.at_depth(depth),))
        limits = StepLimits.padded(embed_rows, _widest_card(shapes, depth))
        self._tables = tables
        self._limits = limits
        self._planner = StepPlanner(shapes, chains, limits)
        self._bay = StepBuffers.allocate(
            limits, 1, pinned=False, vector_mods=len(vector_mods)
        )
        self._assembler = PlannedAssembler(tables, vector_mods)
        self._vector_mods = len(vector_mods)
        self._generator = torch.Generator(device=tables.device)

    @property
    def tables(self) -> ChunkTables:
        """X. Inputs: none. Output: ChunkTables. Side effects: none.
        Exceptions: none."""
        return self._tables

    @property
    def limits(self) -> StepLimits:
        """Each block's bay: B_max = embed_rows, W_max = the widest card.
        Inputs: none. Output: StepLimits. Side effects: none.
        Exceptions: none."""
        return self._limits

    def embedded(
        self, model: BatchEmbedder, game: GameId, rows: np.ndarray
    ) -> torch.Tensor:
        """rows' embeddings, in row order, embed_rows cards per model call.
        The caller sets the model's mode and gradient context (scoring:
        eval, no_grad).

        Inputs: model (on X's device), game (one of X's), rows (int64
            card rows of game, at least one; repeats allowed).
        Output: float32 [len(rows), D] on X's device.
        Side effects: host planning, device work.
        Exceptions: ValueError for no row, a game not in X or a row
            outside the game (the planner's checks); whatever the model
            raises.

        Example:
            >>> reader.embedded(model, GameId.MTG, scored_rows).shape
            torch.Size([30000, 256])
        """
        blocks: list[torch.Tensor] = []

        # Validate inputs
        if len(rows) == 0:
            raise ValueError(f"no {game.value} row to embed")

        # One device set for the call, freed with it (a bay's arrays: small
        # beside the embeddings the call returns)
        on_device = DeviceStep.allocate(
            self._limits, self._vector_mods, self._tables.device
        )

        # Each block: planned, copied, assembled, embedded; its kept rows kept
        cursor = FixedCardsCursor(game, rows, 0)
        peek = self._limits.examples_to_peek(1)
        while (candidates := cursor.peek(peek)).example_count:
            fill = self._planner.plan(candidates, _SEEDS, self._bay)
            cursor.advance(fill.examples_kept)
            on_device.copy_from(self._bay, non_blocking=False)
            planned = self._assembler.assembled(on_device, self._generator)
            blocks.append(model(planned.batch, planned.groups)[: fill.cards].float())
        return torch.cat(blocks)


def _widest_card(shapes: ForestShapes, depth: FrontierDepth) -> int:
    """The most pointers any card of the run holds at depth (at least 1).

    Private helper - single consumer is CanonicalCardReader.__init__.
    Inputs: shapes (holding depth), depth. Output: int >= 1.
    Side effects: none. Exceptions: none.
    """
    return max(int(shapes.card_pointers[depth].lengths.max(initial=0)), 1)
