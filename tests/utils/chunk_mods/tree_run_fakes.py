"""A small tree run for the host-stage tests: Gundam and nested Pokemon
cards chunked as trees (or the two plain games as fields), their tables,
forest shapes and mod context, and helpers to plan their cards."""

from pathlib import Path
from typing import Any

import numpy as np

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    AllLeaves,
    FrontierDepth,
    Levels,
)
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.chain_planning import planned_chains_of
from src.utils.chunk_mods.expand_fields import ExpandFields
from src.utils.chunk_mods.selection_forms import RateSelection
from src.utils.chunk_mods.staged_chain import StagedChain
from src.utils.step_planning.example_cursors import FixedCardsCursor
from src.utils.step_planning.forest_shapes import ForestShapes, forest_shapes_of
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.host_selections import HostSelection
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.slot_budget import ReservedExpansion
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import PlannedChain, StepPlanner
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import (
    GUNDAM_CARDS,
    game_files,
    two_games,
)
from tests.utils.step_planning.bay_views import padded_ids, padded_weights

# Pika: name, attacks (Zap: name, cost; Tail: name), hp. Plain: name,
# faces (front, back: art). The empty card is the Unknown row's twin.
NESTED_CARDS = [
    {
        "name": "Pika",
        "attacks": [{"name": "Zap", "cost": ["L", "C"]}, {"name": "Tail"}],
        "hp": 60,
    },
    {"name": "Plain", "faces": {"front": "f", "back": {"art": "a"}}},
    {},
]
TREE_DEPTHS: tuple[FrontierDepth, ...] = (FIELD_DEPTH, Levels(2), AllLeaves())
TREE_LIMITS = StepLimits(16, 256)
EVERY_SLOT = RateSelection(1.0)


class TreeRun:
    """A tree run of Gundam and the nested Pokemon cards (or a field run
    of the two plain games, or of Gundam and the nested cards when
    nested), its tables and shapes."""

    def __init__(
        self,
        root: Path,
        kind: ChunkerKind = ChunkerKind.TREE,
        nested: bool = False,
        pokemon_cards: list[dict[str, Any]] = NESTED_CARDS,
    ) -> None:
        if kind is ChunkerKind.TREE or nested:
            files = {
                GameId.GUNDAM: game_files(root, GameId.GUNDAM, GUNDAM_CARDS, kind),
                GameId.POKEMON: game_files(root, GameId.POKEMON, pokemon_cards, kind),
            }
        else:
            files = two_games(root, kind)
        snapshots = {g: f.chunk_snapshot for g, f in files.items()}
        self.chunk_snapshots: dict[GameId, ChunkSnapshot] = snapshots
        depths = TREE_DEPTHS if kind is ChunkerKind.TREE else (FIELD_DEPTH,)
        self.tables: ChunkTables = ChunkTables.build(snapshots, frozen_encoder(), CPU)
        self.shapes: ForestShapes = forest_shapes_of(snapshots, self.tables, depths)
        self.context = ChunkModContext.of(
            self.tables,
            {g: f.card_snapshot for g, f in files.items()},
            HoldoutSpec(3, (8, 1, 1), frozenset({GameId.GUNDAM})),
            None,
        )

    def key_id(self, game: GameId, key: str) -> int:
        return self.tables.registry.id_of(game, key)

    def expand(
        self,
        depth: FrontierDepth = AllLeaves(),
        selection: HostSelection = EVERY_SLOT,
        skipped: frozenset[int] = frozenset(),
    ) -> ExpandFields:
        mask = self.tables.key_tree.subtree_mask(skipped)
        return ExpandFields(selection, depth, mask)

    def planned(
        self,
        game: GameId,
        chains: tuple[PlannedChain, ...],
        chain_index: int = 0,
        limits: StepLimits = TREE_LIMITS,
        seed: int = 0,
        vector_mods: int = 0,
    ) -> tuple[StepBuffers, int]:
        """game's cards planned under chains[chain_index]: the bay and its
        expansions the budget refused."""
        planner = StepPlanner(self.shapes, chains, limits, ReservedExpansion(0.0))
        bay = StepBuffers.allocate(limits, 1, pinned=False, vector_mods=vector_mods)
        rows = np.arange(self.tables.chunks_of(game).card_count)
        cursor = FixedCardsCursor(game, rows, chain_index)
        fill = planner.plan(cursor.peek(len(rows)), np.random.SeedSequence(seed), bay)
        return bay, fill.expansions_refused

    def planned_staged(
        self, game: GameId, chain: StagedChain, seed: int = 0
    ) -> StepBuffers:
        """game's cards planned under chain alone (its forms through
        planned_chains_of, its vector mods numbered): the bay."""
        chains, table = planned_chains_of((chain,))
        bay, _ = self.planned(game, chains, seed=seed, vector_mods=len(table))
        return bay

    def row_with(self, game: GameId, key: str) -> int:
        """The card row whose base-depth-1 pointers hold key."""
        cards = base_cards(self, game)
        keys = self.shapes.chunk_key_ids[cards.pointers.ids]
        slot = int(np.flatnonzero(keys == self.key_id(game, key))[0])
        return int(cards.pointers.owners()[slot])

    def keys_in(self, bay: StepBuffers, row: int) -> list[int]:
        """Card row's real slots' key ids, in slot order."""
        ids = padded_ids(bay)[row][padded_weights(bay)[row] > 0].long()
        return self.tables.run_chunk_key_ids[ids].tolist()


def base_cards(run: TreeRun, game: GameId) -> HostCardChunks:
    rows = np.arange(run.tables.chunks_of(game).card_count)
    pointers = run.shapes.pointers_at(FIELD_DEPTH, run.shapes.cards_of(game, rows))
    return HostCardChunks.unit_weighted(game, pointers, pointers.lengths == 0)
