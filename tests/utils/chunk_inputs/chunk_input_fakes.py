"""Small real chunk snapshots for two games, built in a temporary
directory, for the chunk_inputs tests; a run's mod context over them;
canonical_batch, the cards gathered straight from X (the golden
reference the planned path must match); and typed host-form fakes of
each stage (never run), for chain tests."""

from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import torch

from src.data_refinement.card_binder.card_binder import CardBinder
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    FrontierDepth,
)
from src.data_refinement.snapshots.build import build_card_snapshot
from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.data_refinement.snapshots.chunk_snapshot_build import build_chunk_snapshot
from src.data_refinement.snapshots.columns import NO_ROOT_CHUNK_ID
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.vector_mods import VectorMod
from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.size_mods import ModDecisions
from tests.encoder_model.chunked.chunk_fakes import CPU, card, frozen_encoder

# MTG: twelve cards sharing fields; Gundam: three cards with a "cost" key
# that is not MTG's
MTG_CARDS = [
    {"name": f"card {i}", "cost": i % 3, "rarity": ["Common", "Rare"][i % 2]}
    for i in range(12)
]
GUNDAM_CARDS = [{"name": "GM", "cost": 1}, {"name": "Zaku", "cost": 2, "ap": 3}, {}]


@dataclass(frozen=True)
class GameFiles:
    """A game's binder, card snapshot and chunk snapshot."""

    binder: CardBinder
    card_snapshot: CardSnapshot
    chunk_snapshot: ChunkSnapshot


def game_files(
    root: Path,
    game: GameId,
    contents: list[dict],
    kind: ChunkerKind = ChunkerKind.FIELD,
    id_salt: str = "",
) -> GameFiles:
    """Build game's snapshots from contents under root. Each card's id is
    fixed by id_salt, its game and its index, so holdout tiers are the
    same every run; another salt stands for a re-ingest (new ids)."""
    binder = CardBinder()
    for index, raw in enumerate(contents):
        binder.create(
            card(raw, game, uuid5(NAMESPACE_URL, f"{id_salt}{game.value}/{index}"))
        )
    card_directory = root / game.value / "cards"
    build_card_snapshot(binder, game, card_directory)
    card_snapshot = CardSnapshot.open(card_directory, binder, game)
    chunker = chunker_of(kind)
    chunk_directory = root / game.value / kind.value
    build_chunk_snapshot(binder, card_snapshot, chunker, chunk_directory)
    chunk_snapshot = ChunkSnapshot.open(chunk_directory, card_snapshot, chunker)
    return GameFiles(binder, card_snapshot, chunk_snapshot)


def two_games(
    root: Path, kind: ChunkerKind = ChunkerKind.FIELD, id_salt: str = ""
) -> dict[GameId, GameFiles]:
    """MTG and Gundam's files (id_salt as game_files)."""
    return {
        GameId.MTG: game_files(root, GameId.MTG, MTG_CARDS, kind, id_salt),
        GameId.GUNDAM: game_files(root, GameId.GUNDAM, GUNDAM_CARDS, kind, id_salt),
    }


def two_games_context(
    root: Path, holdout: HoldoutSpec, kind: ChunkerKind = ChunkerKind.FIELD
) -> ChunkModContext:
    """A mod context over two_games' X (built on the CPU), with holdout;
    its tables are context.tables."""
    files = two_games(root, kind)
    tables = ChunkTables.build(
        {g: f.chunk_snapshot for g, f in files.items()}, frozen_encoder(), CPU
    )
    snapshots = {g: f.card_snapshot for g, f in files.items()}
    return ChunkModContext.of(tables, snapshots, holdout, None)


def canonical_batch(
    tables: ChunkTables,
    snapshot: ChunkSnapshot,
    rows: torch.Tensor,
    depth: FrontierDepth,
) -> ChunkBatch:
    """rows' cards with no mods, gathered straight from the chunk
    snapshot and its game's X, packed with no padding: their chunk ids at
    base depth (FIELD_DEPTH: the snapshot's card chunks; ROOT_DEPTH: each
    card's root, one slot, no slot without one), weight 1 each, float32
    vectors and registry key ids. What the
    planned path must give for the canonical cards, read apart from the
    planner's ForestShapes.

    Inputs: tables, snapshot (one game's, the one its X was built from),
        rows (int64 [B]), depth (ROOT_DEPTH or FIELD_DEPTH).
    Output: ChunkBatch of B cards.
    """
    chunks = tables.chunks_of(snapshot.source_game)
    pad = chunks.pad_row
    if depth == FIELD_DEPTH:
        offsets = snapshot.card_offsets
        lists = [
            [int(i) for i in snapshot.card_chunk_ids[offsets[r] : offsets[r + 1]]]
            for r in rows
        ]
    else:
        assert depth == ROOT_DEPTH, depth
        roots = snapshot.card_root_ids[rows.numpy()]
        lists = [[] if root == NO_ROOT_CHUNK_ID else [int(root)] for root in roots]
    assert all(pad not in ids for ids in lists)
    ids = torch.tensor(
        [i for card_ids in lists for i in card_ids],
        dtype=torch.long,
        device=chunks.device,
    )
    counts = torch.tensor([0] + [len(card_ids) for card_ids in lists])
    return ChunkBatch(
        vectors=chunks.table[ids].float(),
        weights=torch.ones(len(ids), dtype=torch.float32, device=chunks.device),
        key_ids=chunks.chunk_key_ids[ids],
        card_offsets=torch.cumsum(counts, 0, dtype=torch.int32).to(chunks.device),
    )


@dataclass(frozen=True)
class FakeSelection:
    """A HostSelection fake (never chosen); label tells fakes apart."""

    label: str = ""
    draws_randomly: bool = False

    def chosen(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> np.ndarray:
        raise AssertionError("never chosen")


@dataclass(frozen=True)
class FakeSizeMod:
    """A SizeMod fake (never run) adding up to added ids per card."""

    label: str = ""
    added: int = 0
    draws_randomly: bool = False

    @property
    def depths_read(self) -> frozenset[FrontierDepth]:
        return frozenset()

    def max_added(self, game: GameId) -> int:
        return self.added

    def decided(
        self,
        cards: HostCardChunks,
        earlier: tuple[ModDecisions, ...],
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> ModDecisions:
        raise AssertionError("never run")

    def written(
        self,
        cards: HostCardChunks,
        decisions: ModDecisions,
        expanded: np.ndarray,
        shapes: ForestShapes,
    ) -> HostCardChunks:
        raise AssertionError("never run")


@dataclass(frozen=True)
class FakePointerMod:
    """A HostPointerMod fake (never applied)."""

    label: str = ""
    draws_randomly: bool = False

    def applied_to(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> HostCardChunks:
        raise AssertionError("never applied")


@dataclass(frozen=True)
class FakeVectorEdit:
    """A VectorEdit fake (never applied), equal by label."""

    label: str = ""
    draws_randomly: bool = False

    def edited_where(
        self, batch: ChunkBatch, selected: torch.Tensor, generator: torch.Generator
    ) -> ChunkBatch:
        raise AssertionError("never applied")


def fake_vector_mod(label: str = "", draws_randomly: bool = False) -> VectorMod:
    """A VectorMod of a FakeSelection and a FakeVectorEdit, both labelled."""
    return VectorMod(FakeSelection(label), FakeVectorEdit(label, draws_randomly))
