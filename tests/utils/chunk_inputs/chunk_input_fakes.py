"""Small real chunk snapshots for two games, built in a temporary
directory, for the chunk_inputs tests; a run's mod context over them;
and StageMod, a fake chunk mod of a stage."""

from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import torch

from src.data_refinement.card_binder.card_binder import CardBinder
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.data_refinement.snapshots.build import build_card_snapshot
from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.data_refinement.snapshots.chunk_snapshot_build import build_chunk_snapshot
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.utils.chunk_inputs.chunk_mod_building import ChunkModContext
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.mod_stage import ModStage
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


@dataclass(frozen=True)
class StageMod:
    """A fake chunk mod of a stage (never applied); label tells mods
    apart."""

    stage: ModStage
    label: str = ""
    added_slots: int = 0
    draws_randomly: bool = False

    def applied_to(
        self,
        batch: ChunkBatch,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        raise AssertionError("never applied")
