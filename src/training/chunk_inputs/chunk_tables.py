"""ChunkTables: a run's X, every game's GameChunks built by one frozen
chunk encoder against one KeyRegistry, under one chunker, on one device.

build() is the way to make one: it builds the registry from the games'
snapshots and each game's X against it, so a GameChunks of another
registry or other frozen stages cannot get in.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.encoder_model.chunked.frozen_chunk_encoder import FrozenChunkEncoder
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.feature_cache.frozen_stage_fingerprint import (
    FrozenStageFingerprint,
)
from src.schema.game_id import GameId
from src.training.chunk_inputs.game_chunks import (
    GameChunks,
    build_game_chunks,
    key_registry_of,
)


@dataclass(frozen=True, eq=False)
class ChunkTables:
    """A run's X.

    registry: the run's KeyRegistry (every game's keys).
    frozen_stages: the stages that encoded every table.
    games: game -> its GameChunks (at least one).
    """

    registry: KeyRegistry
    frozen_stages: FrozenStageFingerprint
    games: Mapping[GameId, GameChunks]

    def __post_init__(self) -> None:
        """Refuse tables that disagree (metadata only): no games, a game
        filed under another, masked_chunk_ids not the registry's length, a
        table not frozen_stages' width, two chunkers (kind or version), or
        two devices.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming every disagreement.
        """
        problems: list[str] = []
        if not self.games:
            problems.append("no games")
        for game, chunks in self.games.items():
            if chunks.game is not game:
                problems.append(f"{chunks.game.value}'s X is filed under {game.value}")
            if chunks.masked_chunk_ids.shape != (len(self.registry),):
                problems.append(f"{game.value} was built against another registry")
            if chunks.table.shape[1] != self.frozen_stages.width:
                problems.append(f"{game.value}'s table is not the stages' width")
        chunkers = {
            (c.stamp.chunker, c.stamp.chunker_version) for c in self.games.values()
        }
        if len(chunkers) > 1:
            problems.append(f"the games were chunked {len(chunkers)} ways")
        devices = {chunks.device for chunks in self.games.values()}
        if len(devices) > 1:
            problems.append(f"the games are on {len(devices)} devices")
        if problems:
            raise ValueError("the chunk tables disagree: " + "; ".join(problems))

    @classmethod
    def build(
        cls,
        snapshots: Mapping[GameId, ChunkSnapshot],
        encoder: FrozenChunkEncoder,
        device: torch.device,
    ) -> "ChunkTables":
        """The run's X: the registry of every snapshot's keys, then each
        game's X against it, encoded by encoder.

        Inputs: snapshots (the run's games, one chunker), encoder, device.
        Output: ChunkTables on device.
        Side effects: as build_game_chunks per game (encodes texts the
            encoder's cache lacks, durably).
        Exceptions: ValueError as key_registry_of, or if the snapshots
            disagree (__post_init__); whatever the encoder raises.

        Example:
            >>> tables = ChunkTables.build(snapshots, encoder, torch.device("cuda"))
        """
        registry = key_registry_of(snapshots)
        games = {
            game: build_game_chunks(snapshot, encoder, registry, device)
            for game, snapshot in snapshots.items()
        }
        # Read-only, so the checked games cannot change after construction
        return cls(registry, encoder.fingerprint, MappingProxyType(games))

    @property
    def chunker(self) -> tuple[ChunkerKind, int]:
        """The (kind, version) every game was chunked with. Inputs: none.
        Output: tuple. Side effects: none. Exceptions: none."""
        stamp = next(iter(self.games.values())).stamp
        return stamp.chunker, stamp.chunker_version

    @property
    def device(self) -> torch.device:
        """Where every table is. Inputs: none. Output: torch.device.
        Side effects: none. Exceptions: none."""
        return next(iter(self.games.values())).device

    def chunks_of(self, game: GameId) -> GameChunks:
        """game's X.

        Inputs: game. Output: GameChunks.
        Side effects: none.
        Exceptions: ValueError naming game if the tables lack it.

        Example:
            >>> tables.chunks_of(GameId.MTG).card_count
            34667
        """
        chunks = self.games.get(game)
        if chunks is None:
            held = ", ".join(sorted(g.value for g in self.games))
            raise ValueError(f"no X for {game.value}; the tables hold {held}")
        return chunks
