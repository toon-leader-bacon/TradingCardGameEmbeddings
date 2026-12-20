"""ChunkTables: a run's X, every game's GameChunks built by one frozen
chunk encoder against one KeyRegistry, under one chunker, on one device.

build() is the way a run makes one: it builds the registry from the
games' snapshots and each game's X against it, so a GameChunks of
another registry or other frozen stages cannot get in. build_for_model()
builds X for a trained model, against the model's registry and frozen
stages; keys of games the model never saw are NO_KEY.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.encoder_model.chunked.frozen_chunk_encoder import FrozenChunkEncoder
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.feature_cache.frozen_stage_fingerprint import (
    FrozenStageFingerprint,
)
from src.schema.game_id import GameId
from src.schema.holdout import CardTier, HoldoutSpec
from src.utils.chunk_inputs.game_chunks import (
    GameChunks,
    build_game_chunks,
    key_registry_of,
)
from src.utils.chunk_inputs.key_tree import KeyTree, key_tree_of

_TRAIN_TIER = frozenset({CardTier.TRAIN})


@dataclass(frozen=True, eq=False)
class ChunkTables:
    """A run's X.

    registry: the run's KeyRegistry (every game's keys), or a trained
        model's (build_for_model: none of a game it never saw).
    frozen_stages: the stages that encoded every table.
    games: game -> its GameChunks (at least one).
    key_tree: the registry's keys as a forest (host only): each key's
        parent, descendants and ancestors, from the snapshots' trees.
    """

    registry: KeyRegistry
    frozen_stages: FrozenStageFingerprint
    games: Mapping[GameId, GameChunks]
    key_tree: KeyTree

    def __post_init__(self) -> None:
        """Refuse tables that disagree (metadata only): no games, a game
        filed under another, masked_chunk_ids or the key tree not the
        registry's length, a table not frozen_stages' width, two chunkers
        (kind or version), or two devices.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming every disagreement.
        """
        problems: list[str] = []
        if not self.games:
            problems.append("no games")
        if len(self.key_tree.parents) != len(self.registry):
            problems.append("the key tree is another registry's")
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
        return cls(
            registry,
            encoder.fingerprint,
            MappingProxyType(games),
            key_tree_of(snapshots, registry),
        )

    @classmethod
    def build_for_model(
        cls,
        snapshots: Mapping[GameId, ChunkSnapshot],
        encoder: FrozenChunkEncoder,
        registry: KeyRegistry,
        device: torch.device,
    ) -> "ChunkTables":
        """X for a trained model: each game's X against the model's
        registry (a game it holds no key of has NO_KEY keys, as on the
        model's live path), encoded by the model's frozen stages.

        Inputs: snapshots (one chunker: the model's), encoder (the
            model's), registry (the model's), device.
        Output: ChunkTables on device, registry the model's.
        Side effects: as build_game_chunks per game.
        Exceptions: ValueError if registry holds some but not all of a
            game's keys, or the snapshots disagree (__post_init__);
            whatever the encoder raises.

        Example:
            >>> X = ChunkTables.build_for_model(snapshots, model.encoder, model.registry, device)
        """
        games = {
            game: build_game_chunks(snapshot, encoder, registry, device)
            for game, snapshot in snapshots.items()
        }
        return cls(
            registry,
            encoder.fingerprint,
            MappingProxyType(games),
            key_tree_of(snapshots, registry),
        )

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

    def train_rows_of(
        self, card_snapshots: Mapping[GameId, CardSnapshot], holdout: HoldoutSpec
    ) -> dict[GameId, torch.Tensor]:
        """Each training game's TRAIN-tier card rows (the tables' games less
        holdout's held-out games): the only rows key statistics are fitted
        on and chunks are borrowed from.

        Inputs: card_snapshots (at least each training game's, the ones
            its X was built from); holdout.
        Output: dict game -> int64 rows on the tables' device (possibly
            empty), in the tables' game order.
        Side effects: none (one holdout.tier_of per card).
        Exceptions: ValueError if no game is a training game, or a
            training game's card snapshot is missing or not its X's.

        Example:
            >>> tables.train_rows_of(card_snapshots, holdout)[GameId.MTG].shape
            torch.Size([27733])
        """
        games = [game for game in self.games if game not in holdout.held_out_games]
        if not games:
            raise ValueError("every game of the tables is held out")
        result: dict[GameId, torch.Tensor] = {}
        for game in games:
            card_snapshot = card_snapshots.get(game)
            if card_snapshot is None:
                raise ValueError(f"no card snapshot for training game {game.value}")
            if card_snapshot.stamp != self.games[game].stamp.card_snapshot:
                raise ValueError(
                    f"{game.value}'s card snapshot is not the one its X used"
                )
            rows = np.flatnonzero(card_snapshot.tier_mask(holdout, _TRAIN_TIER))
            result[game] = torch.from_numpy(rows).to(self.device)
        return result
