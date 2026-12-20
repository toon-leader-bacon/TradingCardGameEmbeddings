"""GameChunks: one game's X on the device, built once before training
from its chunk snapshot; and the run's KeyRegistry, built from every
game's snapshot.

X is a table of the game's distinct chunk vectors plus a zero pad row,
each card row's chunk ids padded with the pad row (base depth 1), and
each card row's root id (base depth 0; the pad row when the chunker's
trees have no root). Both card layouts are interim device copies until
the step planner writes every step's ids (plans/step_planner.md). Snapshot key ids
are local; GameChunks holds registry ids, mapped by key text. X has a
row for every card snapshot row whatever its tier: visibility is the
consumer's job.

A run builds X against the registry of its own games, so every key has
an id. Scoring a trained model builds X against the model's registry
instead: a game it holds keys of must have all of them (a key it lacks
is refused: X rebuilt for a game the model trained on must not hold keys
the model has no id for), and
a game it holds no key of (one the model never saw) has NO_KEY keys, as
it would on the model's live path. The check is one way: a registry key
the snapshot no longer has (removed by a re-ingest) just has no chunks.
"""

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

from src.data_refinement.card_chunking.chunkers import chunker_of
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.data_refinement.snapshots.columns import NO_LOCAL_KEY_ID, NO_ROOT_CHUNK_ID
from src.data_refinement.snapshots.stamps import ChunkSnapshotStamp
from src.encoder_model.chunked.frozen_chunk_encoder import (
    CHUNK_VECTOR_DTYPE,
    FrozenChunkEncoder,
)
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.game_id import GameId


@dataclass(frozen=True, eq=False)
class GameChunks:
    """One game's X.

    game: whose. stamp: the chunk snapshot it was built from.
    table: CHUNK_VECTOR_DTYPE [N + 1, d]; row N (pad_row) is zeros.
    card_chunks: int32 [n, C_max], card snapshot row -> its chunk ids,
        padded with pad_row (C_max >= 1): base depth 1.
    card_roots: int32 [n], card snapshot row -> its tree's root chunk id
        (pad_row for the Unknown row and when the chunker's trees have no
        root, holds_roots): base depth 0.
    card_forest: int32 [n, F_max], card snapshot row -> every node of its
        tree (its root, then each level; a rootless tree's top nodes),
        padded with pad_row (F_max >= 1): what key statistics are fitted
        over. A field or whole-card run's is card_chunks.
    chunk_key_ids: int32 [N + 1], chunk id -> registry id (NO_KEY for a
        whole-card chunk and the pad row).
    masked_chunk_ids: int32 [K] (K = the registry's length), registry id
        -> this game's masked chunk of that key (pad_row where the game
        lacks the key, and for NO_KEY).
    unknown_row: the card row of the game's Unknown sentinel
        (CardSnapshot.unknown_index); its chunk list is empty.
    """

    game: GameId
    stamp: ChunkSnapshotStamp
    table: torch.Tensor
    card_chunks: torch.Tensor
    card_roots: torch.Tensor
    card_forest: torch.Tensor
    chunk_key_ids: torch.Tensor
    masked_chunk_ids: torch.Tensor
    unknown_row: int

    def __post_init__(self) -> None:
        """Refuse parts that disagree (metadata only: no device read):
        dtypes, a 2-D table, card_chunks [n, C_max >= 1], card_roots [n],
        chunk_key_ids one per table row, every part on the table's device,
        unknown_row a card row.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming every disagreement.
        """
        table, card_chunks = self.table, self.card_chunks
        problems: list[str] = []
        if table.dim() != 2 or table.dtype != CHUNK_VECTOR_DTYPE:
            problems.append(f"table is {table.dtype} {tuple(table.shape)}")
        # The card layouts: one row per card, at least one slot each
        cards, forest = card_chunks.shape[0], self.card_forest
        card_shaped = {
            "card_chunks": card_chunks.dim() == 2 and card_chunks.shape[1] >= 1,
            "card_roots": self.card_roots.shape == (cards,),
            "card_forest": forest.dim() == 2 and forest.shape[:1] == (cards,),
        }
        problems.extend(
            f"{name} is {tuple(getattr(self, name).shape)} for {cards} card rows"
            for name, fits in card_shaped.items()
            if not fits
        )
        if self.chunk_key_ids.shape != (table.shape[0],):
            problems.append(
                f"chunk_key_ids is {tuple(self.chunk_key_ids.shape)} for "
                f"{table.shape[0]} table rows"
            )
        for name, part in self.device_parts.items():
            if name == "table":
                continue
            if part.dtype != torch.int32 or part.device != table.device:
                problems.append(f"{name} is {part.dtype} on {part.device}")
        if not 0 <= self.unknown_row < card_chunks.shape[0]:
            problems.append(
                f"unknown_row {self.unknown_row} is not one of "
                f"{card_chunks.shape[0]} card rows"
            )
        if problems:
            raise ValueError(
                f"{self.game.value} chunks disagree: {'; '.join(problems)}"
            )

    @property
    def pad_row(self) -> int:
        """N: the table's zero row, which pads card_chunks. Inputs: none.
        Output: int. Side effects: none. Exceptions: none."""
        return int(self.table.shape[0]) - 1

    @property
    def device_parts(self) -> dict[str, torch.Tensor]:
        """Every tensor of X on the device, by name: the one list the
        checks and the run's memory budget read.

        Inputs: none. Output: dict name -> tensor. Side effects: none.
        Exceptions: none.

        Example:
            >>> sorted(chunks.device_parts)
            ['card_chunks', 'card_forest', 'card_roots', 'chunk_key_ids', ...]
        """
        return {
            "table": self.table,
            "card_chunks": self.card_chunks,
            "card_roots": self.card_roots,
            "card_forest": self.card_forest,
            "chunk_key_ids": self.chunk_key_ids,
            "masked_chunk_ids": self.masked_chunk_ids,
        }

    @property
    def holds_roots(self) -> bool:
        """Whether its chunker's trees have roots (False for FieldChunker),
        known on the host so a reader at base depth 0 is refused without
        a device read. Inputs: none. Output: bool. Side effects: none.
        Exceptions: none."""
        return chunker_of(self.stamp.chunker).has_roots

    @property
    def card_count(self) -> int:
        """n, the card snapshot's rows. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return int(self.card_chunks.shape[0])

    @property
    def device(self) -> torch.device:
        """Where every part is. Inputs: none. Output: torch.device.
        Side effects: none. Exceptions: none."""
        return self.table.device


def key_registry_of(snapshots: Mapping[GameId, ChunkSnapshot]) -> KeyRegistry:
    """The run's KeyRegistry: every (game, key) of the given snapshots,
    sorted by game value then key, so the same snapshots always give the
    same ids.

    Inputs: snapshots (the run's games, each its chunk snapshot under the
        run's chunker).
    Output: KeyRegistry.
    Side effects: none.
    Exceptions: ValueError if a snapshot's game is not its mapping key.

    Example:
        >>> registry = key_registry_of({GameId.MTG: mtg_chunks, GameId.GUNDAM: gundam_chunks})
        >>> registry.id_of(GameId.GUNDAM, "cost")
        3
    """
    names: list[tuple[GameId, str]] = []

    # Validate: each snapshot is the game it is filed under
    for game, snapshot in snapshots.items():
        if snapshot.source_game is not game:
            raise ValueError(
                f"the snapshot filed under {game.value} is {snapshot.source_game.value}'s"
            )
        names.extend((game, key) for key in snapshot.key_texts)

    return KeyRegistry(sorted(names, key=lambda name: (name[0].value, name[1])))


def build_game_chunks(
    snapshot: ChunkSnapshot,
    encoder: FrozenChunkEncoder,
    registry: KeyRegistry,
    device: torch.device,
) -> GameChunks:
    """Encode one game's chunk texts into X and lay out its card rows.

    The texts are encoded durably (through the encoder's cache to its disk
    tier, when it has one), so a later live embed reads the same rows.

    Inputs: snapshot (the game's chunk snapshot), encoder (the run's
        frozen chunk encoder), registry (the run's, or a trained model's:
        every key of the game, or none, whose keys are then NO_KEY),
        device (where X goes).
    Output: GameChunks on device.
    Side effects: runs the frozen stages on texts the encoder's cache
        lacks; the cache stores them durably.
    Exceptions: ValueError if registry holds some of the game's keys but
        not all; whatever the encoder raises.

    Example:
        >>> chunks = build_game_chunks(gundam_chunks, encoder, registry, torch.device("cuda"))
        >>> chunks.table.shape
        torch.Size([2228, 768])
    """
    # Validate: every key of the game has a registry id (or the game none)
    registry_ids_of_local_keys = _registry_ids_of_keys(snapshot, registry)

    # The table: every chunk text encoded once, then the zero pad row
    vectors = encoder.encode(snapshot.chunk_texts, device, durable=True)
    pad = torch.zeros((1, encoder.output_dim), dtype=CHUNK_VECTOR_DTYPE, device=device)
    table = torch.cat([vectors, pad])
    pad_row = snapshot.chunk_count

    # Card rows (base depths 1 and 0), chunk keys and masked chunks, in
    # registry ids
    card_chunks = _padded_card_chunks(
        snapshot.card_offsets, snapshot.card_chunk_ids, pad_row
    )
    roots = snapshot.card_root_ids
    card_roots = np.where(roots == NO_ROOT_CHUNK_ID, pad_row, roots).astype(np.int32)
    card_forest = _padded_card_chunks(*_card_forest_csr(snapshot), pad_row)
    chunk_key_ids = _chunk_registry_ids(
        snapshot.chunk_key_ids, registry_ids_of_local_keys
    )
    masked_chunk_ids = _masked_chunks_by_registry_id(
        snapshot.masked_chunk_ids, registry_ids_of_local_keys, len(registry), pad_row
    )
    return GameChunks(
        game=snapshot.source_game,
        stamp=snapshot.stamp,
        table=table,
        card_chunks=torch.from_numpy(card_chunks).to(device),
        card_roots=torch.from_numpy(card_roots).to(device),
        card_forest=torch.from_numpy(card_forest).to(device),
        chunk_key_ids=torch.from_numpy(chunk_key_ids).to(device),
        masked_chunk_ids=torch.from_numpy(masked_chunk_ids).to(device),
        unknown_row=snapshot.card_snapshot.unknown_index,
    )


def _registry_ids_of_keys(snapshot: ChunkSnapshot, registry: KeyRegistry) -> np.ndarray:
    """Each local key id's registry id; all NO_KEY when registry holds no
    key of the game (a game the model never saw).

    Private helper - single consumer is build_game_chunks.
    Inputs: snapshot, registry. Output: int32 [K_local].
    Side effects: none.
    Exceptions: ValueError naming the keys registry lacks, when it holds
        some of the game's.
    """
    game = snapshot.source_game
    result = np.array(
        [registry.id_of(game, key) for key in snapshot.key_texts], dtype=np.int32
    )
    missing = [
        key
        for key, key_id in zip(snapshot.key_texts, result)
        if key_id == KeyRegistry.NO_KEY
    ]
    if missing and registry.holds_game(game):
        raise ValueError(
            f"the key registry lacks {game.value} keys {missing[:10]}"
            f"{'...' if len(missing) > 10 else ''}"
        )
    return result


def _padded_card_chunks(
    card_offsets: np.ndarray, card_chunk_ids: np.ndarray, pad_row: int
) -> np.ndarray:
    """CSR card rows as a padded int32 [n, C_max] array (C_max >= 1),
    filled with pad_row past each card's ids (vectorized, no Python loop
    over cards).

    Private helper - consumer is build_game_chunks (card_chunks and
    card_forest).
    Inputs: card_offsets (int [n + 1]), card_chunk_ids int32, pad_row.
    Output: int32 [n, C_max]. Side effects: none. Exceptions: none.
    """
    offsets = card_offsets.astype(np.int64)
    counts = np.diff(offsets)
    slots = max(1, int(counts.max()) if len(counts) else 1)
    result = np.full((len(counts), slots), pad_row, dtype=np.int32)

    # Entry e of card r sits at column e - offsets[r]
    rows = np.repeat(np.arange(len(counts)), counts)
    columns = np.arange(int(offsets[-1])) - np.repeat(offsets[:-1], counts)
    result[rows, columns] = card_chunk_ids
    return result


def _card_forest_csr(snapshot: ChunkSnapshot) -> tuple[np.ndarray, np.ndarray]:
    """Every card row's tree nodes as CSR (offsets, ids): its root (or,
    with no root, its chunks), then each level of children, breadth
    first. Vectorized per level: no Python loop over cards.

    Private helper - single consumer is build_game_chunks.
    Inputs: snapshot. Output: (int64 offsets [n + 1], int32 ids).
    Side effects: none. Exceptions: none.
    """
    card_count = snapshot.card_count
    roots = snapshot.card_root_ids
    has_root = roots != NO_ROOT_CHUNK_ID

    # Level 0: each root, or a rootless card's chunks (its top nodes)
    chunk_counts = np.diff(snapshot.card_offsets).astype(np.int64)
    entry_cards = np.repeat(np.arange(card_count), chunk_counts)
    rootless = ~has_root[entry_cards]
    cards = np.concatenate([np.flatnonzero(has_root), entry_cards[rootless]])
    ids = np.concatenate([roots[has_root], snapshot.card_chunk_ids[rootless]])
    levels_cards, levels_ids = [cards], [ids.astype(np.int32)]

    # Each next level: every node's children, kept with its card
    offsets = snapshot.child_offsets.astype(np.int64)
    while len(ids):
        counts = offsets[ids + 1] - offsets[ids]
        cards = np.repeat(cards, counts)
        starts = np.repeat(offsets[ids] - np.cumsum(counts) + counts, counts)
        ids = snapshot.child_ids[starts + np.arange(int(counts.sum()))]
        levels_cards.append(cards)
        levels_ids.append(ids.astype(np.int32))

    # Group by card, each card's nodes kept in level order
    all_cards = np.concatenate(levels_cards)
    order = np.argsort(all_cards, kind="stable")
    result_offsets = np.zeros(card_count + 1, dtype=np.int64)
    np.cumsum(np.bincount(all_cards, minlength=card_count), out=result_offsets[1:])
    return result_offsets, np.concatenate(levels_ids)[order]


def _chunk_registry_ids(
    chunk_key_ids: np.ndarray, registry_ids_of_local_keys: np.ndarray
) -> np.ndarray:
    """Each chunk's registry id (NO_KEY for a keyless chunk), plus NO_KEY
    for the pad row.

    Private helper - single consumer is build_game_chunks.
    Inputs: chunk_key_ids (local, NO_LOCAL_KEY_ID for none),
        registry_ids_of_local_keys. Output: int32 [N + 1].
    Side effects: none. Exceptions: none.
    """
    result = np.full(len(chunk_key_ids) + 1, KeyRegistry.NO_KEY, dtype=np.int32)
    keyed = chunk_key_ids != NO_LOCAL_KEY_ID
    result[:-1][keyed] = registry_ids_of_local_keys[chunk_key_ids[keyed]]
    return result


def _masked_chunks_by_registry_id(
    masked_chunk_ids: np.ndarray,
    registry_ids_of_local_keys: np.ndarray,
    key_count: int,
    pad_row: int,
) -> np.ndarray:
    """Registry id -> this game's masked chunk id (pad_row where absent;
    a local key mapped to NO_KEY gives none, so NO_KEY stays pad_row).

    Private helper - single consumer is build_game_chunks.
    Inputs: masked_chunk_ids (local key id -> chunk id),
        registry_ids_of_local_keys, key_count (K), pad_row.
    Output: int32 [K]. Side effects: none. Exceptions: none.
    """
    result = np.full(key_count, pad_row, dtype=np.int32)
    known = registry_ids_of_local_keys != KeyRegistry.NO_KEY
    result[registry_ids_of_local_keys[known]] = masked_chunk_ids[known]
    return result
