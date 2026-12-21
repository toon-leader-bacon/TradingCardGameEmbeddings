"""Chunk mods that move chunks between slots: ShuffleChunks (a random
order per card), BorrowChunks (free slots filled with chunks of
random TRAIN-tier cards, built from BorrowSpec) and AbsentKeyFill (a
masked chunk for each fixed key a card lacks, built from AbsentKeysSpec).

Readers ignore chunk order, so a shuffle changes nothing for them; it
exists for order-sensitive readers and to test that invariance.
"""

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Collection, Mapping, NamedTuple

import numpy as np
import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.schema.game_id import GameId
from src.utils.chunk_mods.chunk_draws import counts_per_card
from src.utils.chunk_mods.chunk_mod_building import BuiltAsIs, ChunkModContext
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.step_planning.mod_stage import ModStage
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_inputs.game_chunks import GameChunks
from src.utils.chunk_mods.planned_pointer_mods import (
    PlannedShuffle,
    run_wide_masked_ids,
)
from src.utils.chunk_mods.planned_slot_mods import (
    FillKeys,
    PlannedAbsentKeyFill,
    PlannedBorrow,
)


class _Lender(NamedTuple):
    """Private - one game chunks are borrowed from: its X and its lending
    rows (int64)."""

    chunks: GameChunks
    rows: torch.Tensor


class BorrowSource(StrEnum):
    """Where borrowed chunks come from (always TRAIN-tier rows of a
    training game: ChunkModContext.lending_rows).

    SAME_GAME: the batch's game.
    ANY_GAME: per slot, a lending game drawn uniformly, then a card of it.
    """

    SAME_GAME = "same_game"
    ANY_GAME = "any_game"


@dataclass(frozen=True)
class ShuffleChunks(BuiltAsIs):
    """ChunkMod: each card's chunk slots in a random order."""

    @property
    def stage(self) -> ModStage:
        """As ChunkMod.stage: reorders slots."""
        return ModStage.POINTER

    @property
    def draws_randomly(self) -> bool:
        """As ChunkMod.draws_randomly."""
        return True

    @property
    def added_slots(self) -> int:
        """As ChunkMod.added_slots: reorders, adds nothing."""
        return 0

    def applied_to(
        self,
        batch: ChunkBatch,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """As ChunkMod.applied_to.

        Example:
            >>> ShuffleChunks().applied_to(batch, GameId.MTG, tables, generator)
        """
        # A random permutation per card, then every part gathered by it
        weights = batch.weights
        scores = torch.rand(weights.shape, generator=generator, device=weights.device)
        order = scores.argsort(dim=1)
        vector_order = order.unsqueeze(2).expand(-1, -1, batch.width)
        return ChunkBatch(
            batch.vectors.gather(1, vector_order),
            weights.gather(1, order),
            batch.key_ids.gather(1, order),
        )

    def planned(self, tables: ChunkTables) -> PlannedShuffle:
        """As chain_planning.PointerMod.planned.

        Example:
            >>> ShuffleChunks().planned(tables)
            PlannedShuffle()
        """
        return PlannedShuffle()


@dataclass(frozen=True)
class BorrowSpec:
    """Borrow: per card, a count uniform in [low, high] (0 <= low <= high,
    high >= 1) of chunks from source."""

    low: int = 1
    high: int = 2
    source: BorrowSource = BorrowSource.SAME_GAME

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless 0 <= low <= high and high >= 1."""
        if not (0 <= self.low <= self.high and self.high >= 1):
            raise ValueError(
                f"borrow needs 0 <= low <= high, high >= 1, got {self.low}, {self.high}"
            )

    def lenders_of(
        self, game: GameId, lending_games: Collection[GameId]
    ) -> tuple[GameId, ...]:
        """The games a card of game borrows from: every lending game in
        game order (ANY_GAME), else game itself; empty when SAME_GAME and
        game lends nothing (each form refuses to borrow then). Shared by
        the device and host forms, so their draws follow one rule.

        Inputs: game, lending_games (the games with lending rows).
        Output: tuple. Side effects: none. Exceptions: none.

        Example:
            >>> BorrowSpec().lenders_of(GameId.MTG, context.lending_rows)
            (<GameId.MTG: 'mtg'>,)
        """
        if self.source is BorrowSource.ANY_GAME:
            return tuple(sorted(lending_games, key=lambda lender: lender.value))
        if game in lending_games:
            return (game,)
        return ()

    def built(self, context: ChunkModContext) -> "BorrowChunks":
        """The mod over the context's lending rows.

        Inputs: context. Output: BorrowChunks. Side effects: none.
        Exceptions: ValueError if no game lends.

        Example:
            >>> BorrowSpec(1, 2, BorrowSource.ANY_GAME).built(context)
        """
        if not context.lending_rows:
            raise ValueError("borrow needs a game with TRAIN-tier cards; none has")
        return BorrowChunks(self, context.lending_rows)


@dataclass(frozen=True, eq=False)
class BorrowChunks:
    """ChunkMod: per card, a count drawn uniformly from [spec.low,
    spec.high], and that many of its free slots (weight 0, in slot order)
    each filled with one chunk of a random lending card, at weight 1. A
    card with fewer free slots fills what it has (the assembler's
    extra_slots >= spec.high make room); a lending card with no chunk
    lends nothing. A borrowed chunk may rarely come from the card itself.

    spec: the configured counts and source.
    lending_rows: game -> its lending rows (ChunkModContext.lending_rows).
    """

    spec: BorrowSpec
    lending_rows: Mapping[GameId, torch.Tensor]

    @property
    def stage(self) -> ModStage:
        """As ChunkMod.stage: adds chunks."""
        return ModStage.SIZE_CHANGING

    @property
    def draws_randomly(self) -> bool:
        """As ChunkMod.draws_randomly."""
        return True

    @property
    def added_slots(self) -> int:
        """As ChunkMod.added_slots: up to spec.high borrowed chunks."""
        return self.spec.high

    def applied_to(
        self,
        batch: ChunkBatch,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """As ChunkMod.applied_to.

        Only the first min(spec.high, C) free slots of each card can be
        filled, so the work is [B, high], never [B, C].
        Exceptions: ValueError if source is SAME_GAME and game lends
            nothing (a held-out game, or none of its cards is TRAIN-tier).

        Example:
            >>> BorrowChunks(BorrowSpec(), context.lending_rows).applied_to(
            ...     batch, GameId.MTG, tables, generator)
        """
        high = min(self.spec.high, batch.weights.shape[1])
        low = min(self.spec.low, high)
        lenders = self._lenders(game, tables)

        # The first `high` free slots per card, and which of them to fill
        slots, filled = _target_slots(batch, low, high, generator)

        # A borrowed chunk per target slot (a game, a card, one of its chunks)
        vectors, keys, lent = _borrowed_chunks(lenders, tuple(slots.shape), generator)

        # Write them into the filled slots
        return _written(batch, slots, filled & lent, vectors, keys)

    def planned(self, tables: ChunkTables) -> PlannedBorrow:
        """As SizeMod.planned: the counts, each run game's lenders
        (lenders_of; a game that lends nothing left out) and the lending
        rows on the host.

        Example:
            >>> BorrowChunks(BorrowSpec(), context.lending_rows).planned(tables)
        """
        rows = {game: r.cpu().numpy() for game, r in self.lending_rows.items()}
        lenders = {
            game: self.spec.lenders_of(game, rows.keys()) for game in tables.games
        }
        return PlannedBorrow(
            self.spec.low,
            self.spec.high,
            MappingProxyType({g: found for g, found in lenders.items() if found}),
            MappingProxyType(rows),
        )

    def _lenders(self, game: GameId, tables: ChunkTables) -> tuple[_Lender, ...]:
        """The (X, lending rows) of each game chunks are borrowed from:
        game's own, or every lending game's in game order.

        Inputs: game, tables. Output: non-empty tuple.
        Side effects: none.
        Exceptions: ValueError if SAME_GAME and game lends nothing.
        """
        games = self.spec.lenders_of(game, self.lending_rows.keys())
        if not games:
            raise ValueError(f"{game.value} lends no chunks (no TRAIN-tier cards)")
        return tuple(_Lender(tables.chunks_of(g), self.lending_rows[g]) for g in games)


@dataclass(frozen=True)
class AbsentKeysSpec:
    """A masked-field dojo's fixed keys (as FixedKeysSpec), for the cards
    that lack them."""

    keys: FixedKeys

    def built(self, context: ChunkModContext) -> "AbsentKeyFill":
        """Per run game among keys, its keys' registry ids (strict:
        FixedKeys.key_ids).

        Inputs: context. Output: AbsentKeyFill on the tables' device.
        Side effects: none.
        Exceptions: ValueError as FixedKeys.key_ids.

        Example:
            >>> AbsentKeysSpec(FixedKeys.of({GameId.MTG: ["rarity"]})).built(context)
        """
        tables = context.tables
        result = {
            game: self.keys.key_ids(tables, game)
            for game in self.keys.games
            if game in tables.games
        }
        return AbsentKeyFill(MappingProxyType(result))


@dataclass(frozen=True, eq=False)
class AbsentKeyFill:
    """ChunkMod: per card, each fixed key of its game that it has no real
    chunk of gets the key's masked chunk in a free slot, at weight 1. With
    the fixed keys' chunks masked, a card then shows each of them masked
    whether or not it has the field, so absence does not leak the label.
    (The field chunker gives a key one chunk per card; a chunker giving
    several would let the masked count differ, and needs a look here.)

    key_ids: game -> its keys' registry ids (int64 [n], n >= 1, sorted,
        on the tables' device); a game not here is left as it is.
    """

    key_ids: Mapping[GameId, torch.Tensor]

    @property
    def stage(self) -> ModStage:
        """As ChunkMod.stage: adds chunks."""
        return ModStage.SIZE_CHANGING

    @property
    def draws_randomly(self) -> bool:
        """As ChunkMod.draws_randomly: a fixed edit."""
        return False

    @property
    def added_slots(self) -> int:
        """As ChunkMod.added_slots: one per fixed key of the game with
        the most."""
        return max((ids.numel() for ids in self.key_ids.values()), default=0)

    def applied_to(
        self,
        batch: ChunkBatch,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """As ChunkMod.applied_to. A card's missing keys go, in key order,
        into its first free slots; one without enough free slots fills
        what it has (assembly checks extra_slots >= added_slots, so with
        the task chain first every card has room).

        Example:
            >>> fill.applied_to(batch, GameId.GUNDAM, tables, generator)
        """
        ids = self.key_ids.get(game)
        if ids is None:
            return batch
        count = min(ids.numel(), batch.weights.shape[1])

        # Which keys each card lacks, missing ones first (stable)
        missing = _missing_keys(batch, ids)
        order = torch.sort((~missing).to(torch.int8), dim=1, stable=True).indices
        order = order[:, :count]

        # The i-th free slot takes the i-th missing key
        slots, free = _free_slots(batch, count)
        missing_counts = missing.sum(dim=1, keepdim=True)
        within = torch.arange(count, device=free.device).unsqueeze(0) < missing_counts

        # Those keys' masked chunks, written there
        chunks = tables.chunks_of(game)
        masked = chunks.table[chunks.masked_chunk_ids[ids].long()].float()
        return _written(
            batch, slots, within & free, masked[order], ids.to(torch.int32)[order]
        )

    def planned(self, tables: ChunkTables) -> PlannedAbsentKeyFill:
        """As SizeMod.planned: per game, each key's subtree in the registry
        (KeyTree) and its masked chunk as a run-wide id.

        Example:
            >>> fill.planned(tables)
        """
        result: dict[GameId, FillKeys] = {}
        run_masked = run_wide_masked_ids(tables)
        for game, ids in self.key_ids.items():
            keys = ids.cpu().numpy()
            covered = np.stack(
                [tables.key_tree.subtree_mask([key]) for key in keys.tolist()]
            )
            result[game] = FillKeys(covered, run_masked[game][keys])
        return PlannedAbsentKeyFill(MappingProxyType(result))


def _missing_keys(batch: ChunkBatch, ids: torch.Tensor) -> torch.Tensor:
    """Per card and key, True when none of the card's real chunks (weight
    > 0) has that key.

    Private helper - single consumer is AbsentKeyFill.applied_to.
    Inputs: batch ([B, C]), ids (int64 [n]). Output: bool [B, n].
    Side effects: none. Exceptions: none.
    """
    real = batch.weights > 0
    matches = batch.key_ids.long().unsqueeze(2) == ids.view(1, 1, -1)
    return ~(matches & real.unsqueeze(2)).any(dim=1)


def _free_slots(batch: ChunkBatch, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each card's first `count` free slots (weight 0) in slot order (a
    stable sort puts free slots first, so positions are distinct per
    card), and whether each really is free (a card with fewer free slots
    gets taken ones, marked False).

    Private helper - consumers are _target_slots and
    AbsentKeyFill.applied_to.
    Inputs: batch, count (<= C). Output: (int64 [B, count] positions,
        bool [B, count] free).
    Side effects: none. Exceptions: none.
    """
    free = batch.weights == 0
    taken_first = (~free).to(torch.int8)
    slots = torch.sort(taken_first, dim=1, stable=True).indices[:, :count]
    return slots, free.gather(1, slots)


def _target_slots(
    batch: ChunkBatch, low: int, high: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each card's first `high` free slots, in slot order (a stable sort
    puts free slots first, so positions are distinct per card), and which
    of them get a chunk: the first n, n uniform in [low, high], and only
    slots that are free.

    Private helper - single consumer is BorrowChunks.applied_to.
    Inputs: batch, low, high (<= C), generator.
    Output: (int64 [B, high] slot positions, bool [B, high] filled).
    Side effects: advances generator. Exceptions: none.
    """
    slots, free = _free_slots(batch, high)
    counts = counts_per_card(batch.card_count, low, high, generator, free.device)
    within = torch.arange(high, device=free.device).unsqueeze(0) < counts.unsqueeze(1)
    return slots, within & free


def _borrowed_chunks(
    lenders: tuple[_Lender, ...],
    shape: tuple[int, ...],
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A random chunk of a random lending card of a random lender per
    position: float32 vectors [*shape, d], int32 key ids [*shape], and
    whether a chunk was lent (False where the card had none). A loop over
    the lenders, each candidate kept where its lender was drawn.

    Private helper - single consumer is BorrowChunks.applied_to.
    Inputs: lenders (at least one), shape ([B, high]), generator.
    Output: (vectors, key ids, lent). Side effects: advances generator.
    Exceptions: none.
    """
    device = lenders[0].rows.device
    picks = torch.randint(0, len(lenders), shape, generator=generator, device=device)
    width = lenders[0].chunks.table.shape[1]
    vectors = torch.zeros((*shape, width), dtype=torch.float32, device=device)
    keys = torch.zeros(shape, dtype=torch.int32, device=device)
    lent = torch.zeros(shape, dtype=torch.bool, device=device)

    # Each lender's candidates, kept where it was picked
    for index, (chunks, rows) in enumerate(lenders):
        ids = _random_chunk_ids(chunks, rows, shape, generator)
        here = picks == index
        vectors = torch.where(here.unsqueeze(-1), chunks.table[ids].float(), vectors)
        keys = torch.where(here, chunks.chunk_key_ids[ids], keys)
        lent = torch.where(here, ids != chunks.pad_row, lent)
    return vectors, keys, lent


def _random_chunk_ids(
    chunks: GameChunks,
    rows: torch.Tensor,
    shape: tuple[int, ...],
    generator: torch.Generator,
) -> torch.Tensor:
    """Per position, a random one of rows and one of its real chunks at
    random (a card's real chunks come first in card_chunks; pad_row for a
    card with none).

    Private helper - single consumer is _borrowed_chunks.
    Inputs: chunks, rows (non-empty int64 card rows), shape, generator.
    Output: int64 chunk ids [*shape]. Side effects: advances generator.
    Exceptions: none.
    """
    device = rows.device
    picked = torch.randint(0, rows.shape[0], shape, generator=generator, device=device)
    cards = chunks.card_chunks[rows[picked]].long()
    real_counts = (cards != chunks.pad_row).sum(dim=-1)
    draws = torch.rand(shape, generator=generator, device=device)
    slot = (draws * real_counts).long().clamp(0, max(cards.shape[-1] - 1, 0))
    return cards.gather(-1, slot.unsqueeze(-1)).squeeze(-1)


def _written(
    batch: ChunkBatch,
    slots: torch.Tensor,
    filled: torch.Tensor,
    vectors: torch.Tensor,
    keys: torch.Tensor,
) -> ChunkBatch:
    """batch with each filled slot holding its new chunk at weight 1 (a
    scatter over distinct positions; unfilled targets keep their own
    values).

    Private helper - consumers are BorrowChunks.applied_to and
    AbsentKeyFill.applied_to.
    Inputs: batch, slots, filled ([B, n] for n target slots per card),
        vectors ([B, n, d]), keys ([B, n]). Output: ChunkBatch.
    Side effects: none. Exceptions: none.
    """
    vector_slots = slots.unsqueeze(2).expand(-1, -1, batch.width)
    own_vectors = batch.vectors.gather(1, vector_slots)
    own_weights = batch.weights.gather(1, slots)
    own_keys = batch.key_ids.gather(1, slots)
    new_vectors = torch.where(filled.unsqueeze(2), vectors, own_vectors)
    new_weights = torch.where(filled, torch.ones_like(own_weights), own_weights)
    new_keys = torch.where(filled, keys, own_keys)
    return ChunkBatch(
        batch.vectors.scatter(1, vector_slots, new_vectors),
        batch.weights.scatter(1, slots, new_weights),
        batch.key_ids.scatter(1, slots, new_keys),
    )
