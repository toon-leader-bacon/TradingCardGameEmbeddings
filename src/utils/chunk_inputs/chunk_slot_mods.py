"""Chunk mods that move chunks between slots: ShuffleChunks (a random
order per card) and BorrowChunks (free slots filled with chunks of
random TRAIN-tier cards, built from BorrowSpec).

Readers ignore chunk order, so a shuffle changes nothing for them; it
exists for order-sensitive readers and to test that invariance.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Mapping, NamedTuple

import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_draws import counts_per_card
from src.utils.chunk_inputs.chunk_mod_building import BuiltAsIs, ChunkModContext
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.game_chunks import GameChunks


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

    def _lenders(self, game: GameId, tables: ChunkTables) -> tuple[_Lender, ...]:
        """The (X, lending rows) of each game chunks are borrowed from:
        game's own, or every lending game's in game order.

        Inputs: game, tables. Output: non-empty tuple.
        Side effects: none.
        Exceptions: ValueError if SAME_GAME and game lends nothing.
        """
        if self.spec.source is BorrowSource.ANY_GAME:
            games = sorted(self.lending_rows, key=lambda lender: lender.value)
        elif game in self.lending_rows:
            games = [game]
        else:
            raise ValueError(f"{game.value} lends no chunks (no TRAIN-tier cards)")
        return tuple(_Lender(tables.chunks_of(g), self.lending_rows[g]) for g in games)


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
    free = batch.weights == 0
    taken_first = (~free).to(torch.int8)
    slots = torch.sort(taken_first, dim=1, stable=True).indices[:, :high]
    counts = counts_per_card(batch.card_count, low, high, generator, free.device)
    within = torch.arange(high, device=free.device).unsqueeze(0) < counts.unsqueeze(1)
    return slots, within & free.gather(1, slots)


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
    """batch with each filled slot holding its borrowed chunk at weight 1
    (a scatter over distinct positions; unfilled targets keep their own
    values).

    Private helper - single consumer is BorrowChunks.applied_to.
    Inputs: batch, slots, filled ([B, high]), vectors ([B, high, d]),
        keys ([B, high]). Output: ChunkBatch.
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
