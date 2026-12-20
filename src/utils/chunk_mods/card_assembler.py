"""The ChunkMod Strategy, and CardAssembler: card rows of one game +
mods -> the ChunkBatch the chunked model reads, over a run's ChunkTables.

The model never gathers from X and never applies mods: a dojo or the
trainer asks the assembler for "these card rows of this game, with these
mods" and hands the batch to the model. With no mods the batch is the
canonical card (what scoring and evaluation use). After any mods, the
game's Unknown sentinel rows are reset to all-zero weights, so no mod
turns an absent card into a real-looking one.
"""

from typing import Protocol, Sequence

import torch

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    FrontierDepth,
    depth_value_of,
)
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.game_chunks import GameChunks
from src.utils.step_planning.mod_stage import ModStage

# The base depths the device gathers (card_roots, card_chunks); deeper
# ones come with the step planner, which writes every step's ids
GATHERED_DEPTHS = (ROOT_DEPTH, FIELD_DEPTH)


class ChunkMod(Protocol):
    """Strategy: one random edit of a batch of one game's cards' chunks,
    made on the device. A frozen, configured object: applied_to returns a
    new ChunkBatch (never mutating its input), draws only from generator
    and never reads a device value."""

    @property
    def draws_randomly(self) -> bool:
        """False when applied_to gives the same output for any generator
        (a fixed edit); a run refuses such a mod where variety is the task.
        Inputs: none. Output: bool. Side effects: none. Exceptions: none."""
        ...

    @property
    def stage(self) -> ModStage:
        """Which stage it runs in (staged_chain.py refuses a chain out of
        stage order). Inputs: none. Output: ModStage. Side effects: none.
        Exceptions: none."""
        ...

    @property
    def added_slots(self) -> int:
        """The most chunks it can add to one card (0 for most mods): what
        it needs of the assembler's extra_slots.
        Inputs: none. Output: int >= 0. Side effects: none. Exceptions: none."""
        ...

    def applied_to(
        self,
        batch: ChunkBatch,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """Inputs: batch (game's cards), game, tables (for borrowing other
            rows' chunks), generator (on the batch's device).
        Output: a new ChunkBatch of the same shape.
        Side effects: advances generator. Exceptions: as the mod's."""
        ...


class CardAssembler:
    """Card rows + mods -> ChunkBatch, over a run's ChunkTables."""

    def __init__(self, tables: ChunkTables, extra_slots: int) -> None:
        """Inputs: tables; extra_slots (>= 0) zero-weight chunk slots after
            each game's C_max, room for mods that add chunks.
        Output: none (constructor). Side effects: none.
        Exceptions: ValueError if extra_slots < 0.

        Example:
            >>> assembler = CardAssembler(tables, extra_slots=4)
        """
        if extra_slots < 0:
            raise ValueError(f"extra_slots must be >= 0, got {extra_slots}")
        self._tables = tables
        self._extra_slots = extra_slots

    @property
    def tables(self) -> ChunkTables:
        """The run's X. Inputs: none. Output: ChunkTables.
        Side effects: none. Exceptions: none."""
        return self._tables

    @property
    def extra_slots(self) -> int:
        """The zero-weight slots after each game's C_max. Inputs: none.
        Output: int >= 0. Side effects: none. Exceptions: none."""
        return self._extra_slots

    def assemble(
        self,
        game: GameId,
        rows: torch.Tensor,
        mods: Sequence[ChunkMod],
        generator: torch.Generator,
        *,
        depth: FrontierDepth = FIELD_DEPTH,
    ) -> ChunkBatch:
        """The batch of rows' cards: their chunks at base depth gathered
        from game's X (float32, weight 1 per real chunk, 0 per pad and
        extra slot, key ids from the registry; FIELD_DEPTH: card_chunks,
        ROOT_DEPTH: card_roots, one slot), then each mod applied in order, then the
        weights of every row equal to the game's Unknown row reset to 0
        (a device torch.where, no read).

        Inputs: game; rows (int64 [B] card snapshot rows of game, on the
            tables' device; not range-checked, since that would read the
            device: valid rows are the caller's invariant. An out-of-range
            row is an IndexError on the CPU, but a device-side assert on
            CUDA/ROCm, which poisons the context); mods (applied in order; () for the
            canonical cards); generator (on the tables' device); depth
            (FIELD_DEPTH or ROOT_DEPTH until the step planner).
        Output: ChunkBatch [B, C + extra_slots, d] on the tables' device
            (C = C_max at FIELD_DEPTH, 1 at ROOT_DEPTH).
        Side effects: advances generator (through the mods).
        Exceptions: ValueError if the tables lack game, rows is not int64
            1-D on the tables' device, generator is on another device
            type, depth is neither FIELD_DEPTH nor ROOT_DEPTH, or depth is
            ROOT_DEPTH and game's chunker has no roots; whatever a mod
            raises.

        Example:
            >>> batch = assembler.assemble(GameId.MTG, rows, (), generator)
            >>> model(batch).shape
            torch.Size([1024, 256])
        """
        chunks = self._tables.chunks_of(game)

        # Validate inputs
        _require_rows_and_generator(rows, generator, chunks.device)

        # Gather: chunk ids at depth, then vectors, weights and keys
        result = _gathered_batch(chunks, rows, self._extra_slots, depth)

        # Each mod, in order
        for mod in mods:
            result = mod.applied_to(result, game, self._tables, generator)

        # Absent cards stay absent whatever the mods did
        if mods:
            result = _unknown_rows_zeroed(result, rows, chunks.unknown_row)
        return result


def _require_rows_and_generator(
    rows: torch.Tensor, generator: torch.Generator, device: torch.device
) -> None:
    """Raise unless rows is int64 1-D on device and generator draws on
    device's type (metadata only).

    Private helper - single consumer is CardAssembler.assemble.
    Inputs: rows, generator, device. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    if rows.dtype != torch.int64 or rows.dim() != 1 or rows.device != device:
        raise ValueError(
            f"rows must be int64 [B] on {device}, got {rows.dtype} "
            f"{tuple(rows.shape)} on {rows.device}"
        )
    if generator.device.type != device.type:
        raise ValueError(
            f"the generator draws on {generator.device}, the tables are on {device}"
        )


def _card_ids_at(
    chunks: GameChunks, rows: torch.Tensor, depth: FrontierDepth
) -> torch.Tensor:
    """rows' chunk ids at depth, int64 [B, C].

    Private helper - single consumer is _gathered_batch.
    Inputs: chunks, rows, depth. Output: int64 [B, C_max] or [B, 1].
    Side effects: none.
    Exceptions: ValueError for a depth other than FIELD_DEPTH and
        ROOT_DEPTH (deeper ones come with the step planner), or
        ROOT_DEPTH when chunks.holds_roots is False.
    """
    if depth == FIELD_DEPTH:
        return chunks.card_chunks[rows].long()
    if depth not in GATHERED_DEPTHS:
        raise ValueError(
            f"base depth {depth_value_of(depth)} is read through the step "
            f"planner; the device gathers depths 0 and 1 only"
        )
    if not chunks.holds_roots:
        raise ValueError(
            f"{chunks.game.value}'s {chunks.stamp.chunker.value} chunks have no "
            f"root to read at base depth 0"
        )
    return chunks.card_roots[rows].long().unsqueeze(1)


def _unknown_rows_zeroed(
    batch: ChunkBatch, rows: torch.Tensor, unknown_row: int
) -> ChunkBatch:
    """batch with every chunk weight of the cards whose row is unknown_row
    set to 0 (vectors and keys unchanged; weight 0 reads as absent).

    Private helper - single consumer is CardAssembler.assemble.
    Inputs: batch, rows (int64 [B], the batch's card rows), unknown_row.
    Output: ChunkBatch. Side effects: none. Exceptions: none.
    """
    unknown = (rows == unknown_row).unsqueeze(1)
    weights = batch.weights.masked_fill(unknown, 0.0)
    return ChunkBatch(batch.vectors, weights, batch.key_ids)


def _gathered_batch(
    chunks: GameChunks, rows: torch.Tensor, extra_slots: int, depth: FrontierDepth
) -> ChunkBatch:
    """rows' batch at depth before any mod: card_chunks[rows]
    (FIELD_DEPTH) or card_roots[rows] as one slot (ROOT_DEPTH), padded by
    extra_slots pad ids, then the table, the weights (chunk id != pad_row)
    and the key ids gathered by those ids.

    Private helper - single consumer is CardAssembler.assemble.
    Inputs: chunks, rows, extra_slots, depth. Output: ChunkBatch.
    Side effects: none.
    Exceptions: ValueError for a depth the device does not gather, or
        ROOT_DEPTH on a game with no roots.
    """
    chunk_ids = _card_ids_at(chunks, rows, depth)
    if extra_slots:
        pads = torch.full(
            (chunk_ids.shape[0], extra_slots),
            chunks.pad_row,
            dtype=torch.int64,
            device=chunk_ids.device,
        )
        chunk_ids = torch.cat([chunk_ids, pads], dim=1)
    return ChunkBatch(
        vectors=chunks.table[chunk_ids].float(),
        weights=(chunk_ids != chunks.pad_row).float(),
        key_ids=chunks.chunk_key_ids[chunk_ids],
    )
