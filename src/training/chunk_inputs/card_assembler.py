"""The ChunkMod Strategy, and CardAssembler: card rows of one game +
mods -> the ChunkBatch the chunked model reads, over a run's ChunkTables.

The model never gathers from X and never applies mods: a dojo or the
trainer asks the assembler for "these card rows of this game, with these
mods" and hands the batch to the model. With no mods the batch is the
canonical card (what scoring and evaluation use).
"""

from typing import Protocol, Sequence

import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.schema.game_id import GameId
from src.training.chunk_inputs.chunk_tables import ChunkTables
from src.training.chunk_inputs.game_chunks import GameChunks


class ChunkMod(Protocol):
    """Strategy: one random edit of a batch of one game's cards' chunks,
    made on the device. A frozen, configured object: applied_to returns a
    new ChunkBatch (never mutating its input), draws only from generator
    and never reads a device value."""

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

    def assemble(
        self,
        game: GameId,
        rows: torch.Tensor,
        mods: Sequence[ChunkMod],
        generator: torch.Generator,
    ) -> ChunkBatch:
        """The batch of rows' cards: their chunks gathered from game's X
        (float32, weight 1 per real chunk, 0 per pad and extra slot, key
        ids from the registry), then each mod applied in order.

        Inputs: game; rows (int64 [B] card snapshot rows of game, on the
            tables' device; not range-checked, since that would read the
            device: valid rows are the caller's invariant. An out-of-range
            row is an IndexError on the CPU, but a device-side assert on
            CUDA/ROCm, which poisons the context); mods (applied in order; () for the
            canonical cards); generator (on the tables' device).
        Output: ChunkBatch [B, C_max + extra_slots, d] on the tables'
            device.
        Side effects: advances generator (through the mods).
        Exceptions: ValueError if the tables lack game, rows is not int64
            1-D on the tables' device, or generator is on another device
            type; whatever a mod raises.

        Example:
            >>> batch = assembler.assemble(GameId.MTG, rows, (), generator)
            >>> model(batch).shape
            torch.Size([1024, 256])
        """
        chunks = self._tables.chunks_of(game)

        # Validate inputs
        _require_rows_and_generator(rows, generator, chunks.device)

        # Gather: chunk ids, then vectors, weights and keys
        result = _gathered_batch(chunks, rows, self._extra_slots)

        # Each mod, in order
        for mod in mods:
            result = mod.applied_to(result, game, self._tables, generator)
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


def _gathered_batch(
    chunks: GameChunks, rows: torch.Tensor, extra_slots: int
) -> ChunkBatch:
    """rows' canonical batch: card_chunks[rows] padded by extra_slots pad
    ids, then the table, the weights (chunk id != pad_row) and the key ids
    gathered by those ids.

    Private helper - single consumer is CardAssembler.assemble.
    Inputs: chunks, rows, extra_slots. Output: ChunkBatch.
    Side effects: none. Exceptions: none.
    """
    chunk_ids = chunks.card_chunks[rows].long()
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
