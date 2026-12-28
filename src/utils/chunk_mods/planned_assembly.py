"""PlannedAssembler: the device stage of the step planner
(plans/step_planner.md, "From a ready plan to the device"). A planned
bay already on the device (DeviceStep) becomes the model's input: one
gather from the run table (X[chunk_ids], key ids
chunk_key_ids[chunk_ids]), then the run's vector mod table applied in
table order, each edit over the whole batch under its entry's mask.

Every bay card is a card of the batch, padding cards included (absent,
owning no slot), and every bay slot a slot of it, padding slots
included (weight 0, owned by no card), so the shapes are the bay's
[B_max] cards over [P_max] packed slots whatever the step kept; each
padding card is its own group. No vector edit raises a weight from 0
(VectorEdit), so absent cards stay absent with no guard.

Assembly makes no copy from the host and reads no device value, so it
queues behind whatever copied the set (the step copy stream's event).
The batch's weights and groups are views of the set's arrays: the set
is not overwritten until the step reading them is over (the copy
stream's released events).
"""

from dataclasses import dataclass

import torch

from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.vector_mods import VectorModTable
from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.step_planning.step_input import BatchArrays


@dataclass(frozen=True, eq=False)
class PlannedBatch:
    """One planned step on the device: batch (ChunkBatch of B_max cards
    over P_max slots) and groups (CardGroups [B_max]). batch.weights and groups.copies
    are views of the DeviceStep it was assembled from: valid only for
    that step (until its StepCopies.finished); keep a copy, never the
    view."""

    batch: ChunkBatch
    groups: CardGroups


class PlannedAssembler:
    """Planned bays -> PlannedBatch, over one run's X and vector mod
    table."""

    def __init__(self, tables: ChunkTables, vector_mods: VectorModTable) -> None:
        """Inputs: tables (the run's X; run_table and run_chunk_key_ids on
            its device), vector_mods (planned_chains_of's table, its
            edits' tensors on that device).
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> assembler = PlannedAssembler(tables, vector_mods)
        """
        self._tables = tables
        self._vector_mods = vector_mods

    @property
    def tables(self) -> ChunkTables:
        """The run's X it gathers from. Inputs: none. Output: ChunkTables.
        Side effects: none. Exceptions: none."""
        return self._tables

    @property
    def device(self) -> torch.device:
        """X's device (where a DeviceStep for this assembler lives).
        Inputs: none. Output: torch.device. Side effects: none.
        Exceptions: none."""
        return self._tables.device

    def assembled(self, step: DeviceStep, generator: torch.Generator) -> PlannedBatch:
        """step's cards: gathered, then every vector mod table entry's
        edit under its mask, in table order.

        Inputs: step (a copied bay on the tables' device, with this
            table's vector mod count), generator (on the tables' device;
            the edits' value draws).
        Output: PlannedBatch of step.limits.max_cards cards.
        Side effects: device work only; advances generator.
        Exceptions: ValueError if step holds another vector mod count.

        Example:
            >>> planned = assembler.assembled(copied.step, generator)
            >>> embeddings = model(planned.batch, planned.groups)[: fill.cards]
        """
        # Validate inputs
        self._require_table_of(step.vector_mods)
        groups = _padded_group_ids(step.group_ids)
        return self._built(
            step.chunk_ids,
            step.weights,
            step.card_offsets,
            step.vector_selections,
            CardGroups(groups, step.copies),
            generator,
        )

    def assembled_arrays(
        self, batch: BatchArrays, generator: torch.Generator
    ) -> PlannedBatch:
        """A step program's batch (BatchArrays on the tables' device) as
        the model's input: as assembled, its decks the groups (padding
        cards already decks of their own).

        Inputs: batch (its vector selections this table's entries),
            generator (on the tables' device).
        Output: PlannedBatch of the batch's C cards.
        Side effects: device work only; advances generator.
        Exceptions: ValueError if batch holds another vector mod count.

        Example:
            >>> planned = assembler.assembled_arrays(device_set.batch, generator)
        """
        self._require_table_of(int(batch.vector_selections.shape[0]))
        return self._built(
            batch.chunk_ids,
            batch.weights,
            batch.card_offsets,
            batch.vector_selections,
            CardGroups(batch.deck_ids, batch.copies),
            generator,
        )

    def _built(
        self,
        chunk_ids: torch.Tensor,
        weights: torch.Tensor,
        card_offsets: torch.Tensor,
        vector_selections: torch.Tensor,
        groups: CardGroups,
        generator: torch.Generator,
    ) -> PlannedBatch:
        """One gather, then each vector mod entry's edit under its mask.

        Private helper - consumers are assembled and assembled_arrays.
        Inputs: the step's arrays, groups, generator. Output: PlannedBatch.
        Side effects: device work only; advances generator.
        Exceptions: none.
        """
        # One gather: each slot's vector and key from the run table
        ids = chunk_ids.long()
        result = ChunkBatch(
            self._tables.run_table[ids].float(),
            weights,
            self._tables.run_chunk_key_ids[ids],
            card_offsets,
        )

        # Each vector mod entry in table order, under its mask
        for entry, edit in enumerate(self._vector_mods.edits):
            result = edit.edited_where(result, vector_selections[entry], generator)
        return PlannedBatch(result, groups)

    def _require_table_of(self, vector_mods: int) -> None:
        """Refuse a step sized for another vector mod table.

        Private helper - consumers are assembled and assembled_arrays.
        Inputs: vector_mods (the step's entry count). Output: none.
        Side effects: none. Exceptions: ValueError.
        """
        if vector_mods != len(self._vector_mods):
            raise ValueError(
                f"the bay holds {vector_mods} vector mod entries, the "
                f"table {len(self._vector_mods)}"
            )


def _padded_group_ids(group_ids: torch.Tensor) -> torch.Tensor:
    """group_ids with every -1 replaced by a fresh id, consecutive after
    the largest real one, on their device (no device read).

    Private helper - single consumer is PlannedAssembler.assembled.
    Inputs: group_ids (int32 [B], -1 for padding). Output: int32 [B].
    Side effects: device work. Exceptions: none.
    """
    padding = group_ids < 0
    first_free = group_ids.max().clamp(min=-1) + 1
    fresh = first_free + torch.cumsum(padding, 0, dtype=torch.int32) - 1
    return torch.where(padding, fresh, group_ids).to(torch.int32)
