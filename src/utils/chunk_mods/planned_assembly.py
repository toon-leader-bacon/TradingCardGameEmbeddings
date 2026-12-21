"""PlannedAssembler: the device stage of the step planner
(plans/step_planner.md, "From a ready plan to the device"). A planned
bay (step_planning.StepBuffers) becomes the model's input: its arrays
copied to the device, one gather from the run table (X[chunk_ids], key
ids chunk_key_ids[chunk_ids]), then the run's vector mod table applied
in table order, each edit over the whole batch under its entry's mask.

Every bay row is a card of the batch, padding rows included (absent,
every weight 0), so the shape is the bay's [B_max, W_max] whatever the
step kept; each padding row is its own group. No vector edit raises a
weight from 0 (VectorEdit), so absent cards stay absent without the
guard CardAssembler applies.

The copy is synchronous and always a copy: assembled returns once the
bay's arrays are on the device, and the batch never shares the bay's
storage (on a CPU device too), so the caller may refill the bay at once.
The threaded runway's copy stream (build step 3) replaces it with a
non-blocking copy and the bay states that keep a bay from refilling
until its copy ends.
"""

from dataclasses import dataclass

import numpy as np
import torch

from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.vector_mod_table import VectorModTable
from src.utils.step_planning.step_buffers import StepBuffers


@dataclass(frozen=True, eq=False)
class PlannedBatch:
    """One planned step on the device: batch (ChunkBatch [B_max, W_max,
    d]) and groups (CardGroups [B_max])."""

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

    def assembled(self, step: StepBuffers, generator: torch.Generator) -> PlannedBatch:
        """step's cards on the device: gathered, then every vector mod
        table entry's edit under its mask, in table order.

        Inputs: step (a filled bay with this table's vector mod count),
            generator (on the tables' device; the edits' value draws).
        Output: PlannedBatch of step.limits.max_cards cards, sharing no
            storage with step.
        Side effects: synchronous host-to-device copies of the bay's
            arrays; advances generator.
        Exceptions: ValueError if step holds another vector mod count.

        Example:
            >>> planned = assembler.assembled(bay, generator)
            >>> embeddings = model(planned.batch, planned.groups)[: fill.cards]
        """
        # Validate inputs
        self._require_table_of(step)

        # The bay's arrays on the device
        device = self._tables.device
        chunk_ids, weights, selections = _device_slots(step, device)

        # One gather: each slot's vector and key from the run table
        ids = chunk_ids.long()
        result = ChunkBatch(
            self._tables.run_table[ids].float(),
            weights,
            self._tables.run_chunk_key_ids[ids],
        )

        # Each vector mod entry in table order, under its mask
        for entry, edit in enumerate(self._vector_mods.edits):
            result = edit.edited_where(result, selections[entry], generator)
        return PlannedBatch(result, _device_groups(step, device))

    def _require_table_of(self, step: StepBuffers) -> None:
        """Refuse a bay sized for another vector mod table.

        Private helper - single consumer is assembled. Inputs: step.
        Output: none. Side effects: none. Exceptions: ValueError.
        """
        if step.vector_mods != len(self._vector_mods):
            raise ValueError(
                f"the bay holds {step.vector_mods} vector mod entries, the "
                f"table {len(self._vector_mods)}"
            )


def _device_slots(
    step: StepBuffers, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The bay's chunk ids, weights and vector mod masks on device.

    Private helper - single consumer is PlannedAssembler.assembled.
    Inputs: step, device. Output: (int32 [B, W], float32 [B, W],
    bool [V, B, W]), each a copy. Side effects: synchronous host-to-device
    copies. Exceptions: none.
    """
    return (
        step.chunk_ids.to(device, copy=True),
        step.weights.to(device, copy=True),
        step.vector_selections.to(device, copy=True),
    )


def _device_groups(step: StepBuffers, device: torch.device) -> CardGroups:
    """The bay's groups on device: its group ids, each padding row (-1)
    given its own id after the last real group, and its copies.

    Private helper - single consumer is PlannedAssembler.assembled.
    Inputs: step, device. Output: CardGroups [B_max], copies.
    Side effects: synchronous host-to-device copies. Exceptions: none.
    """
    group_ids = torch.from_numpy(_padded_group_ids(step.group_ids.numpy()))
    return CardGroups(
        group_ids.to(device, copy=True), step.copies.to(device, copy=True)
    )


def _padded_group_ids(group_ids: np.ndarray) -> np.ndarray:
    """group_ids with every -1 replaced by a fresh id, consecutive after
    the largest real one (vectorized).

    Private helper - single consumer is _device_groups.
    Inputs: group_ids (int32 [B], -1 for padding). Output: int32 [B].
    Side effects: none. Exceptions: none.
    """
    result = group_ids.astype(np.int32, copy=True)
    padding = result < 0
    first_free = int(result.max(initial=-1)) + 1
    result[padding] = first_free + np.arange(int(padding.sum()), dtype=np.int32)
    return result
