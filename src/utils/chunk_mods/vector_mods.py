"""The stage-3 mods: VectorEdit (an edit's device form), VectorMod (a
host selection and its edit) and VectorModTable, the run's edits
numbered once across the chain table (plans/step_planner.md, "Stage 3:
selected on the host, edited on the device"). The host chooses each
entry's slots (PlannedChain.vector_selections,
StepBuffers.vector_selections); the device applies every entry, in
table order, over the whole batch under its mask. The table is built by
chain_planning.planned_chains_of, its one writer.
"""

from dataclasses import dataclass
from typing import Protocol

import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.utils.step_planning.host_selections import HostSelection


class VectorEdit(Protocol):
    """A stage-3 edit's device form: elementwise on the selected slots of
    a planned batch, reading only the slots' run-wide key ids (no game,
    no tables). Never raises a weight from 0 (the planned batch's absent
    cards stay absent by it). Compares and hashes by value
    (VectorModTable shares one entry per equal edit)."""

    @property
    def draws_randomly(self) -> bool:
        """False when edited_where gives the same result for any
        generator. Inputs: none. Output: bool. Side effects: none.
        Exceptions: none."""
        ...

    def edited_where(
        self, batch: ChunkBatch, selected: torch.Tensor, generator: torch.Generator
    ) -> ChunkBatch:
        """Inputs: batch (a planned step's, any games), selected (bool, the
            batch's slot shape, only real slots), generator (on the
            batch's device; value draws at fixed shape).
        Output: a new ChunkBatch; unselected slots unchanged.
        Side effects: advances generator. Exceptions: none."""
        ...


@dataclass(frozen=True, eq=False)
class VectorMod:
    """A stage-3 mod: the host chooses its slots, the device edits them.

    selection: which slots, on the host.
    edit: what the device does to them (its vector mod table entry).
    """

    selection: HostSelection
    edit: VectorEdit

    @property
    def draws_randomly(self) -> bool:
        """True when either part draws randomly.

        Inputs: none. Output: bool. Side effects: none. Exceptions: none.

        Example:
            >>> VectorMod(PlannedRateSelection(0.1), DimEdit()).draws_randomly
            True
        """
        return self.selection.draws_randomly or self.edit.draws_randomly


@dataclass(frozen=True, eq=False)
class VectorModTable:
    """edits: one per entry, in the fixed run order the device applies
    them (first appearance across the chain table, chain by chain). Equal
    edits share an entry whatever their selections (the key statistics
    edits compare by spec, so every dojo building one spec shares it); a
    chain listing one edit twice uses a second entry, so its two
    selections never merge into one mask.

    The device stage (planned_assembly.py) applies them in this order.
    """

    edits: tuple[VectorEdit, ...] = ()

    def __len__(self) -> int:
        """V, the entry count (StepBuffers.allocate's vector_mods).
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return len(self.edits)
