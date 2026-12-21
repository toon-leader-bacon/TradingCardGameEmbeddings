"""VectorModTable: the run's stage-3 edits, numbered once across the
chain table (plans/step_planner.md, "Stage 3: selected on the host,
edited on the device"). The host chooses each entry's slots
(PlannedChain.vector_selections, StepBuffers.vector_selections); the
device applies every entry, in table order, over the whole batch under
its mask. Built by chain_planning.planned_chains_of, its one writer.
"""

from dataclasses import dataclass

from src.utils.chunk_mods.chunk_edits import ChunkEdit


@dataclass(frozen=True, eq=False)
class VectorModTable:
    """edits: one per entry, in the fixed run order the device applies
    them (first appearance across the chain table, chain by chain). Equal
    edits share an entry whatever their selections (the key statistics
    edits compare by spec, so every dojo building one spec shares it); a
    chain listing one edit twice uses a second entry, so its two
    selections never merge into one mask.

    Until the device stage (slice 2e) the entries are today's ChunkEdits;
    the device's VectorEdit form replaces them there.
    """

    edits: tuple[ChunkEdit, ...] = ()

    def __len__(self) -> int:
        """V, the entry count (StepBuffers.allocate's vector_mods).
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return len(self.edits)
