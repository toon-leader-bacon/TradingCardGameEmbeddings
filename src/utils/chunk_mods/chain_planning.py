"""The chains' host forms: SizeMod, the device mod that builds its host
form, and planned_chains_of, a run's chain table as the step planner's
PlannedChains. The planner (../step_planning/) knows only the host-form
protocols; this package, above it, builds the forms.
"""

from typing import Protocol, Sequence, runtime_checkable

from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.staged_chain import StagedChain
from src.utils.step_planning.size_mods import PlannedMod
from src.utils.step_planning.step_planner import PlannedChain


@runtime_checkable
class SizeMod(Protocol):
    """A stage-1 device mod with a host form."""

    def planned(self, tables: ChunkTables) -> PlannedMod:
        """Its host form over the run's tables (built once per run).

        Inputs: tables. Output: PlannedMod. Side effects: one host read
            of the tensors it needs. Exceptions: none.
        """
        ...


def planned_chains_of(
    chains: Sequence[StagedChain], tables: ChunkTables
) -> tuple[PlannedChain, ...]:
    """The run's chain table as host forms, indexed like chains (what
    StepPlanner takes). Run-level, since later stages share one table
    across chains.

    Inputs: chains (the run's chain table), tables.
    Output: tuple of PlannedChain, one per chain.
    Side effects: none beyond each SizeMod.planned's host reads.
    Exceptions: ValueError if a chain holds a stage-2 or stage-3 mod
        (their host forms land in slice 2d) or a size mod with no host
        form.

    Example:
        >>> planned_chains_of((staged_chain_of(mods),), tables)
    """
    return tuple(_planned_chain_of(chain, tables) for chain in chains)


def _planned_chain_of(chain: StagedChain, tables: ChunkTables) -> PlannedChain:
    """One chain's host form.

    Private helper - single consumer is planned_chains_of.
    Inputs: chain, tables. Output: PlannedChain. Side effects: none.
    Exceptions: as planned_chains_of.
    """
    if chain.pointer_mods or chain.vector_mods:
        raise ValueError("stage-2 and stage-3 host forms land in slice 2d")
    result: list[PlannedMod] = []
    for mod in chain.size_mods:
        if not isinstance(mod, SizeMod):
            raise ValueError(f"{type(mod).__name__} has no host form")
        result.append(mod.planned(tables))
    return PlannedChain(chain.base_depth, tuple(result))
