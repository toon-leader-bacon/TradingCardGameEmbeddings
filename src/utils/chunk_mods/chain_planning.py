"""planned_chains_of: a run's chain table as the step planner's
PlannedChains plus the run's vector mod table. A StagedChain already
holds host forms; this only splits each vector mod into its selection
and its table entry, which only a run-level builder can number. The
planner (../step_planning/) knows only the host-form protocols; this
package, above it, builds the forms.
"""

from typing import Sequence

from src.utils.chunk_mods.staged_chain import StagedChain
from src.utils.chunk_mods.vector_mods import VectorEdit, VectorModTable
from src.utils.step_planning.step_planner import PlannedChain


def planned_chains_of(
    chains: Sequence[StagedChain],
) -> tuple[tuple[PlannedChain, ...], VectorModTable]:
    """The run's chain table as host forms, indexed like chains (what
    StepPlanner takes), and the run's vector mod table.

    Inputs: chains (the run's chain table).
    Output: (one PlannedChain per chain, the VectorModTable its
        vector_selections index).
    Side effects: none. Exceptions: none.

    Example:
        >>> planned, table = planned_chains_of((chain,))
    """
    # Number the vector mods across every chain first
    table, entries = _vector_mod_table_of(chains)

    # Then each chain's forms, its vector mods' selections with their entries
    result = tuple(
        PlannedChain(
            chain.base_depth,
            chain.size_mods,
            chain.pointer_mods,
            tuple(
                (mod.selection, entry)
                for mod, entry in zip(chain.vector_mods, chain_entries)
            ),
        )
        for chain, chain_entries in zip(chains, entries)
    )
    return result, table


def _vector_mod_table_of(
    chains: Sequence[StagedChain],
) -> tuple[VectorModTable, tuple[tuple[int, ...], ...]]:
    """The run's vector mod table and each chain's entries, one per
    vector mod in chain order: an edit's n-th listing in a chain takes
    the edit's n-th entry, made at its first need (a loop over chains and
    their mods, run-level).

    Private helper - single consumer is planned_chains_of.
    Inputs: chains. Output: (table, entries indexed like chains).
    Side effects: none. Exceptions: none.
    """
    edits: list[VectorEdit] = []
    entry_of: dict[tuple[VectorEdit, int], int] = {}
    result: list[tuple[int, ...]] = []

    # Each chain's vector mods: the n-th listing of an edit, its n-th entry
    for chain in chains:
        listed: dict[VectorEdit, int] = {}
        chain_entries: list[int] = []
        for mod in chain.vector_mods:
            edit = mod.edit
            occurrence = listed.get(edit, 0)
            listed[edit] = occurrence + 1
            if (edit, occurrence) not in entry_of:
                entry_of[(edit, occurrence)] = len(edits)
                edits.append(edit)
            chain_entries.append(entry_of[(edit, occurrence)])
        result.append(tuple(chain_entries))
    return VectorModTable(tuple(edits)), tuple(result)
