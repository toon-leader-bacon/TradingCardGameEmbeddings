"""The chains' host forms: SizeMod, PointerMod and VectorMod (the device
mods that build their host forms), and planned_chains_of, a run's chain
table as the step planner's PlannedChains plus the run's vector mod
table. The planner (../step_planning/) knows only the host-form
protocols; this package, above it, builds the forms.

SizeMod and PointerMod look alike at runtime (both have planned), so a
mod's stage is the StagedChain field it sits in (checked against its
ModStage there), never an isinstance check here.
"""

from typing import Protocol, Sequence, runtime_checkable

from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.card_assembler import ChunkMod
from src.utils.chunk_mods.chunk_edits import ChunkEdit, VectorEdit
from src.utils.chunk_mods.staged_chain import StagedChain
from src.utils.chunk_mods.vector_mod_table import VectorModTable
from src.utils.step_planning.host_selections import HostSelection
from src.utils.step_planning.pointer_mods import HostPointerMod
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


@runtime_checkable
class PointerMod(Protocol):
    """A stage-2 device mod with a host form."""

    def planned(self, tables: ChunkTables) -> HostPointerMod:
        """Its host form over the run's tables (built once per run).

        Inputs: tables. Output: HostPointerMod. Side effects: host reads
            of the tensors it needs. Exceptions: ValueError if it has none.
        """
        ...


@runtime_checkable
class VectorMod(Protocol):
    """A stage-3 device mod: the host chooses its slots, the device edits
    them."""

    @property
    def edit(self) -> ChunkEdit:
        """Its edit (a VectorEdit too, checked by _vector_edit): the vector
        mod table entry. Inputs: none. Output: ChunkEdit. Side effects:
        none. Exceptions: none."""
        ...

    def planned_selection(self, tables: ChunkTables) -> HostSelection:
        """Which slots it edits, as a host form (built once per run).

        Inputs: tables. Output: HostSelection. Side effects: host reads.
        Exceptions: ValueError as its selection's planned.
        """
        ...


def planned_chains_of(
    chains: Sequence[StagedChain], tables: ChunkTables
) -> tuple[tuple[PlannedChain, ...], VectorModTable]:
    """The run's chain table as host forms, indexed like chains (what
    StepPlanner takes), and the run's vector mod table, which only a
    run-level builder can number.

    Inputs: chains (the run's chain table), tables.
    Output: (one PlannedChain per chain, the VectorModTable its
        vector_selections index).
    Side effects: none beyond each mod's host reads.
    Exceptions: ValueError if a mod has no host form of its stage.

    Example:
        >>> planned, table = planned_chains_of((staged_chain_of(mods),), tables)
    """
    # Number the vector mods across every chain first
    table, entries = _vector_mod_table_of(chains)

    # Then each chain's host forms, with its entries
    result = tuple(
        _planned_chain_of(chain, chain_entries, tables)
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
    Side effects: none. Exceptions: ValueError if a vector mod is not a
        VectorMod.
    """
    edits: list[VectorEdit] = []
    entry_of: dict[tuple[VectorEdit, int], int] = {}
    result: list[tuple[int, ...]] = []

    # Each chain's vector mods: the n-th listing of an edit, its n-th entry
    for chain in chains:
        listed: dict[VectorEdit, int] = {}
        chain_entries: list[int] = []
        for mod in chain.vector_mods:
            edit = _vector_edit(_vector_mod(mod))
            occurrence = listed.get(edit, 0)
            listed[edit] = occurrence + 1
            if (edit, occurrence) not in entry_of:
                entry_of[(edit, occurrence)] = len(edits)
                edits.append(edit)
            chain_entries.append(entry_of[(edit, occurrence)])
        result.append(tuple(chain_entries))
    return VectorModTable(tuple(edits)), tuple(result)


def _planned_chain_of(
    chain: StagedChain, entries: tuple[int, ...], tables: ChunkTables
) -> PlannedChain:
    """One chain's host forms, its vector mods' selections paired with
    their entries.

    Private helper - single consumer is planned_chains_of.
    Inputs: chain, entries (one per vector mod), tables.
    Output: PlannedChain. Side effects: none.
    Exceptions: as planned_chains_of.
    """
    size_mods = tuple(_size_form(mod, tables) for mod in chain.size_mods)
    pointer_mods = tuple(_pointer_form(mod, tables) for mod in chain.pointer_mods)
    vector_selections = tuple(
        (_vector_mod(mod).planned_selection(tables), entry)
        for mod, entry in zip(chain.vector_mods, entries)
    )
    return PlannedChain(chain.base_depth, size_mods, pointer_mods, vector_selections)


def _size_form(mod: ChunkMod, tables: ChunkTables) -> PlannedMod:
    """A stage-1 mod's host form, refused when it has none.

    Private helper - single consumer is _planned_chain_of.
    Inputs: mod, tables. Output: PlannedMod. Side effects: its host reads.
    Exceptions: ValueError naming the mod.
    """
    if not isinstance(mod, SizeMod):
        raise ValueError(f"{type(mod).__name__} has no host form")
    return mod.planned(tables)


def _pointer_form(mod: ChunkMod, tables: ChunkTables) -> HostPointerMod:
    """A stage-2 mod's host form, refused when it has none.

    Private helper - single consumer is _planned_chain_of.
    Inputs: mod, tables. Output: HostPointerMod. Side effects: its host
    reads. Exceptions: ValueError naming the mod.
    """
    if not isinstance(mod, PointerMod):
        raise ValueError(f"{type(mod).__name__} has no host form")
    return mod.planned(tables)


def _vector_edit(mod: VectorMod) -> VectorEdit:
    """mod's edit as a VectorEdit, refused when it has no device form.

    Private helper - single consumer is _vector_mod_table_of.
    Inputs: mod. Output: VectorEdit. Side effects: none.
    Exceptions: ValueError naming the edit.
    """
    edit = mod.edit
    if not isinstance(edit, VectorEdit):
        raise ValueError(f"{type(edit).__name__} has no device vector form")
    return edit


def _vector_mod(mod: ChunkMod) -> VectorMod:
    """mod as a VectorMod, refused when it is not one.

    Private helper - consumers are _vector_mod_table_of and _planned_chain_of.
    Inputs: mod. Output: VectorMod. Side effects: none.
    Exceptions: ValueError naming the mod.
    """
    if not isinstance(mod, VectorMod):
        raise ValueError(f"{type(mod).__name__} has no host selection")
    return mod
