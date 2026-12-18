"""Building resident dojos: what a dojo's spec is built against
(DojoBuildContext) and the spec contract (ResidentDojoSpec).

A run builds every dojo once at assembly, on the host: first the dojos
that are not derived, then the derived ones (misfits), whose context
carries the rows the others cover. Deck tables are shared: a dojo asks
the context's DeckTables for the sources it reads (built on the first
request) and reports them in deck_sources(). A dojo that keeps tables
of its own on disk (teacher neighbours, metric tables) stores them
through the context's TableStore. Teacher neighbour dojos ask the
context's TeacherShelf for a named run teacher. The tensorizer joins the
context with the metric dojos.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Mapping, Protocol

import numpy as np

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.resident.head_reset_policy import HeadResetPolicy
from src.dojos.resident.orders import ChainPair
from src.dojos.resident.resident_dojo import ResidentDojo
from src.dojos.tensor_tables.card_row_index import CardRowIndex
from src.dojos.tensor_tables.deck_table import DeckTables
from src.dojos.tensor_tables.table_store import TableStore
from src.dojos.tensor_tables.tensorizer import Tensorizer
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.teacher.teacher_cache import Teacher
from src.utils.chunk_inputs.card_assembler import ChunkMod
from src.utils.chunk_inputs.chunk_mod_building import (
    ChunkModContext,
    ChunkModSpec,
    chain_of,
)
from src.utils.chunk_inputs.chunk_tables import ChunkTables


@dataclass(frozen=True, eq=False)
class DojoBuildContext:
    """What every resident dojo spec is built against.

    tables: the run's X. card_snapshots: every run game's.
    extra_slots: the assembler's free chunk slots per card; assembly
        refuses a dojo whose TRAIN chain can add more (chain_pairs).
    regression_loss: the run's regression loss (metric dojos).
    holdout: the run's. mod_context: what chunk mod specs build against.
    chains: the config's named chunk_mods chains, as specs.
    deck_tables: the run's shared deck tables (builds a source's table
        on its first request).
    table_store: the disk cache of stamped tables (shared by every run:
        one entry per name).
    embedding_dim: the model's card embedding width (heads read it).
    covered_rows: for derived dojos only (None otherwise): per game and
        split, the rows the other dojos' task data covers (host bool
        [rows of the game's card snapshot]).
    teachers: the run's named teachers, or None when the config has no
        teachers: section.
    tensorizer (derived, built on first use): the run's metric
        Tensorizer.
    """

    tables: ChunkTables
    card_snapshots: Mapping[GameId, CardSnapshot]
    extra_slots: int
    regression_loss: RegressionLossKind
    holdout: HoldoutSpec
    mod_context: ChunkModContext
    chains: Mapping[str, tuple[ChunkModSpec, ...]]
    deck_tables: DeckTables
    table_store: TableStore
    embedding_dim: int
    covered_rows: Mapping[GameId, Mapping[Split, np.ndarray]] | None = None
    teachers: "TeacherShelf | None" = None

    @cached_property
    def tensorizer(self) -> Tensorizer:
        """The run's metric tensorizer, over this context's card snapshots,
        deck tables and holdout; built on first use (its CardRowIndex
        views the snapshots' uuids). A context copied with
        dataclasses.replace (derived dojos) builds its own.

        Inputs: none. Output: Tensorizer. Side effects: built once.
        Exceptions: ValueError if a card snapshot's uuids are not
            ascending (CardRowIndex.of).

        Example:
            >>> context.tensorizer.stamp_of(declaration)
        """
        return Tensorizer(
            CardRowIndex.of(self.card_snapshots),
            self.card_snapshots,
            self.deck_tables,
            self.holdout,
        )

    def chain_pair(
        self, dojo: str, task: tuple[ChunkMod, ...], augmentation: str | None
    ) -> ChainPair:
        """A dojo's ChainPair: its task chain and the named augmentation
        chain built in the run's mod context (none when augmentation is
        None). Whether it fits extra_slots is checked at assembly, on
        every built dojo's chain_pairs.

        Inputs: dojo (its name, for errors), task (built), augmentation
            (a chains name, or None).
        Output: ChainPair.
        Side effects: none.
        Exceptions: ValueError as named_chain.

        Example:
            >>> context.chain_pair("decks.mtg", (), "jittered").for_split(Split.TRAIN)
        """
        if augmentation is None:
            return ChainPair(task, ())
        return ChainPair(task, self.named_chain(dojo, augmentation))

    def built_chain(
        self,
        dojo: str,
        specs: tuple[ChunkModSpec, ...],
        chain_name: str | None = None,
    ) -> tuple[ChunkMod, ...]:
        """specs built in the run's mod context, errors naming the dojo
        (a dojo's own task chain, or a config chain).

        Inputs: dojo (its name, for errors), specs, chain_name (the config
            chain's, for errors; None for a dojo's own).
        Output: tuple of ChunkMod (empty for no specs).
        Side effects: none.
        Exceptions: ValueError naming the dojo, for a spec that cannot be
            built in mod_context (a masked field a whole-card run has no
            key for).

        Example:
            >>> context.built_chain("rarity.mtg", recipe.task_specs())
        """
        try:
            return chain_of(specs, self.mod_context)
        except ValueError as error:
            where = f"dojo {dojo!r}"
            if chain_name is not None:
                where += f", chain {chain_name!r}"
            raise ValueError(f"{where}: {error}") from error

    def named_chain(self, dojo: str, name: str) -> tuple[ChunkMod, ...]:
        """The config's chunk_mods chain called name, built in the run's
        mod context (an augmentation chain, or a self-pair dojo's
        variants).

        Inputs: dojo (its name, for errors), name (a chains name).
        Output: tuple of ChunkMod.
        Side effects: none.
        Exceptions: ValueError naming the dojo and the chain, for an
            unknown chain or a spec that cannot be built in mod_context.

        Example:
            >>> context.named_chain("self_pairs.mtg", "jittered")
            (mask, dropout)
        """
        specs = self.chains.get(name)
        if specs is None:
            raise ValueError(
                f"dojo {dojo!r}: chain {name!r} is not in chunk_mods "
                f"{sorted(self.chains)}"
            )
        return self.built_chain(dojo, specs, name)


class TeacherShelf(Protocol):
    """The run's named teachers (implemented in training, which opens the
    deck snapshots a teacher counts; the dojos only name a teacher)."""

    def teachers_of(self, name: str, game: GameId) -> Mapping[Split, Teacher]:
        """The named teacher's views for game, one per student split
        (TRAIN and VALIDATION always, TEST when configured).

        Inputs: name (a teachers: entry), game.
        Output: Split -> Teacher.
        Side effects: loads or builds the teachers on the first request
            (cached on disk, and per process).
        Exceptions: ValueError naming an unknown teacher or a game the
            teacher does not build.

        Example:
            >>> context.teachers.teachers_of("ppmi", GameId.MTG)[Split.TRAIN].table.dim
            128
        """
        ...


class ResidentDojoSpec(Protocol):
    """A dojo's parsed config entry: what it is called, which games it
    reads, how its head resets, and how it is built."""

    @property
    def name(self) -> str:
        """The dojo's unique run name. Inputs: none. Output: str.
        Side effects: none. Exceptions: none."""
        ...

    @property
    def games(self) -> frozenset[GameId]:
        """Every game whose cards it reads (the run builds X for the union).
        Inputs: none. Output: frozenset. Side effects: none.
        Exceptions: none."""
        ...

    @property
    def derived(self) -> bool:
        """True for a dojo built after the others, from covered_rows
        (misfits). Inputs: none. Output: bool. Side effects: none.
        Exceptions: none."""
        ...

    @property
    def augmentation(self) -> str | None:
        """Its augmentation chain's name in chunk_mods, or None.
        Inputs: none. Output: str | None. Side effects: none.
        Exceptions: none."""
        ...

    @property
    def head_reset(self) -> HeadResetPolicy:
        """When its head resets. Inputs: none. Output: HeadResetPolicy.
        Side effects: none. Exceptions: none."""
        ...

    def built(self, context: DojoBuildContext) -> ResidentDojo[Any]:
        """The dojo, its parts in host memory.

        Inputs: context (covered_rows set exactly when derived).
        Output: ResidentDojo named self.name.
        Side effects: reads its data; may build and store tables.
        Exceptions: the kind's (ValueError for unusable data).

        Example:
            >>> dojo = spec.built(context)
        """
        ...
