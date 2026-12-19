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

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Mapping, Protocol

import numpy as np

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.resident.chain_sources import ChainSources, DojoChains
from src.dojos.resident.head_reset_policy import HeadResetPolicy
from src.dojos.resident.resident_dojo import ResidentDojo
from src.dojos.tensor_tables.card_row_index import CardRowIndex
from src.dojos.tensor_tables.deck_table import DeckTables
from src.dojos.tensor_tables.table_store import TableStore
from src.dojos.tensor_tables.tensorizer import Tensorizer
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.teacher.teacher_cache import Teacher
from src.utils.chunk_inputs.chunk_mod_building import ChunkModContext, ChunkModSpec
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.shared_suites import SharedSuites
from src.utils.chunk_inputs.staged_chain import (
    EMPTY_CHAIN,
    StagedChain,
    built_staged_chain,
)


@dataclass(frozen=True, eq=False)
class DojoBuildContext:
    """What every resident dojo spec is built against.

    tables: the run's X. card_snapshots: every run game's.
    extra_slots: the assembler's free chunk slots per card; assembly
        refuses a dojo whose TRAIN chains can add more
        (DojoChains.most_added_slots of its chains()).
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
    shared_suites: the run's shared augmentation suites (built once by
        run assembly; none by default: a whole-card run's, and tests').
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
    shared_suites: SharedSuites = field(default_factory=SharedSuites.none)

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

    def dojo_chains(
        self,
        dojo: str,
        games: frozenset[GameId],
        task: StagedChain,
        augmentation: str | None,
        takes_shared: bool,
    ) -> DojoChains:
        """A dojo's composed chains: per game it reads, its task chain,
        its named augmentation chain (none when augmentation is None),
        and, when it takes them, that game's suite and the every-card
        suite. Whether the TRAIN chains fit
        extra_slots is checked at assembly (DojoChains.most_added_slots).

        Inputs: dojo (its name, for errors), games (at least one), task
            (built and staged), augmentation (a chains name, or None),
            takes_shared (False: `shared_augmentations: off`).
        Output: DojoChains.
        Side effects: none.
        Exceptions: ValueError as named_chain.

        Example:
            >>> chains = context.dojo_chains("decks.mtg", frozenset({GameId.MTG}),
            ...                              EMPTY_CHAIN, "jittered", True)
            >>> chains.chain_for(GameId.MTG, Split.TRAIN).flat
            (borrow, shuffle, deck mask, extra mask, dim, blend, noise)
        """
        result: dict[GameId, ChainSources] = {}

        # The dojo's own augmentation, built once
        own = EMPTY_CHAIN
        if augmentation is not None:
            own = self.named_chain(dojo, augmentation)

        # Each game's sources: the shared suites only when the dojo takes them
        suites = self.shared_suites if takes_shared else SharedSuites.none()
        for game in games:
            result[game] = ChainSources(
                task, own, suites.game_suite(game), suites.every_card
            )
        return DojoChains.of(result)

    def built_chain(
        self,
        dojo: str,
        specs: tuple[ChunkModSpec, ...],
        chain_name: str | None = None,
    ) -> StagedChain:
        """specs built in the run's mod context and staged, errors naming
        the dojo (a dojo's own task chain, or a config chain). Every chain
        a dojo uses passes here, so every one is in stage order.

        Inputs: dojo (its name, for errors), specs, chain_name (the config
            chain's, for errors; None for a dojo's own).
        Output: StagedChain (EMPTY_CHAIN for no specs).
        Side effects: none.
        Exceptions: ValueError naming the dojo, for a spec that cannot be
            built in mod_context (a masked field a whole-card run has no
            key for) or a chain out of stage order.

        Example:
            >>> context.built_chain("rarity.mtg", recipe.task_specs())
        """
        try:
            return built_staged_chain(specs, self.mod_context)
        except ValueError as error:
            where = f"dojo {dojo!r}"
            if chain_name is not None:
                where += f", chain {chain_name!r}"
            raise ValueError(f"{where}: {error}") from error

    def named_chain(self, dojo: str, name: str) -> StagedChain:
        """The config's chunk_mods chain called name, built in the run's
        mod context and staged (an augmentation chain, or a self-pair
        dojo's variants).

        Inputs: dojo (its name, for errors), name (a chains name).
        Output: StagedChain.
        Side effects: none.
        Exceptions: ValueError naming the dojo and the chain, for an
            unknown chain, a spec that cannot be built in mod_context, or
            a chain out of stage order.

        Example:
            >>> context.named_chain("self_pairs.mtg", "jittered").flat
            (borrow, shuffle, dim, blend, noise)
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
    def takes_shared_augmentations(self) -> bool:
        """False when its entry says `shared_augmentations: off`: its TRAIN
        chains then get neither the game suite nor the every-card suite.
        Inputs: none. Output: bool. Side effects: none. Exceptions: none."""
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
