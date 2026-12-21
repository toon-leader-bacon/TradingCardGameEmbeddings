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
from types import MappingProxyType
from functools import cached_property
from typing import Any, Mapping, Protocol

import numpy as np

from src.data_refinement.card_chunking.frontier_depth import (
    ROOT_DEPTH,
    FrontierDepth,
)
from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.resident.dojo_chains import DojoChains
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
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext, ChunkModSpec
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.expand_fields import expansions_in, with_skipped_keys
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.shared_suites import NO_SHARED_SUITES, SharedSuites
from src.utils.chunk_mods.staged_chain import (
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
    shared_suites: SharedSuites = NO_SHARED_SUITES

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
        spec: "ResidentDojoSpec",
        task: StagedChain,
        masked_keys: FixedKeys | None = None,
        *,
        planned: bool = False,
    ) -> DojoChains:
        """A dojo's chains: task on every split; on TRAIN, per game it
        reads, task then its augmentation chain (if it names one), and,
        when it takes them, that game's suite and the every-card suite,
        composed stage by stage; every chain at the dojo's base depth.
        A TRAIN chain's ExpandFields skips the task's fixed-key masked
        keys (masked_keys), whose subtrees collapse to one masked chunk
        anyway. Whether the TRAIN chains fit extra_slots is checked at
        assembly (DojoChains.most_added_slots).

        Inputs: spec (its name, games, augmentation,
            takes_shared_augmentations and base_depth), task (built and
            staged, at FIELD_DEPTH), masked_keys (the keys task masks by
            fixed keys, a masked-field dojo's; None for none), planned
            (the step planner lays the dojo out: any mod may run at base
            depth 0, the planner opening pointers as the tree allows).
        Output: DojoChains.
        Side effects: none.
        Exceptions: ValueError as named_chain or FixedKeys.key_ids, for a
            task holding an ExpandFields (task chains run on every split,
            and validation and scoring read at the base depth), for a
            TRAIN chain whose sources hold two (naming them), for a
            masked-field dojo at ROOT_DEPTH (its fields' nearest held
            ancestor is the root, so the mask would hide the whole card),
            or for any other dojo at ROOT_DEPTH that is not planned whose
            task or TRAIN chains hold a stage-1 or stage-2 mod: a
            whole card is one keyless pointer, so a mod that edits
            pointers (a deck mask, a borrow, a drop) would hide nothing
            or empty the card; vector mods are allowed. Such a dojo with
            shared suites turns them off (`shared_augmentations: off`)
            unless they are vector-only.

        Example:
            >>> chains = context.dojo_chains(spec, EMPTY_CHAIN)  # jittered
            >>> chains.chain_for(GameId.MTG, Split.TRAIN).flat
            (borrow, shuffle, deck mask, extra mask, dim, blend, noise)
        """
        result: dict[GameId, StagedChain] = {}

        # The dojo's own augmentation, built once
        own = EMPTY_CHAIN
        if spec.augmentation is not None:
            own = self.named_chain(spec.name, spec.augmentation)

        # Each game's TRAIN chain: the shared suites only when the dojo takes them
        suites = (
            self.shared_suites if spec.takes_shared_augmentations else NO_SHARED_SUITES
        )
        for game in spec.games:
            sources = (
                ("its task", task),
                (f"augmentation {spec.augmentation!r}", own),
                (f"the {game.value} suite", suites.game_suite(game)),
                ("the every-card suite", suites.every_card),
            )
            _require_one_expansion(spec.name, sources)
            train = task.then(own).then(suites.game_suite(game)).then(suites.every_card)
            if masked_keys is not None and game in masked_keys.games:
                ids = masked_keys.key_ids(self.tables, game).tolist()
                train = with_skipped_keys(train, frozenset(ids))
            result[game] = train.at_depth(spec.base_depth)

        # Validate: a whole card has no pointers of its own to edit
        if spec.base_depth == ROOT_DEPTH:
            _require_unmasked_at_root(spec.name, masked_keys)
            if not planned:
                for chain in (task, *result.values()):
                    _require_vector_mods_only(spec.name, chain)
        return DojoChains(task.at_depth(spec.base_depth), MappingProxyType(result))

    def built_chain(self, dojo: str, specs: tuple[ChunkModSpec, ...]) -> StagedChain:
        """A dojo's own task specs built in the run's mod context and
        staged, errors naming the dojo.

        Inputs: dojo (its name, for errors), specs.
        Output: StagedChain (EMPTY_CHAIN for no specs).
        Side effects: none.
        Exceptions: ValueError naming the dojo, for a spec that cannot be
            built in mod_context (a masked field a whole-card run has no
            key for) or a chain out of stage order.

        Example:
            >>> context.built_chain("rarity.mtg", recipe.task_specs())
        """
        return built_staged_chain(specs, self.mod_context, f"dojo {dojo!r}")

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
        return built_staged_chain(
            specs, self.mod_context, f"dojo {dojo!r}, chain {name!r}"
        )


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
    def base_depth(self) -> FrontierDepth:
        """Where its cards' pointers start before any mod runs, on every
        split (FIELD_DEPTH by default). Inputs: none. Output:
        FrontierDepth. Side effects: none. Exceptions: none."""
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


def _require_one_expansion(
    dojo: str, sources: tuple[tuple[str, StagedChain], ...]
) -> None:
    """Raise when the chains composed into one TRAIN chain hold more than
    one ExpandFields between them.

    Private helper - single consumer is DojoBuildContext.dojo_chains.
    Inputs: dojo (its name, for the message), sources ((name, chain) per
        source, in composition order, the task first). Output: none.
        Side effects: none.
    Exceptions: ValueError naming the dojo and the sources holding one,
        or the task holding any.
    """
    task_name, task = sources[0]
    if expansions_in(task):
        raise ValueError(
            f"dojo {dojo!r}: {task_name} holds an ExpandFields; it belongs in "
            "an augmentation chain (TRAIN only)"
        )
    counts = [(name, len(expansions_in(chain))) for name, chain in sources]
    if sum(count for _, count in counts) > 1:
        holders = ", ".join(name for name, count in counts if count)
        raise ValueError(
            f"dojo {dojo!r}: a chain holds at most one ExpandFields, but "
            f"{holders} hold {sum(count for _, count in counts)}"
        )


def _require_unmasked_at_root(dojo: str, masked_keys: FixedKeys | None) -> None:
    """Raise for a masked-field dojo at base depth 0.

    Private helper - single consumer is DojoBuildContext.dojo_chains.
    Inputs: dojo (its name), masked_keys. Output: none. Side effects: none.
    Exceptions: ValueError naming the dojo.
    """
    if masked_keys is not None:
        raise ValueError(
            f"dojo {dojo!r} masks fields but reads whole cards (base depth 0), "
            "where the mask would hide the whole card; give it base depth 1 or "
            "deeper"
        )


def _require_vector_mods_only(dojo: str, chain: StagedChain) -> None:
    """Raise unless chain holds only stage-3 (vector) mods: what a dojo
    reading whole cards (base depth 0) may run.

    Private helper - single consumer is DojoBuildContext.dojo_chains.
    Inputs: dojo (its name, for the message), chain. Output: none.
    Side effects: none.
    Exceptions: ValueError naming the dojo and the first such mod.
    """
    pointer_editing = chain.size_mods + chain.pointer_mods
    if pointer_editing:
        raise ValueError(
            f"dojo {dojo!r} reads whole cards (base depth 0), where "
            f"{type(pointer_editing[0]).__name__} has no field pointers to edit; "
            f"give it base depth 1, or keep its chains (and shared "
            f"augmentations) to vector mods"
        )
