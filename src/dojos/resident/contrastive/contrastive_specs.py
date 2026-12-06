"""The contrastive dojos' specs: a ContrastiveDojoSpec (the keys every
contrastive kind shares) composing a positive source spec (decks, self
pairs, teacher neighbours or misfits). The style is single card, laid
out by the source's layout and scored by the spec's objective (InfoNCE,
or teacher-KL for teacher neighbours with loss kl).

Knobs: temperature (default 0.07) and per_group k (default 2, at least
2: a block row of one card has no positive pair, so its loss and
baseline would be 0 for ever; checked here, once, for every source). A
contrastive dojo has no head, so its head reset policy must be
NeverReset (the parser refuses any other). A self-pair (or misfit)
dojo's task chain is its variant mods (a named chunk_mods chain),
refused at build when no mod in it draws randomly: identical variants
teach nothing. Misfits are derived: built after the other dojos, from
the rows they cover. Teacher neighbours name a run teacher (the
config's teachers: section) and keep their tables in the TableStore.
"""

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import numpy as np

from src.dojos.loss.info_nce import require_temperature
from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.contrastive.deck_positives import DeckPositives
from src.dojos.resident.contrastive.pair_objectives import (
    InfoNceObjective,
    PairObjective,
    TeacherKlObjective,
)
from src.dojos.resident.contrastive.positive_source import PositiveSource
from src.dojos.resident.contrastive.neighbour_tables import (
    NeighbourTables,
    neighbour_stamp_of,
    neighbour_tables_of,
)
from src.dojos.resident.contrastive.self_pair_positives import SelfPairPositives
from src.dojos.resident.contrastive.staple_frequencies import (
    StapleFrequencies,
    require_staple_threshold,
    staple_frequencies_of,
    staple_stamp_of,
)
from src.dojos.resident.contrastive.teacher_neighbour_positives import (
    TeacherNeighbourPositives,
)
from src.dojos.resident.contrastive.single_card_style import SingleCardStyle
from src.dojos.resident.dojo_building import DojoBuildContext, TeacherShelf
from src.dojos.resident.head_reset_policy import HeadResetPolicy, NeverReset
from src.dojos.resident.resident_dojo import ResidentDojo
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_inputs.card_assembler import ChunkMod

DEFAULT_TEMPERATURE = 0.07
DEFAULT_PER_GROUP = 2


class NeighbourLoss(StrEnum):
    """A teacher neighbour dojo's loss: InfoNCE over the stars, or
    teacher-KL (KL to the teacher's softmax over each row's set)."""

    INFO_NCE = "info_nce"
    KL = "kl"


class PositiveSourceSpec(Protocol):
    """How a contrastive dojo's positive source, task chain and objective
    are built."""

    @property
    def derived(self) -> bool:
        """True when the source needs the other dojos' covered rows
        (misfits). Inputs: none. Output: bool. Side effects: none.
        Exceptions: none.

        Example:
            >>> MisfitPositivesSpec("jittered").derived
            True
        """
        ...

    def objective(self) -> PairObjective[Any]:
        """The objective its orders are scored with.

        Inputs: none. Output: PairObjective. Side effects: none.
        Exceptions: none.

        Example:
            >>> DeckPositivesSpec().objective()
            <InfoNceObjective>
        """
        ...

    def task_chain(self, dojo: str, context: DojoBuildContext) -> tuple[ChunkMod, ...]:
        """The dojo's task chain (on every split).

        Inputs: dojo (its name, for errors), context.
        Output: tuple of ChunkMod. Side effects: none.
        Exceptions: ValueError naming the dojo for an unusable chain.

        Example:
            >>> spec.positives.task_chain("self_pairs.mtg", context)
            (mask, dropout)
        """
        ...

    def source_of(
        self, game: GameId, per_group: int, context: DojoBuildContext
    ) -> PositiveSource:
        """The built source.

        Inputs: game, per_group (k), context.
        Output: PositiveSource. Side effects: reads its data (a deck
            table is built on the first request).
        Exceptions: the source's (ValueError for unusable data).

        Example:
            >>> spec.positives.source_of(GameId.MTG, 2, context).game
            <GameId.MTG: 'mtg'>
        """
        ...


@dataclass(frozen=True)
class DeckPositivesSpec:
    """Satisfies PositiveSourceSpec: the game's main-box decks; no task
    chain.

    staple_threshold: t for staple subsampling (finite, > 0), or None
        to draw a deck's entries uniformly.
    """

    staple_threshold: float | None = None

    def __post_init__(self) -> None:
        """Refuse a threshold that is not finite and > 0.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        if self.staple_threshold is not None:
            require_staple_threshold(self.staple_threshold)

    @property
    def derived(self) -> bool:
        """See PositiveSourceSpec: False.

        Example:
            >>> DeckPositivesSpec().derived
            False
        """
        return False

    def objective(self) -> PairObjective[Any]:
        """See PositiveSourceSpec: InfoNceObjective.

        Example:
            >>> DeckPositivesSpec().objective().needs_targets
            False
        """
        return InfoNceObjective()

    def task_chain(self, dojo: str, context: DojoBuildContext) -> tuple[ChunkMod, ...]:
        """See PositiveSourceSpec: ().

        Example:
            >>> DeckPositivesSpec().task_chain("decks.mtg", context)
            ()
        """
        return ()

    def source_of(
        self, game: GameId, per_group: int, context: DojoBuildContext
    ) -> PositiveSource:
        """See PositiveSourceSpec: DeckPositives over the shared table,
        with keep weights from the stored staple frequencies when a
        threshold is set.

        Example:
            >>> DeckPositivesSpec().source_of(GameId.MTG, 2, context).game
            <GameId.MTG: 'mtg'>
        """
        table = context.deck_tables.table_of(DeckSourceId.main(game))
        card_count = context.card_snapshots[game].card_count
        keep_weights = None
        if self.staple_threshold is not None:
            frequencies = context.table_store.tables_for(
                _staple_entry_name(table.source),
                staple_stamp_of(table, context.holdout),
                StapleFrequencies,
                lambda: staple_frequencies_of(table, context.card_snapshots[game]),
            )
            keep_weights = frequencies.keep_weights(self.staple_threshold)
        return DeckPositives(
            table,
            card_count,
            per_group,
            context.tables.device,
            keep_weights=keep_weights,
        )


@dataclass(frozen=True)
class SelfPairPositivesSpec:
    """Satisfies PositiveSourceSpec: the game's own-tier cards; the task
    chain is the chunk_mods chain named variants."""

    variants: str

    @property
    def derived(self) -> bool:
        """See PositiveSourceSpec: False.

        Example:
            >>> SelfPairPositivesSpec("jittered").derived
            False
        """
        return False

    def objective(self) -> PairObjective[Any]:
        """See PositiveSourceSpec: InfoNceObjective.

        Example:
            >>> SelfPairPositivesSpec("jittered").objective().needs_targets
            False
        """
        return InfoNceObjective()

    def task_chain(self, dojo: str, context: DojoBuildContext) -> tuple[ChunkMod, ...]:
        """See PositiveSourceSpec: the variants chain, refused when no mod
        in it draws randomly.

        Example:
            >>> SelfPairPositivesSpec("jittered").task_chain("self.mtg", context)
            (mask, dropout)
        """
        return _variant_chain(dojo, self.variants, context)

    def source_of(
        self, game: GameId, per_group: int, context: DojoBuildContext
    ) -> PositiveSource:
        """See PositiveSourceSpec: SelfPairPositives over the game's cards.

        Example:
            >>> SelfPairPositivesSpec("jittered").source_of(GameId.MTG, 2, context).per_group
            2
        """
        return SelfPairPositives(
            context.card_snapshots[game],
            context.holdout,
            per_group,
            context.tables.device,
        )


@dataclass(frozen=True)
class TeacherNeighbourPositivesSpec:
    """Satisfies PositiveSourceSpec: stars of the named run teacher's
    neighbours; no task chain.

    teacher: a name in the config's teachers: section.
    loss: INFO_NCE (default) or KL (covered-only lists, with targets).
    weighted_draw: neighbours drawn in proportion to the cosines.
    weighted_positives: anchor-neighbour pairs weighted by the cosines
        (InfoNCE only: teacher-KL grades every pair by the teacher).
    """

    teacher: str
    loss: NeighbourLoss = NeighbourLoss.INFO_NCE
    weighted_draw: bool = False
    weighted_positives: bool = False

    def __post_init__(self) -> None:
        """Refuse weighted_positives with loss kl (KL reads no positive
        weights, so the knob would do nothing).

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        if self.weighted_positives and self.loss is NeighbourLoss.KL:
            raise ValueError(
                "weighted_positives applies to loss info_nce only; teacher-KL "
                "weighs every pair by the teacher"
            )

    @property
    def derived(self) -> bool:
        """See PositiveSourceSpec: False.

        Example:
            >>> TeacherNeighbourPositivesSpec("ppmi").derived
            False
        """
        return False

    def objective(self) -> PairObjective[Any]:
        """See PositiveSourceSpec: TeacherKlObjective for KL, else
        InfoNceObjective.

        Example:
            >>> TeacherNeighbourPositivesSpec("ppmi", NeighbourLoss.KL).objective().needs_targets
            True
        """
        if self.loss is NeighbourLoss.KL:
            return TeacherKlObjective()
        return InfoNceObjective()

    def task_chain(self, dojo: str, context: DojoBuildContext) -> tuple[ChunkMod, ...]:
        """See PositiveSourceSpec: ().

        Example:
            >>> TeacherNeighbourPositivesSpec("ppmi").task_chain("teacher.mtg", context)
            ()
        """
        return ()

    def source_of(
        self, game: GameId, per_group: int, context: DojoBuildContext
    ) -> PositiveSource:
        """See PositiveSourceSpec: the run teacher's views for game, their
        neighbour tables through the context's TableStore (entry
        neighbours.<teacher>.<game>.k<k>[.covered]), the source over them.

        Example:
            >>> TeacherNeighbourPositivesSpec("ppmi").source_of(GameId.MTG, 2, context).layout
            <PositiveLayout.STAR: 'star'>
        """
        # The teacher's views (ValueError: no teachers, unknown name or game)
        teachers = _require_teachers(context).teachers_of(self.teacher, game)

        # The tables, stamped and stored
        card_snapshot = context.card_snapshots[game]
        covered_only = self.loss is NeighbourLoss.KL
        declaration = _neighbour_declaration(per_group, covered_only)
        stamp = neighbour_stamp_of(
            teachers, card_snapshot, context.holdout, declaration
        )
        tables = context.table_store.tables_for(
            _neighbour_entry_name(self.teacher, game, per_group, covered_only),
            stamp,
            NeighbourTables,
            lambda: neighbour_tables_of(
                teachers, card_snapshot, context.holdout, per_group - 1, covered_only
            ),
        )
        return TeacherNeighbourPositives(
            game,
            tables,
            card_snapshot.card_count,
            per_group,
            context.tables.device,
            weighted_draw=self.weighted_draw,
            weighted_positives=self.weighted_positives,
        )


@dataclass(frozen=True)
class MisfitPositivesSpec:
    """Satisfies PositiveSourceSpec: self pairs over the game's own-tier
    cards that no other dojo covers; the task chain is the chunk_mods
    chain named variants. Derived."""

    variants: str

    @property
    def derived(self) -> bool:
        """See PositiveSourceSpec: True.

        Example:
            >>> MisfitPositivesSpec("jittered").derived
            True
        """
        return True

    def objective(self) -> PairObjective[Any]:
        """See PositiveSourceSpec: InfoNceObjective.

        Example:
            >>> MisfitPositivesSpec("jittered").objective().needs_targets
            False
        """
        return InfoNceObjective()

    def task_chain(self, dojo: str, context: DojoBuildContext) -> tuple[ChunkMod, ...]:
        """See PositiveSourceSpec: as SelfPairPositivesSpec's (refused when
        no mod draws randomly).

        Example:
            >>> MisfitPositivesSpec("jittered").task_chain("misfits.mtg", context)
            (mask, dropout)
        """
        return _variant_chain(dojo, self.variants, context)

    def source_of(
        self, game: GameId, per_group: int, context: DojoBuildContext
    ) -> PositiveSource:
        """See PositiveSourceSpec: SelfPairPositives excluding the
        context's covered rows of game.

        Example:
            >>> source = MisfitPositivesSpec("jittered").source_of(GameId.MTG, 2, context)
            >>> source.example_count(Split.TRAIN)
            19611
        """
        if context.covered_rows is None:
            raise ValueError("misfits are derived: built only with covered_rows")
        card_snapshot = context.card_snapshots[game]
        excluded = context.covered_rows.get(game) or {
            split: np.zeros(card_snapshot.card_count, dtype=bool) for split in Split
        }
        return SelfPairPositives(
            card_snapshot,
            context.holdout,
            per_group,
            context.tables.device,
            excluded,
        )


@dataclass(frozen=True)
class ContrastiveDojoSpec:
    """Satisfies ResidentDojoSpec: one contrastive dojo (kind
    <source>.single_card) on one game."""

    name: str
    game: GameId
    augmentation: str | None
    head_reset: HeadResetPolicy
    positives: PositiveSourceSpec
    temperature: float = DEFAULT_TEMPERATURE
    per_group: int = DEFAULT_PER_GROUP

    def __post_init__(self) -> None:
        """Refuse a temperature that is not > 0 and finite, per_group < 2,
        and any head reset policy but NeverReset (no head).

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the dojo and the bad knob.
        """
        try:
            require_temperature(self.temperature)
        except ValueError as error:
            raise ValueError(f"dojo {self.name!r}: {error}") from error
        if self.per_group < 2:
            raise ValueError(
                f"dojo {self.name!r}: per_group must be >= 2 (a group of one card "
                f"has no positive pair), got {self.per_group}"
            )
        if not isinstance(self.head_reset, NeverReset):
            raise ValueError(
                f"dojo {self.name!r}: a contrastive dojo has no head, so its "
                "head_reset must be never"
            )

    @property
    def games(self) -> frozenset[GameId]:
        """See ResidentDojoSpec: {game}.

        Example:
            >>> spec.games
            frozenset({<GameId.MTG: 'mtg'>})
        """
        return frozenset({self.game})

    @property
    def derived(self) -> bool:
        """See ResidentDojoSpec: the positive source's (misfits).

        Example:
            >>> spec.derived
            False
        """
        return self.positives.derived

    def built(self, context: DojoBuildContext) -> ResidentDojo[Any]:
        """See ResidentDojoSpec.

        Example:
            >>> spec.built(context).deck_sources()
            frozenset({DeckSourceId(game=<GameId.MTG: 'mtg'>, box='main')})
        """
        # The chains first: a bad chain fails before any data is read
        task = self.positives.task_chain(self.name, context)
        chains = context.chain_pair(self.name, task, self.augmentation)

        # The source, and the style over the game's X with its layout
        source = self.positives.source_of(self.game, self.per_group, context)
        style = SingleCardStyle(
            context.tables.chunks_of(self.game),
            source.layout,
            self.positives.objective(),
        )
        return ContrastiveDojo(
            self.name, context.holdout, source, style, chains, self.temperature
        )


def _require_teachers(context: DojoBuildContext) -> TeacherShelf:
    """The context's teachers.

    Private helper - single caller is TeacherNeighbourPositivesSpec.source_of.
    Inputs: context. Output: TeacherShelf.
    Side effects: none.
    Exceptions: ValueError when the run has no teachers: section.
    """
    if context.teachers is None:
        raise ValueError("teacher neighbour dojos need the config's teachers: section")
    return context.teachers


def _neighbour_declaration(per_group: int, covered_only: bool) -> str:
    """The neighbour tables' build settings as canonical JSON (the stamp's
    declaration).

    Private helper - single caller is TeacherNeighbourPositivesSpec.source_of.
    Inputs: per_group (k), covered_only. Output: str. Side effects: none.
    Exceptions: none.
    """
    return json.dumps(
        {"min_neighbours": per_group - 1, "covered_only": covered_only},
        sort_keys=True,
    )


def _neighbour_entry_name(
    teacher: str, game: GameId, per_group: int, covered_only: bool
) -> str:
    """The TableStore entry: neighbours.<teacher>.<game>.k<k>[.covered],
    so dojos with the same tables share one entry.

    Private helper - single caller is TeacherNeighbourPositivesSpec.source_of.
    Inputs: teacher, game, per_group, covered_only. Output: str.
    Side effects: none. Exceptions: none.
    """
    result = f"neighbours.{teacher}.{game.value}.k{per_group}"
    if covered_only:
        result += ".covered"
    return result


def _staple_entry_name(source: DeckSourceId) -> str:
    """The TableStore entry of a deck source's staple frequencies:
    staples.<game>.<box> (one per source; the threshold is applied
    after loading).

    Private helper - single caller is DeckPositivesSpec.source_of.
    Inputs: source. Output: str. Side effects: none. Exceptions: none.
    """
    return f"staples.{source.game.value}.{source.box}"


def _variant_chain(
    dojo: str, variants: str, context: DojoBuildContext
) -> tuple[ChunkMod, ...]:
    """The named variants chain, refused when no mod in it draws randomly
    (identical copies teach nothing).

    Private helper - callers are SelfPairPositivesSpec.task_chain and
    MisfitPositivesSpec.task_chain.
    Inputs: dojo (its name, for errors), variants (a chains name),
    context. Output: tuple of ChunkMod. Side effects: none.
    Exceptions: ValueError naming the dojo and the chain.
    """
    result = context.named_chain(dojo, variants)
    if not any(mod.draws_randomly for mod in result):
        raise ValueError(
            f"dojo {dojo!r}: variant chain {variants!r} draws nothing random, so "
            "every copy of a card would be identical"
        )
    return result
