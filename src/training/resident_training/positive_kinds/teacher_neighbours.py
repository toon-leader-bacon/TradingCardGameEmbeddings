"""The teacher-neighbours kind: teacher neighbours as stars, InfoNCE or
KL.

teachers_for is called from here, so tests that fake the teacher build
monkeypatch this module's teachers_for."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from src.schema.game_id import GameId
from src.schema.splits import Split
from src.teacher.teacher_cache import Teacher
from src.teacher.teacher_checks import require_split_teachers, require_teacher_matches
from src.teacher.teacher_settings import TeacherViews
from src.training.common.config_parsing.config_section import (
    ConfigSection,
    construct_at,
)
from src.training.common.teacher_assembly import teachers_for
from src.training.resident_training.batch_source import BatchSource
from src.training.resident_training.card_inputs import CardInputs
from src.training.resident_training.card_rows import CardRows
from src.training.resident_training.losses import (
    BatchLoss,
    InfoNceLoss,
    TeacherKlLoss,
)
from src.training.resident_training.positive_groups import (
    NeighbourLists,
    build_neighbour_lists,
)
from src.training.resident_training.positive_kinds.positive_kind import (
    SOURCE_SPLITS,
    DataKind,
    KindBuildContext,
    KindParseContext,
    SourceSpec,
    group_source_on,
    require_source_splits,
    structures_of_split,
)
from src.training.resident_training.sampling import NeighbourSampler
from src.training.resident_training.target_table import (
    TargetTables,
    build_target_table,
)

# The kind's config name
NAME = "teacher_neighbours"


class LossKind(StrEnum):
    """The loss a teacher-neighbour source trains with."""

    INFO_NCE = "info_nce"
    TEACHER_KL = "teacher_kl"


@dataclass(frozen=True)
class NeighbourPositives(DataKind):
    """Teacher neighbours (stars).

    views: the run's teacher views (exposed as `teacher`; never a field
        named teacher, see _PositiveKindBase).
    loss: INFO_NCE or TEACHER_KL (KL builds covered-only lists).
    weighted_neighbours: draw neighbours in proportion to the cosines.
    """

    views: TeacherViews
    loss: LossKind = LossKind.INFO_NCE
    weighted_neighbours: bool = False

    @property
    def name(self) -> str:
        """See _PositiveKindBase: "teacher_neighbours". Inputs: none.
        Output: str. Side effects: none. Exceptions: none."""
        return NAME

    @property
    def teacher(self) -> TeacherViews | None:
        """See _PositiveKindBase: views. Inputs: none. Output: TeacherViews.
        Side effects: none. Exceptions: none."""
        return self.views

    def require_game(self, game: GameId, where: str) -> None:
        """See _PositiveKindBase: refuse a game the teacher lacks.

        Inputs: game, where. Output: none. Side effects: none.
        Exceptions: ValueError f"{where}: teacher.games lacks {game.value}".

        Example:
            >>> positives.require_game(GameId.YUGIOH, "config.sources.0")
            ValueError: config.sources.0: teacher.games lacks yugioh
        """
        if game not in self.views.games:
            raise ValueError(f"{where}: teacher.games lacks {game.value}")

    def structures_for(
        self, source: SourceSpec, rows: CardRows, context: KindBuildContext
    ) -> "NeighbourStructures":
        """See DataKind: load and check the teachers (teachers_for with
        source.deck_box_path; require_split_teachers, require_teacher_matches
        against rows' snapshot and the holdout), then TRAIN and TEST
        NeighbourLists at min_neighbours = k - 1, covered-only with
        TargetTables under TEACHER_KL.

        Side effects: loads or builds the teachers (teachers_for).
        Exceptions: ValueError from the teacher checks or the builders.

        Example:
            >>> positives.structures_for(source, rows, context).targets is None
            True
        """
        teachers = teachers_for(
            source.game,
            context.shelf,
            context.holdout,
            self.views,
            source.deck_box_path,
        )

        # The teachers must be this game's, from these cards, under this holdout
        construct_at(
            source.name,
            lambda: _require_matching_teachers(teachers, source, rows, context),
        )

        # Stars of k cards; KL keeps only covered rows and builds their targets
        kl = self.loss is LossKind.TEACHER_KL
        train, test = (
            build_neighbour_lists(
                teachers[split],
                rows,
                split,
                min_neighbours=context.sampler.cards_per_group - 1,
                require_covered=kl,
            )
            for split in SOURCE_SPLITS
        )
        targets: TargetTables | None = None
        if kl:
            targets = {
                split: build_target_table(teachers[split], rows, split)
                for split in SOURCE_SPLITS
            }
        return NeighbourStructures(source, self, train, test, targets)


def parse_neighbour_positives(
    section: ConfigSection, context: KindParseContext
) -> NeighbourPositives:
    """The teacher-neighbours kind's parser: loss (default info_nce) and
    weighted_neighbours (default false), with the run's teacher.

    Inputs: section (`positives.teacher_neighbours`, possibly empty),
        context (its teacher must be set).
    Output: NeighbourPositives.
    Side effects: none.
    Exceptions: ValueError f"{section.where} needs a teacher: section"
        without context.teacher; a bad loss name; an unknown key.

    Example:
        >>> parse_neighbour_positives(section, context).loss
        <LossKind.INFO_NCE: 'info_nce'>
    """
    # Validate: the kind is nothing without a teacher
    teacher = context.teacher
    if teacher is None:
        raise ValueError(f"{section.where} needs a teacher: section")

    # The settings, defaulted
    loss = section.optional_choice("loss", LossKind, LossKind.INFO_NCE)
    weighted = section.optional("weighted_neighbours", bool, False)
    section.reject_unread_keys()
    return construct_at(
        section.where, lambda: NeighbourPositives(teacher, loss, weighted)
    )


@dataclass(frozen=True, eq=False)
class NeighbourStructures:
    """Satisfies DataKindStructures: a teacher-neighbour source's
    structures, on the CPU, possibly empty.

    source: the SourceSpec. positives: its NeighbourPositives (narrowed
        once, by the kind that built these).
    train, test: the split's NeighbourLists at min_neighbours = k - 1,
        covered-only when positives.loss is TEACHER_KL.
    targets: TRAIN and TEST TargetTables for TEACHER_KL, else None.
    """

    source: SourceSpec
    positives: NeighbourPositives
    train: NeighbourLists
    test: NeighbourLists
    targets: TargetTables | None

    def __post_init__(self) -> None:
        """The kind's invariants, on the CPU, before any X is built.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless positives is source.positives,
            train/test are the TRAIN/TEST splits, and: under TEACHER_KL
            both lists are covered_only and targets holds TRAIN and TEST;
            under INFO_NCE targets is None.
        """
        source, positives = self.source, self.positives
        if positives is not source.positives:
            raise ValueError(f"{source.name}: positives must be the source's own")
        require_source_splits(source, self.train, self.test)
        if positives.loss is LossKind.INFO_NCE:
            if self.targets is not None:
                raise ValueError(f"{source.name}: InfoNCE takes no target tables")
            return
        # TEACHER_KL: every anchor and neighbour has a target vector
        uncovered = [
            lists.split.value
            for lists in (self.train, self.test)
            if not lists.covered_only
        ]
        if uncovered:
            raise ValueError(
                f"{source.name}: teacher_kl needs covered-only neighbour lists; "
                f"{uncovered} are not"
            )
        if self.targets is None or not all(
            split in self.targets for split in SOURCE_SPLITS
        ):
            raise ValueError(
                f"{source.name}: teacher_kl needs TRAIN and TEST target tables"
            )

    def covered_rows(self, split: Split) -> np.ndarray:
        """See DataKindStructures: the split's anchors and their neighbours.

        Example:
            >>> item.covered_rows(Split.TRAIN).sum()
            8120
        """
        lists = structures_of_split(self.train, self.test, split)
        result = np.zeros(lists.rows.count, dtype=bool)
        result[lists.anchors.cpu().numpy()] = True
        result[lists.neighbours.members.cpu().numpy()] = True
        return result

    def batch_source_on(
        self, inputs: CardInputs, context: KindBuildContext
    ) -> BatchSource:
        """See SourceStructures: NeighbourSampler(sampler,
        weighted_neighbours) and InfoNceLoss or TeacherKlLoss over the
        targets moved to the device.

        Example:
            >>> item.batch_source_on(inputs, context).name
            'mtg.teacher_neighbours'
        """
        sampler = NeighbourSampler(context.sampler, self.positives.weighted_neighbours)
        return group_source_on(
            self.source,
            self.train,
            self.test,
            inputs,
            sampler,
            self._batch_loss(inputs, context.temperature),
        )

    def _batch_loss(self, inputs: CardInputs, temperature: float) -> BatchLoss:
        """Private helper - single consumer is batch_source_on: InfoNceLoss,
        or TeacherKlLoss over the targets on inputs' device and the game's
        rows (__post_init__ already checked the pairing).

        Inputs: inputs, temperature. Output: BatchLoss.
        Side effects: copies the targets to the device. Exceptions: as
            TeacherKlLoss.
        """
        match self.positives.loss:
            case LossKind.INFO_NCE:
                return InfoNceLoss(temperature)
            case LossKind.TEACHER_KL:
                # Both tables are guaranteed; TeacherKlLoss checks them
                # again against the game's rows
                device = inputs.features.device
                targets = {
                    split: table.moved_to(device)
                    for split, table in (self.targets or {}).items()
                }
                return TeacherKlLoss(temperature, targets, inputs.rows)


def _require_matching_teachers(
    teachers: Mapping[Split, Teacher],
    source: SourceSpec,
    rows: CardRows,
    context: KindBuildContext,
) -> None:
    """Private helper - single consumer is NeighbourPositives.structures_for:
    require_split_teachers, then require_teacher_matches per split against
    rows' snapshot stamp and the holdout.

    Inputs: teachers (Split -> Teacher), source, rows, context.
    Output: none. Side effects: none.
    Exceptions: ValueError from the teacher checks.
    """
    require_split_teachers(teachers)
    for split in SOURCE_SPLITS:
        require_teacher_matches(
            teachers[split], source.game, rows.snapshot_stamp, context.holdout
        )
