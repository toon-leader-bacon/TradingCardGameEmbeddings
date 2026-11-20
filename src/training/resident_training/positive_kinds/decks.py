"""The decks kind: real decks as cliques, InfoNCE."""

from dataclasses import dataclass

import numpy as np

from src.schema.splits import Split
from src.teacher.teacher_settings import TeacherViews
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.resident_training.batch_source import BatchSource
from src.training.resident_training.card_inputs import CardInputs
from src.training.resident_training.card_rows import CardRows
from src.training.resident_training.losses import InfoNceLoss
from src.training.resident_training.positive_groups import (
    DeckGroups,
    build_deck_groups,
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
from src.training.resident_training.sampling import DeckSampler

# The kind's config name
NAME = "decks"


@dataclass(frozen=True)
class DeckPositives(DataKind):
    """Real decks (cliques), InfoNCE. No settings in v1."""

    @property
    def name(self) -> str:
        """See _PositiveKindBase: "decks". Inputs: none. Output: str.
        Side effects: none. Exceptions: none."""
        return NAME

    @property
    def teacher(self) -> TeacherViews | None:
        """See _PositiveKindBase: None. Inputs: none. Output: None.
        Side effects: none. Exceptions: none."""
        return None

    def structures_for(
        self, source: SourceSpec, rows: CardRows, context: KindBuildContext
    ) -> "DeckStructures":
        """See DataKind: TRAIN and TEST DeckGroups at min_members = k, from
        source.deck_box_path's snapshot and the run's deck split.

        Side effects: opens the deck snapshot and split index (shelf).
        Exceptions: as build_deck_groups and the shelf.

        Example:
            >>> DeckPositives().structures_for(source, rows, context).train.group_count
            41200
        """
        snapshot = context.shelf.deck_snapshot(source.game, source.deck_box_path)
        split_index = context.shelf.deck_split_index(snapshot, context.holdout)
        k = context.sampler.cards_per_group
        train, test = (
            build_deck_groups(snapshot, split_index, rows, split, min_members=k)
            for split in SOURCE_SPLITS
        )
        return DeckStructures(source, train, test)


def parse_deck_positives(
    section: ConfigSection, context: KindParseContext
) -> DeckPositives:
    """The decks kind's parser: no settings in v1 (an empty mapping may be
    written).

    Inputs: section (`positives.decks`, possibly empty), context (unused).
    Output: DeckPositives().
    Side effects: none.
    Exceptions: ValueError for any key (reject_unread_keys).

    Example:
        >>> parse_deck_positives(ConfigSection({}, "config.positives.decks"), context)
        DeckPositives()
    """
    section.reject_unread_keys()
    return DeckPositives()


@dataclass(frozen=True, eq=False)
class DeckStructures:
    """Satisfies DataKindStructures: a deck source's TRAIN and TEST
    DeckGroups, on the CPU, possibly empty.

    source: its positives is a DeckPositives. train, test: at k.
    """

    source: SourceSpec
    train: DeckGroups
    test: DeckGroups

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless source.positives is DeckPositives
            and train/test are the TRAIN/TEST splits."""
        if not isinstance(self.source.positives, DeckPositives):
            raise ValueError(f"{self.source.name}: not a deck source")
        require_source_splits(self.source, self.train, self.test)

    def covered_rows(self, split: Split) -> np.ndarray:
        """See DataKindStructures: the split's deck members.

        Example:
            >>> item.covered_rows(Split.TRAIN).sum()
            21480
        """
        groups = structures_of_split(self.train, self.test, split)
        result = np.zeros(groups.rows.count, dtype=bool)
        result[groups.decks.members.cpu().numpy()] = True
        return result

    def batch_source_on(
        self, inputs: CardInputs, context: KindBuildContext
    ) -> BatchSource:
        """See SourceStructures: DeckSampler and InfoNceLoss(temperature).

        Example:
            >>> item.batch_source_on(inputs, context).name
            'mtg.decks'
        """
        return group_source_on(
            self.source,
            self.train,
            self.test,
            inputs,
            DeckSampler(context.sampler),
            InfoNceLoss(context.temperature),
        )
