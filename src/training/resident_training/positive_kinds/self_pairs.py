"""The self-pair kinds, one implementation under two names:

- self_pairs: every card of the split's own tier is a group of one card,
  its k batch rows that card under k distinct variant slots; copies are
  positives, every other card in the batch a negative (instance
  discrimination).
- misfits: the same, over the tier's cards that none of the game's DATA
  sources can put in a batch (the cards that would otherwise clump).

Both are DerivedKinds: assembly builds them after every DataKind source,
with the game's coverage."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from src.schema.splits import Split
from src.teacher.teacher_settings import TeacherViews
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.resident_training.batch_source import BatchSource
from src.training.resident_training.card_inputs import CardInputs
from src.training.resident_training.card_rows import CardRows
from src.training.resident_training.losses import InfoNceLoss
from src.training.resident_training.positive_groups import (
    SingleCardGroups,
    build_single_card_groups,
)
from src.training.resident_training.positive_kinds.positive_kind import (
    SOURCE_SPLITS,
    DerivedKind,
    GameCoverage,
    KindBuildContext,
    KindParseContext,
    SourceSpec,
    group_source_on,
    require_source_splits,
)
from src.training.resident_training.sampling import (
    SelfPairSampler,
    require_self_pair_slots,
)


class SelfPairSelection(StrEnum):
    """Which cards a self-pair kind turns into groups; each value is that
    kind's config name."""

    SELF_PAIRS = "self_pairs"  # every card of the split's tier
    MISFITS = "misfits"  # ... that no DATA source of the game covers


@dataclass(frozen=True)
class SelfPairPositives(DerivedKind):
    """A self-pair kind. selection: which cards (and so the kind's name)."""

    selection: SelfPairSelection

    @property
    def name(self) -> str:
        """See _PositiveKindBase: selection.value. Inputs: none. Output: str.
        Side effects: none. Exceptions: none."""
        return self.selection.value

    @property
    def teacher(self) -> TeacherViews | None:
        """See _PositiveKindBase: None. Inputs: none. Output: None.
        Side effects: none. Exceptions: none."""
        return None

    def structures_for(
        self,
        source: SourceSpec,
        rows: CardRows,
        context: KindBuildContext,
        coverage: GameCoverage,
    ) -> "SelfPairStructures":
        """See DerivedKind: per split, the selected cards as single-card
        groups.

        Side effects: none.
        Exceptions: ValueError from build_single_card_groups.

        Example:
            >>> SelfPairPositives(SelfPairSelection.MISFITS).structures_for(
            ...     source, rows, context, coverage).train.group_count
            450
        """
        train, test = (
            build_single_card_groups(rows, split, self._selected(rows, split, coverage))
            for split in SOURCE_SPLITS
        )
        return SelfPairStructures(source, train, test)

    def _selected(
        self, rows: CardRows, split: Split, coverage: GameCoverage
    ) -> np.ndarray:
        """Private helper - single consumer is structures_for: the split's
        tier rows (rows.anchored[split], the neighbour anchors' rule), less
        the covered ones for MISFITS.

        Inputs: rows, split (TRAIN or TEST), coverage.
        Output: bool [rows.count] (a new array). Side effects: none.
        Exceptions: none.
        """
        anchored = rows.anchored[split]
        match self.selection:
            case SelfPairSelection.SELF_PAIRS:
                return anchored.copy()
            case SelfPairSelection.MISFITS:
                return anchored & ~coverage.covered(split)


def self_pair_parser_of(
    selection: SelfPairSelection,
) -> Callable[[ConfigSection, KindParseContext], SelfPairPositives]:
    """The registry's parser for one self-pair name: no settings in v1 (an
    empty mapping may be written), and the run's variants must give k
    distinct slots (require_self_pair_slots on context.variants.weights(),
    so a bad run is refused before any X build).

    Inputs: selection (the name's).
    Output: a KindParser that returns SelfPairPositives(selection); it raises
        ValueError (located at its section) for any key or too few slots.
    Side effects: none. Exceptions: none here.

    Example:
        >>> self_pair_parser_of(SelfPairSelection.MISFITS)(section, context).name
        'misfits'
    """

    def parse(section: ConfigSection, context: KindParseContext) -> SelfPairPositives:
        """The parser for selection (see self_pair_parser_of)."""
        # No settings; the run's variants must give one slot per copy
        section.reject_unread_keys()
        require_self_pair_slots(
            context.variants.weights(), context.sampler.cards_per_group, section.where
        )
        return SelfPairPositives(selection)

    return parse


@dataclass(frozen=True, eq=False)
class SelfPairStructures:
    """Satisfies SourceStructures: a self-pair source's TRAIN and TEST
    SingleCardGroups, on the CPU, possibly empty."""

    source: SourceSpec
    train: SingleCardGroups
    test: SingleCardGroups

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless source.positives is a
            SelfPairPositives and train/test are the TRAIN/TEST splits."""
        if not isinstance(self.source.positives, SelfPairPositives):
            raise ValueError(f"{self.source.name}: not a self-pair source")
        require_source_splits(self.source, self.train, self.test)

    def batch_source_on(
        self, inputs: CardInputs, context: KindBuildContext
    ) -> BatchSource:
        """See SourceStructures: SelfPairSampler and InfoNceLoss.

        Example:
            >>> item.batch_source_on(inputs, context).name
            'dominion.misfits'
        """
        return group_source_on(
            self.source,
            self.train,
            self.test,
            inputs,
            SelfPairSampler(context.sampler),
            InfoNceLoss(context.temperature),
        )
