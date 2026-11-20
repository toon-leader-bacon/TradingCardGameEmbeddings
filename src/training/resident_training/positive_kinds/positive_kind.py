"""The positive-kind plug-in contract.

A **kind** (decks, teacher neighbours, ...) is one parsed settings object
that also knows how to build its structures and its batch source. Config
and assembly loop over kinds and match only on the two stages, never on a
kind:

- DataKind: builds from external data (deck boxes, teachers). Its
  structures report which rows they can put in a batch (covered_rows).
- DerivedKind: built after every DataKind source, from the game's rows and
  the game's coverage (the union of its DATA sources' covered rows). Its
  structures never count toward coverage.

This module imports neither resident_config nor assembly (both import
it). A new kind is one module under positive_kinds/ plus one registry
line.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

import numpy as np

from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.teacher.teacher_settings import TeacherViews
from src.training.common.card_shelf import CardShelf
from src.training.common.config_parsing.config_section import construct_at
from src.training.resident_training.batch_source import BatchSource, GroupSource
from src.training.resident_training.card_inputs import CardInputs
from src.training.resident_training.card_rows import CardRows
from src.training.resident_training.game_tensors import GameTensors, SplitPositives
from src.training.resident_training.losses import BatchLoss
from src.training.resident_training.positive_groups import P, PositiveStructures
from src.training.resident_training.sampling import Sampler, SamplerSpec
from src.training.resident_training.variants.variant_factory import VariantSpec

# The splits every source builds: TRAIN to train, TEST to score
SOURCE_SPLITS = (Split.TRAIN, Split.TEST)


@dataclass(frozen=True, eq=False)
class KindParseContext:
    """What a kind's settings parser may read besides its own section.

    holdout: the run's. teacher: the parsed `teacher:` block, or None.
    variants: `inputs:` (V, slot weights). sampler: `sampler:` (G, k).
    """

    holdout: HoldoutSpec
    teacher: TeacherViews | None
    variants: VariantSpec
    sampler: SamplerSpec


@dataclass(frozen=True, eq=False)
class KindBuildContext:
    """What a kind's builders read (built by assembly from its
    AssemblyContext; the config itself stays out of reach).

    shelf: the run's opener of game data. holdout: the run's.
    sampler: G and k. temperature: tau for every loss.
    """

    shelf: CardShelf
    holdout: HoldoutSpec
    sampler: SamplerSpec
    temperature: float


@dataclass(frozen=True)
class SourceSpec:
    """One diet entry.

    game, positives (the kind: its shared settings object), weight
    (>= 0), deck_box_path (from `games:`, or the game's default).
    """

    game: GameId
    positives: "PositiveKind"
    weight: float
    deck_box_path: Path

    @property
    def name(self) -> str:
        """ "<game>.<kind>". Inputs: none. Output: str. Side effects: none.
        Exceptions: none.

        Example:
            >>> source.name
            'mtg.teacher_neighbours'
        """
        return f"{self.game.value}.{self.positives.name}"


@dataclass(frozen=True, eq=False)
class GameCoverage:
    """Which of one game's rows its DATA sources can put in a batch.

    rows: the game's row space.
    by_split: TRAIN and TEST, read-only bool [rows.count] arrays (owned
        copies, frozen at construction).
    """

    rows: CardRows
    by_split: Mapping[Split, np.ndarray]

    def __post_init__(self) -> None:
        """Freeze the masks once (copies, write-protected), as CardRows does.

        Inputs: none. Output: none.
        Side effects: replaces by_split with frozen copies (via
            object.__setattr__); the caller's arrays are untouched.
        Exceptions: ValueError unless by_split holds exactly TRAIN and TEST,
            each bool [rows.count].
        """
        if set(self.by_split) != set(SOURCE_SPLITS):
            raise ValueError(
                f"coverage must hold TRAIN and TEST, got {sorted(self.by_split)}"
            )
        frozen: dict[Split, np.ndarray] = {}
        for split, mask in self.by_split.items():
            if mask.dtype != np.bool_ or mask.shape != (self.rows.count,):
                raise ValueError(
                    f"{split} coverage must be bool [{self.rows.count}], got "
                    f"{mask.dtype} {mask.shape}"
                )
            owned = np.array(mask, dtype=bool, copy=True)
            owned.flags.writeable = False
            frozen[split] = owned
        object.__setattr__(self, "by_split", MappingProxyType(frozen))

    def covered(self, split: Split) -> np.ndarray:
        """by_split[split]. Inputs: split (TRAIN or TEST).
        Output: read-only bool [rows.count]. Side effects: none.
        Exceptions: ValueError for another split (as
            GameTensors.positives_for).

        Example:
            >>> coverage.covered(Split.TRAIN).sum()
            27104
        """
        if split not in self.by_split:
            raise ValueError(f"coverage is kept for TRAIN and TEST, not {split}")
        return self.by_split[split]


class SourceStructures(Protocol):
    """One source's TRAIN and TEST structures, on the CPU, possibly empty
    (so --check can report them before anything is refused)."""

    @property
    def source(self) -> SourceSpec:
        """The source. Inputs: none. Output: SourceSpec.
        Side effects: none. Exceptions: none."""
        ...

    @property
    def train(self) -> PositiveStructures:
        """TRAIN structures. Inputs: none. Output: PositiveStructures.
        Side effects: none. Exceptions: none."""
        ...

    @property
    def test(self) -> PositiveStructures:
        """TEST structures. Inputs: none. Output: PositiveStructures.
        Side effects: none. Exceptions: none."""
        ...

    def batch_source_on(
        self, inputs: CardInputs, context: KindBuildContext
    ) -> BatchSource:
        """The trainer's source: structures moved to inputs' device, with
        the kind's sampler and loss.

        Inputs: inputs (the game's X), context.
        Output: BatchSource (a GroupSource).
        Side effects: copies the structures (and any targets) to
            inputs.features.device.
        Exceptions: ValueError from SplitPositives, GameTensors and
            GroupSource (named with the source).
        """
        ...


class DataKindStructures(SourceStructures, Protocol):
    """A DATA kind's structures: they also say which rows they cover."""

    def covered_rows(self, split: Split) -> np.ndarray:
        """Rows any of split's groups holds (a star's anchor included).

        Inputs: split (TRAIN or TEST).
        Output: bool [rows.count] (a new array). Side effects: none.
        Exceptions: none.
        """
        ...


class _PositiveKindBase(ABC):
    """What every kind says about itself. `teacher` must never be a
    dataclass field of a subclass: a dataclass would take this property as
    the field's default and fail on construction."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The kind's registry key (source names are <game>.<name>).
        Inputs: none. Output: str. Side effects: none. Exceptions: none."""

    @property
    @abstractmethod
    def teacher(self) -> TeacherViews | None:
        """The teacher views this kind reads, or None.
        Inputs: none. Output: TeacherViews or None. Side effects: none.
        Exceptions: none."""

    def require_game(self, game: GameId, where: str) -> None:
        """Refuse a game this kind cannot train (default: accept any).

        Inputs: game, where (the source entry's location).
        Output: none. Side effects: none.
        Exceptions: ValueError naming where (overrides only).

        Example:
            >>> DeckPositives().require_game(GameId.MTG, "config.sources.0")
        """
        return None


class DataKind(_PositiveKindBase):
    """A kind built from external data, before any DerivedKind."""

    @abstractmethod
    def structures_for(
        self, source: SourceSpec, rows: CardRows, context: KindBuildContext
    ) -> DataKindStructures:
        """source's TRAIN and TEST structures, on the CPU, possibly empty.

        Inputs: source (whose positives is self), rows (source.game's),
            context.
        Output: DataKindStructures.
        Side effects: opens the kind's data through context.shelf.
        Exceptions: ValueError from the kind's checks and builders.
        """


class DerivedKind(_PositiveKindBase):
    """A kind built from the game's rows and coverage, after every
    DataKind; its structures never count toward coverage."""

    @abstractmethod
    def structures_for(
        self,
        source: SourceSpec,
        rows: CardRows,
        context: KindBuildContext,
        coverage: GameCoverage,
    ) -> SourceStructures:
        """As DataKind.structures_for, given source.game's coverage.

        Inputs: source, rows, context, coverage (built against rows).
        Output: SourceStructures. Side effects: none beyond the kind's.
        Exceptions: ValueError from the kind's checks and builders.
        """


# Every kind is exactly one of the two stages
PositiveKind = DataKind | DerivedKind


def coverage_of(
    rows: CardRows, structures: Sequence[DataKindStructures]
) -> GameCoverage:
    """One game's coverage: per split, the union of every structure's
    covered_rows (all False when structures is empty).

    Inputs: rows (the game's), structures (that game's DATA sources').
    Output: GameCoverage.
    Side effects: none.
    Exceptions: ValueError if a structure was built against other rows
        (rows.require_same_rows).

    Example:
        >>> coverage_of(rows, [decks_item, neighbours_item]).covered(Split.TRAIN).sum()
        27104
    """
    result: dict[Split, np.ndarray] = {
        split: np.zeros(rows.count, dtype=bool) for split in SOURCE_SPLITS
    }

    # Validate: every structure, both splits, shares the game's row space
    for item in structures:
        for split_structures in (item.train, item.test):
            rows.require_same_rows(
                split_structures.rows, f"{item.source.name}'s structures"
            )

    # Union each split's covered rows
    for item in structures:
        for split in SOURCE_SPLITS:
            result[split] |= item.covered_rows(split)
    return GameCoverage(rows, result)


def group_source_on(
    source: SourceSpec,
    train: P,
    test: P,
    inputs: CardInputs,
    sampler: Sampler[P],
    batch_loss: BatchLoss,
) -> GroupSource[P]:
    """The batch source every kind builds (shared by the kinds'
    batch_source_on): SplitPositives(train, test) under the source's name,
    moved to X's device, then GroupSource(name, weight, GameTensors(inputs,
    positives), sampler, batch_loss).

    Inputs: source, train and test (one kind's CPU structures), inputs
        (the game's X), sampler (for that kind), batch_loss.
    Output: GroupSource[P].
    Side effects: copies the structures to inputs.features.device.
    Exceptions: ValueError "<source>: ..." from SplitPositives, and the
        GameTensors and GroupSource checks.

    Example:
        >>> group_source_on(source, train, test, inputs, DeckSampler(spec), InfoNceLoss(0.07)).name
        'mtg.decks'
    """
    positives = construct_at(source.name, lambda: SplitPositives(train, test))
    return GroupSource(
        name=source.name,
        weight=source.weight,
        tensors=GameTensors(inputs, positives.moved_to(inputs.features.device)),
        sampler=sampler,
        batch_loss=batch_loss,
    )


def structures_of_split(train: P, test: P, split: Split) -> P:
    """A kind's structures for split: train for TRAIN, test for TEST.

    Inputs: train, test (one source's), split.
    Output: P. Side effects: none.
    Exceptions: ValueError for another split (as
        GameTensors.positives_for).

    Example:
        >>> structures_of_split(item.train, item.test, Split.TEST).split
        <Split.TEST: 'test'>
    """
    if split is Split.TRAIN:
        return train
    if split is Split.TEST:
        return test
    raise ValueError(f"a source holds TRAIN and TEST structures, not {split}")


def require_source_splits(
    source: SourceSpec, train: PositiveStructures, test: PositiveStructures
) -> None:
    """A kind's structures check: train is TRAIN, test is TEST.

    Inputs: source (for the message), train, test. Output: none.
    Side effects: none.
    Exceptions: ValueError "<source>: want TRAIN and TEST structures, ...".

    Example:
        >>> require_source_splits(source, groups_train, groups_test)
    """
    if train.split is not Split.TRAIN or test.split is not Split.TEST:
        raise ValueError(
            f"{source.name}: want TRAIN and TEST structures, got {train.split} "
            f"and {test.split}"
        )
