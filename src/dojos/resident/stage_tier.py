"""The residency vocabulary shared by the dojo contract and the
StageManager: where a unit lives (StageTier), which parts of a dojo are
units (DojoPart), and which of a part's examples are resident
(ExampleSlice)."""

from enum import StrEnum
from typing import NamedTuple

from src.schema.splits import Split


class StageTier(StrEnum):
    """DEVICE: on the training device, in use. PINNED: in host memory,
    staged or benched, one copy away from the device."""

    DEVICE = "device"
    PINNED = "pinned"


class DojoPart(StrEnum):
    """A dojo's parts that move between tiers as units.

    TRAIN_TABLES: its TRAIN split's tables.
    SCORING_TABLES: its VALIDATION and TEST tables (always together).
    HEAD: its trained head (a headless dojo has no HEAD unit).
    """

    TRAIN_TABLES = "train_tables"
    SCORING_TABLES = "scoring_tables"
    HEAD = "head"

    @property
    def splits(self) -> tuple[Split, ...]:
        """The splits whose tables the part holds (none for HEAD).

        Inputs: none. Output: tuple of Split. Side effects: none.
        Exceptions: none.

        Example:
            >>> DojoPart.SCORING_TABLES.splits
            (<Split.VALIDATION: 'validation'>, <Split.TEST: 'test'>)
        """
        return _PART_SPLITS[self]


# Each part's splits (DojoPart's docstring)
_PART_SPLITS: dict[DojoPart, tuple[Split, ...]] = {
    DojoPart.TRAIN_TABLES: (Split.TRAIN,),
    DojoPart.SCORING_TABLES: (Split.VALIDATION, Split.TEST),
    DojoPart.HEAD: (),
}


class ExampleSlice(NamedTuple):
    """A range [start, stop) of a split's fixed example order
    (example_order.py: a permutation seeded by the split and its example
    count): the examples of a part that are resident. A part without a
    slice is whole.

    Inputs: none (data holder; 0 <= start < stop <= the split's examples,
        checked where it is used: require_within).
    Output: n/a. Side effects: none. Exceptions: none.
    """

    start: int
    stop: int

    @property
    def length(self) -> int:
        """Examples in the slice. Inputs: none. Output: int.
        Side effects: none. Exceptions: none.

        Example:
            >>> ExampleSlice(100, 350).length
            250
        """
        return self.stop - self.start

    def require_within(self, count: int) -> None:
        """Raise unless the slice is a non-empty range of count examples.

        Inputs: count (the split's examples). Output: none.
        Side effects: none.
        Exceptions: ValueError naming the slice and count.

        Example:
            >>> ExampleSlice(0, 4).require_within(10)
        """
        if not 0 <= self.start < self.stop <= count:
            raise ValueError(
                f"slice [{self.start}, {self.stop}) is not a non-empty range of "
                f"the split's {count} examples"
            )
