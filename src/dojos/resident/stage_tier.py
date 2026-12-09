"""The residency vocabulary shared by the dojo contract and the
StageManager: where a unit lives (StageTier), which parts of a dojo are
units (DojoPart), and which of a table part's examples are resident
(ExampleSlice; PartSlices for a move)."""

from enum import StrEnum
from types import MappingProxyType
from typing import Mapping, NamedTuple

from src.schema.splits import Split


class StageTier(StrEnum):
    """DEVICE: on the training device, in use. PINNED: in host memory,
    staged or benched, one copy away from the device."""

    DEVICE = "device"
    PINNED = "pinned"


class DojoPart(StrEnum):
    """A dojo's parts that move between tiers as units: one table part per
    split, and its head.

    TRAIN_TABLES, VALIDATION_TABLES, TEST_TABLES: that split's tables.
    HEAD: its trained head (a headless dojo has no HEAD unit).
    """

    TRAIN_TABLES = "train_tables"
    VALIDATION_TABLES = "validation_tables"
    TEST_TABLES = "test_tables"
    HEAD = "head"

    @property
    def table_split(self) -> Split | None:
        """The split whose tables the part holds (None for HEAD).

        Inputs: none. Output: Split or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> DojoPart.VALIDATION_TABLES.table_split
            <Split.VALIDATION: 'validation'>
        """
        return _PART_SPLITS.get(self)


# Each table part's split (DojoPart's docstring)
_PART_SPLITS: dict[DojoPart, Split] = {
    DojoPart.TRAIN_TABLES: Split.TRAIN,
    DojoPart.VALIDATION_TABLES: Split.VALIDATION,
    DojoPart.TEST_TABLES: Split.TEST,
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


# The table parts a move makes resident as a slice (the rest whole)
PartSlices = Mapping[DojoPart, ExampleSlice]

# A move with every part whole
NO_SLICES: PartSlices = MappingProxyType({})
