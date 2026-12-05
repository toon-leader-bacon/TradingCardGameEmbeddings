"""The residency vocabulary shared by the dojo contract and the
StageManager: where a unit lives (StageTier) and which parts of a dojo
are units (DojoPart)."""

from enum import StrEnum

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
