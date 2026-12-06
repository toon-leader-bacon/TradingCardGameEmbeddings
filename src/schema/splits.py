"""Split: which part of the data a row (or a deck) belongs to, named as in
the ML literature.

TRAIN is trained on. VALIDATION is scored during training to choose
checkpoints and settings (the literature's validation or dev set). TEST is
touched by no run until a final check (the literature's test set).

Before 2026-11-30 the project had TEST and VALIDATION the other way round
(split naming 1); SPLIT_NAMING_VERSION records which naming an on-disk
artifact was written under, so a file written under the old names is never
read as if its "test" meant today's TEST.
"""

from enum import StrEnum

# 1: before 2026-11-30, TEST was the selection set and VALIDATION the final
# one. 2: the literature's names (this module's). Written into holdout JSON,
# cache keys and run outputs that name splits; bump it only if the names'
# meaning changes again
SPLIT_NAMING_VERSION = 2

# The naming a record without a split_naming field was written under
LEGACY_SPLIT_NAMING_VERSION = 1


class Split(StrEnum):
    """Which part of a dojo's data (or which decks) a row belongs to."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


# The positional order of splits: position i of a holdout's split ratios,
# and split code i wherever splits are stored or computed as codes (deck
# split caches persist these codes: changing the order means bumping
# their format version)
SPLIT_ORDER: tuple[Split, ...] = (Split.TRAIN, Split.VALIDATION, Split.TEST)

# The split code of something no split holds (an example a rule cannot
# place, a deck missing from every split)
NO_SPLIT = 255
