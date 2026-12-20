"""ModStage: which of the three stages a chunk mod belongs to. A chain
runs stage 1, then 2, then 3; within a stage, in listed order. Its own
module so card_assembler.py and staged_chain.py import it without a
cycle.
"""

from enum import IntEnum


class ModStage(IntEnum):
    """A chunk mod's stage; the int order is the run order."""

    SIZE_CHANGING = 1  # changes a card's chunk count
    POINTER = 2  # keeps the count; edits chunk ids and weights
    VECTOR = 3  # keeps the count; edits vectors and weights
