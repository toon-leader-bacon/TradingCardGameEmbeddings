"""ModStage: which of the three stages a chunk mod belongs to (an
IntEnum, since staged_chain_of compares stages).

A chain runs every stage-1 mod, then every stage-2 mod, then every
stage-3 mod. Stage 1 changes a card's chunk count (borrow, fill);
stage 2 keeps the count and edits chunk ids and weights (mask, drop,
shuffle); stage 3 keeps the count and edits vectors or weights in place
(dim, blend toward the key's mean, noise). Within a stage mods run in
the order the chain lists them.

Its own module so card_assembler.py (the ChunkMod protocol) and
staged_chain.py can both import it without a cycle.
"""

from enum import IntEnum


class ModStage(IntEnum):
    """A chunk mod's stage; the int order is the run order."""

    SIZE_CHANGING = 1  # changes a card's chunk count
    POINTER = 2  # keeps the count; edits chunk ids and weights
    VECTOR = 3  # keeps the count; edits vectors and weights
