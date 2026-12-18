"""The pieces of the split rules (columns.SplitRule): split codes are
positions in SPLIT_ORDER (src/schema/splits.py), NO_SPLIT for an
example a rule cannot place. The Tensorizer matches the rule once and
calls these.

ByCardTier: the anchor card's tier (tier_split_codes). ByDeck: the
deck's split, the deck table's own (DeckTable.split_codes), so a deck's
examples share it with its contrastive draws. ByRow and ByGroupColumn: a
seeded hash (hashed) carved by the holdout's deck split ratios
(HoldoutSpec.split_codes_of; rows of a held-out game are TEST). ByRow
hashes the row's place in the file with its own seed; ByGroupColumn
hashes the column's value with the holdout's seed, so every declaration
grouping by the same column splits its groups alike.
"""

import numpy as np
import pandas as pd
import pyarrow as pa

from src.dojos.tensor_tables.column_encoding import string_values_of
from src.dojos.tensor_tables.card_tiers import UNKNOWN_RANK
from src.schema.holdout import TIER_ORDER, own_tier
from src.schema.splits import NO_SPLIT, SPLIT_ORDER


def tier_split_codes(anchor_ranks: np.ndarray) -> np.ndarray:
    """Each anchor's split code: the split whose own tier is the card's;
    NO_SPLIT for an unknown card.

    Inputs: anchor_ranks (uint8 [n], tier ranks, UNKNOWN_RANK for none).
    Output: uint8 [n]. Side effects: none. Exceptions: none.

    Example:
        >>> tier_split_codes(np.array([0, 2, UNKNOWN_RANK], dtype=np.uint8))
        array([  0,   2, 255], dtype=uint8)
    """
    return _CODE_OF_RANK[anchor_ranks]


def hashed(values: np.ndarray | pa.Array, seed: int) -> np.ndarray:
    """A stable, uniform 64-bit hash of each value, salted by seed (the
    same across processes and machines; nulls hash alike).

    Inputs: values (an integer array, or an Arrow array of any scalar
        type, hashed by its string form), seed.
    Output: uint64 [n]. Side effects: none.
    Exceptions: ValueError for an Arrow type that cannot be read as text.

    Example:
        >>> hashed(np.arange(2), 0).dtype
        dtype('uint64')
    """
    if isinstance(values, (pa.Array, pa.ChunkedArray)):
        text = string_values_of(values)
        text[text == None] = _NULL_TEXT  # noqa: E711 - elementwise null test
        base = pd.util.hash_array(text, categorize=False)
    else:
        base = np.asarray(values).astype(np.int64).view(np.uint64)
    salt = _mixed(np.array([seed & _UINT64_MASK], dtype=np.uint64))[0]
    return _mixed(base ^ salt)


def _mixed(values: np.ndarray) -> np.ndarray:
    """splitmix64's finalizer: each uint64 to a well-mixed uint64.

    Private helper - single caller is hashed.
    Inputs: values (uint64 [n]). Output: uint64 [n]. Side effects: none.
    Exceptions: none.
    """
    with np.errstate(over="ignore"):
        mixed = values + np.uint64(0x9E3779B97F4A7C15)
        mixed = (mixed ^ (mixed >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return mixed ^ (mixed >> np.uint64(31))


def _code_of_rank() -> np.ndarray:
    """Each tier rank's split code (the split whose own tier it is), from
    own_tier rather than by position; NO_SPLIT for the unknown rank.

    Private helper - single caller is the _CODE_OF_RANK constant.
    Inputs: none. Output: uint8 [UNKNOWN_RANK + 1]. Side effects: none.
    Exceptions: none.
    """
    result = np.full(UNKNOWN_RANK + 1, NO_SPLIT, dtype=np.uint8)
    for code, split in enumerate(SPLIT_ORDER):
        result[TIER_ORDER.index(own_tier(split))] = code
    return result


_CODE_OF_RANK = _code_of_rank()
_NULL_TEXT = "\x00null"
_UINT64_MASK = (1 << 64) - 1
