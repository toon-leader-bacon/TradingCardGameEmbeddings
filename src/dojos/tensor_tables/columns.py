"""The metric declaration vocabulary: what a metric's columns mean to a
resident dojo. Frozen, typed values only; the column encoders
(column_encoding.py) turn Arrow columns into arrays by them.

- Inputs (InputColumn): CardColumn (one card per row), CardListColumn (a
  list of cards, optional copy counts), DeckColumn (a deck uuid into the
  deck box the metric's footer names), each with a MissingCardPolicy
  (DropExample, DropCard, Placeholder), a max_missing_fraction and a
  min_cards.
- Labels (LabelColumn): FloatLabel, ClassLabel (Unmatched: drop or
  fold), BucketedClassLabel, MultiHotLabel, DistributionLabel,
  MaskedVectorLabel, PickIndexLabel.
- Split rules (SplitRule): ByCardTier (the anchor card's tier), ByRow
  (a seeded hash of the row), ByDeck (the deck's split), ByGroupColumn
  (a column's value hashed).
"""

import math
from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True)
class CardColumn:
    """One card per row: column holds a nocab_uuid (16 bytes or its
    string form)."""

    column: str


@dataclass(frozen=True)
class CardListColumn:
    """A list of cards per row (a pack, a pool): column holds a list of
    nocab_uuids; copies_column, if any, a parallel list of counts."""

    column: str
    copies_column: str | None = None


@dataclass(frozen=True)
class DeckColumn:
    """A deck per row: column holds a deck uuid in the deck box the
    metric's footer names.

    distinct: count each card once (no copy counts).
    always_included: a card list column added to every deck.
    excluding: the name of another input whose card is left out of the
        deck ("deck minus the target").
    """

    column: str
    distinct: bool = False
    always_included: str | None = None
    excluding: str | None = None


@dataclass(frozen=True)
class DropExample:
    """Policy: an unusable card drops the whole example (the subject of
    the label, the picked card, a held-out target)."""


@dataclass(frozen=True)
class DropCard:
    """Policy: an unusable card leaves the list (a decoy option, a deck's
    hidden entries); label indices past it are fixed."""


@dataclass(frozen=True)
class Placeholder:
    """Policy: an unusable card becomes the game's Unknown sentinel row,
    keeping its slot and group (context cards)."""


MissingCardPolicy = DropExample | DropCard | Placeholder

InputEncoder = CardColumn | CardListColumn | DeckColumn


@dataclass(frozen=True)
class InputColumn:
    """One named input of a declaration.

    name: how the declaration's other parts refer to it.
    encoder: its column encoder.
    policy: what an unusable card does (unknown, hidden or off-tier).
    max_missing_fraction: past this share of unusable cards the example
        is dropped (in [0, 1]).
    min_cards: fewer usable cards than this drops the example (>= 0;
        0 where an empty list means something).
    """

    name: str
    encoder: InputEncoder
    policy: MissingCardPolicy
    max_missing_fraction: float = 1.0
    min_cards: int = 1

    def __post_init__(self) -> None:
        """Refuse a fraction outside [0, 1], min_cards < 0, and DropCard
        on a single card (it has no list to leave).

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the input.
        """
        if not 0.0 <= self.max_missing_fraction <= 1.0:
            raise ValueError(
                f"input {self.name!r}: max_missing_fraction must be in [0, 1], "
                f"got {self.max_missing_fraction}"
            )
        if self.min_cards < 0:
            raise ValueError(f"input {self.name!r}: min_cards must be >= 0")
        if isinstance(self.encoder, CardColumn) and isinstance(self.policy, DropCard):
            raise ValueError(
                f"input {self.name!r}: a single card cannot drop a card; use "
                "DropExample or Placeholder"
            )


class Unmatched(StrEnum):
    """What a label value outside the declared values does."""

    DROP = "drop"
    FOLD = "fold"


@dataclass(frozen=True)
class FloatLabel:
    """A number per row (regression); a null drops the row. A binary
    label is a ClassLabel of two values."""

    column: str


@dataclass(frozen=True)
class ClassLabel:
    """One of values per row; another value drops the row or folds into
    fold_into (one of values). Two values make a binary label."""

    column: str
    values: tuple[str, ...]
    unmatched: Unmatched = Unmatched.DROP
    fold_into: str | None = None

    def __post_init__(self) -> None:
        """Refuse empty or repeated values and a fold that names no value.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        require_class_values(self.values, self.unmatched, self.fold_into)


@dataclass(frozen=True)
class BucketedClassLabel:
    """A number cut at edges into named classes: names[i] covers
    [edges[i], edges[i + 1]); a value below edges[0] drops the row."""

    column: str
    edges: tuple[float, ...]
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        """Refuse edges that are not strictly ascending and finite, and a
        names count other than the edges'.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        if len(self.names) != len(self.edges) or not self.edges:
            raise ValueError("a bucketed label needs one name per edge, at least one")
        if any(not math.isfinite(edge) for edge in self.edges) or any(
            later <= earlier for earlier, later in zip(self.edges, self.edges[1:])
        ):
            raise ValueError(f"bucket edges must be finite and ascending: {self.edges}")


@dataclass(frozen=True)
class MultiHotLabel:
    """A list of values per row, each one of values (others ignored)."""

    column: str
    values: tuple[str, ...]

    def __post_init__(self) -> None:
        """Refuse empty or repeated values.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        require_class_values(self.values, Unmatched.DROP, None)


@dataclass(frozen=True)
class DistributionLabel:
    """Parallel class and probability lists per row, as a distribution
    over values (renormalized over the matched classes)."""

    classes_column: str
    probabilities_column: str
    values: tuple[str, ...]
    unmatched: Unmatched = Unmatched.DROP
    fold_into: str | None = None

    def __post_init__(self) -> None:
        """As ClassLabel.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        require_class_values(self.values, self.unmatched, self.fold_into)


@dataclass(frozen=True)
class MaskedVectorLabel:
    """Parallel value, count and (optional) bucket index lists per row: a
    vector of size values, observed where a bucket has at least
    min_sample_count samples (its value from values_column; unobserved
    positions are 0 and masked); a bucket index outside [0, size) is
    ignored, and a row with no observed bucket is dropped.

    buckets_column: each entry's bucket; None: an entry's list position
    is its bucket (a dense per-bucket list).
    """

    values_column: str
    counts_column: str
    size: int
    min_sample_count: int
    buckets_column: str | None = None

    def __post_init__(self) -> None:
        """Refuse size < 1 and min_sample_count < 1.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        if self.size < 1 or self.min_sample_count < 1:
            raise ValueError(
                "a masked vector needs size >= 1 and min_sample_count >= 1"
            )


@dataclass(frozen=True)
class PickIndexLabel:
    """The picked option's index among an options input.

    options: the name of a CardListColumn input. can_skip: a null pick
        is the skip index len(options). many: a list of picks fans out
        into one example each. min_options: fewer options drops the row.
    """

    pick_column: str
    options: str
    can_skip: bool = False
    many: bool = False
    min_options: int = 2

    def __post_init__(self) -> None:
        """Refuse min_options < 1.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        if self.min_options < 1:
            raise ValueError(f"min_options must be >= 1, got {self.min_options}")


LabelColumn = (
    FloatLabel
    | ClassLabel
    | BucketedClassLabel
    | MultiHotLabel
    | DistributionLabel
    | MaskedVectorLabel
    | PickIndexLabel
)


@dataclass(frozen=True)
class ByCardTier:
    """Split rule: the example's split is its anchor card's tier."""


@dataclass(frozen=True)
class ByRow:
    """Split rule: a seeded hash of the row's place in the file, carved
    by the holdout's deck split ratios."""

    seed: int


@dataclass(frozen=True)
class ByDeck:
    """Split rule: the split of the deck in the named DeckColumn input."""

    input: str


@dataclass(frozen=True)
class ByGroupColumn:
    """Split rule: column's value hashed (with the holdout's seed), carved
    by the deck split ratios, so a group's rows share a split."""

    column: str


SplitRule = ByCardTier | ByRow | ByDeck | ByGroupColumn


def require_class_values(
    values: tuple[str, ...], unmatched: Unmatched, fold_into: str | None
) -> None:
    """Raise unless values is non-empty without repeats, and fold_into is
    one of them exactly when unmatched is FOLD.

    Inputs: values, unmatched, fold_into. Output: none.
    Side effects: none. Exceptions: ValueError.

    Example:
        >>> require_class_values(("common", "rare"), Unmatched.DROP, None)
    """
    if not values or len(set(values)) != len(values):
        raise ValueError(f"class values must be non-empty and distinct: {values}")
    if (unmatched is Unmatched.FOLD) != (fold_into is not None):
        raise ValueError("fold_into is set exactly when unmatched is fold")
    if fold_into is not None and fold_into not in values:
        raise ValueError(f"fold_into {fold_into!r} is not one of the values")
