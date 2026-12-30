"""Example shapes (Strategy): how a metric example's inputs become an
order's rows, units and groupings on the host, and the head (reduction
and readout) that reads them.

- SingleCardShape(input): unit = the card (role 0); the card's row;
  every example readout.
- DeckShape(input): unit = the deck or list (0), pooled; every example
  readout.
- GroupPairShape(first, second, flip): units first (0), second (1),
  each pooled, joined in order; every example readout.
- OptionsShape(options, context): each option (0), then the context
  (1); each option scored against the context; option choice.

A unit's rows attend together (Groups); a single card's rows, and
options without a context, are Singletons. A group pair with a flip
swaps its sides at random on TRAIN (the example augmentation), and the
dojo flips the label to match.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping, NamedTuple, Protocol

import numpy as np
from torch import Tensor

from src.dojos.resident.metric.example_inputs import joined_lists, with_copies
from src.dojos.resident.metric.head_capacity import HeadCapacity
from src.dojos.resident.metric.metric_head import MetricHead
from src.dojos.resident.metric.metric_reductions import (
    CardReduction,
    ExampleReduction,
    OptionsReduction,
    PairReduction,
    PooledReduction,
    PoolingKind,
)
from src.dojos.resident.metric.readouts import (
    OptionChoiceReadout,
    TrainLabels,
    example_readout_of,
)
from src.dojos.tensor_tables.columns import (
    BucketedClassLabel,
    CardColumn,
    CardListColumn,
    ClassLabel,
    DeckColumn,
    FloatLabel,
    LabelColumn,
    PickIndexLabel,
)
from src.dojos.tensor_tables.input_tables import CardListInputTable, offsets_of
from src.dojos.tensor_tables.metric_declaration import MetricDeclaration
from src.dojos.tensor_tables.split_tables import SplitTables


class ExampleLayout(NamedTuple):
    """Some examples of one game laid out as rows, on the host.

    rows: int64 [n] card rows. copies: float32 [n], or None for all 1.
    units: int64 [n], each row's unit (non-decreasing: a unit's rows are
        contiguous). unit_examples, unit_roles: int64 [U] (MetricTask).
    singletons: every unit is one row and attends alone.
    """

    rows: np.ndarray
    copies: np.ndarray | None
    units: np.ndarray
    unit_examples: np.ndarray
    unit_roles: np.ndarray
    singletons: bool

    def group_sizes(self) -> tuple[int, ...]:
        """The non-empty units' sizes in row order (a Groups grouping).

        Inputs: none. Output: tuple of int (each >= 1). Side effects:
            none. Exceptions: none.

        Example:
            >>> layout.group_sizes()
            (60, 1, 1, 1)
        """
        sizes = np.bincount(self.units, minlength=len(self.unit_examples))
        return tuple(int(size) for size in sizes[sizes > 0])


class HeadSpec(NamedTuple):
    """What a shape builds its head from: the embedding width, pooling,
    the task head's capacity (every task head of the readout's), the
    label and TRAIN's labels."""

    dim: int
    pooling: PoolingKind
    capacity: HeadCapacity
    label: LabelColumn
    train: TrainLabels


class LabelFlip(StrEnum):
    """How a swapped pair's label changes: COMPLEMENT y -> 1 - y (a win
    rate), NEGATE y -> -y (a difference), SWAP_CLASSES class 0 <-> 1 (two
    classes)."""

    COMPLEMENT = "complement"
    NEGATE = "negate"
    SWAP_CLASSES = "swap_classes"

    def flipped(self, values: Tensor, swapped: Tensor) -> Tensor:
        """values with the swapped examples' labels flipped.

        Inputs: values ([E], float for COMPLEMENT and NEGATE, int64
            classes for SWAP_CLASSES), swapped (bool [E]).
        Output: Tensor like values. Side effects: none. Exceptions: none.

        Example:
            >>> LabelFlip.COMPLEMENT.flipped(torch.tensor([0.75]), torch.tensor([True]))
            tensor([0.2500])
        """
        match self:
            case LabelFlip.COMPLEMENT:
                other = 1 - values
            case LabelFlip.NEGATE:
                other = -values
            case LabelFlip.SWAP_CLASSES:
                other = 1 - values
        return values.where(~swapped, other)


class LessonReads(NamedTuple):
    """How a lesson reads its example's units: cards (each unit's one
    card index, a single-card shape; else each unit's deck read), roles
    (the read order: every unit of roles[0] in unit order, then of
    roles[1]; the first role holds at most one unit, -1 when an example
    has none, so a pick's answer counts the reads after it)."""

    cards: bool
    roles: tuple[int, ...]


class ExampleShape(Protocol):
    """How one declaration's examples are laid out and read."""

    @property
    def input_names(self) -> tuple[str, ...]:
        """The inputs whose cards the order holds, in layout order.
        Inputs: none. Output: tuple of str. Side effects: none.
        Exceptions: none."""
        ...

    @property
    def flip(self) -> LabelFlip | None:
        """The label flip of a swapping pair shape; None: never swaps.
        Inputs: none. Output: LabelFlip | None. Side effects: none.
        Exceptions: none."""
        ...

    def require_fits(self, declaration: MetricDeclaration) -> None:
        """Raise unless the declaration has this shape's inputs, of kinds
        it can lay out, and a label it can read.

        Inputs: declaration. Output: none. Side effects: none.
        Exceptions: ValueError naming the declaration and the mismatch.
        """
        ...

    def laid_out(
        self, lists: Mapping[str, CardListInputTable], swapped: np.ndarray | None
    ) -> ExampleLayout:
        """Some examples' rows and units (example_inputs.card_lists of
        each input, the same examples in the same order).

        Inputs: lists (input name -> E lists), swapped (bool [E], pairs on
            TRAIN only, else None).
        Output: ExampleLayout of the E examples.
        Side effects: none. Exceptions: none.
        """
        ...

    @property
    def lesson_reads(self) -> "LessonReads":
        """How a lesson reads an example's units (plans/archive/step_program.md:
        a lesson's reads are card indices or deck reads).
        Inputs: none. Output: LessonReads. Side effects: none.
        Exceptions: none."""
        ...

    def lesson_width(self, tables: SplitTables) -> int:
        """R, the most reads one of tables' examples needs (what assembly
        sizes the head shape's block to).
        Inputs: tables (the dojo's host tables, every split).
        Output: int (>= 1). Side effects: none.
        Exceptions: ValueError for an input this shape cannot size.
        """
        ...

    def head(self, spec: HeadSpec) -> MetricHead[Any]:
        """A new head: this shape's reduction and its readout.

        Inputs: spec. Output: MetricHead (CPU).
        Side effects: initializes parameters (torch's global RNG).
        Exceptions: ValueError as the readouts (a constant regression
            label).
        """
        ...


@dataclass(frozen=True)
class SingleCardShape:
    """Satisfies ExampleShape: one card input; Singletons."""

    input: str

    @property
    def input_names(self) -> tuple[str, ...]:
        """See ExampleShape: (input,)."""
        return (self.input,)

    @property
    def flip(self) -> LabelFlip | None:
        """See ExampleShape: None."""
        return None

    def require_fits(self, declaration: MetricDeclaration) -> None:
        """See ExampleShape: input is a CardColumn; no pick label."""
        _require_input(declaration, self.input, (CardColumn,))
        _require_label(declaration, options_shape=False)

    def laid_out(
        self, lists: Mapping[str, CardListInputTable], swapped: np.ndarray | None
    ) -> ExampleLayout:
        """See ExampleShape: unit e is example e's card.

        Example:
            >>> shape.laid_out({"card": lists}, None).singletons
            True
        """
        cards = lists[self.input]
        units = np.arange(cards.count, dtype=np.int64)
        rows = cards.card_rows.astype(np.int64)
        return ExampleLayout(rows, None, units, units, np.zeros_like(units), True)

    @property
    def lesson_reads(self) -> "LessonReads":
        """See ExampleShape: the card itself (CardReduction reads the row)."""
        return LessonReads(cards=True, roles=(0,))

    def lesson_width(self, tables: SplitTables) -> int:
        """See ExampleShape: 1, the card."""
        return 1

    def head(self, spec: HeadSpec) -> MetricHead[Any]:
        """See ExampleShape: CardReduction and the label's readout."""
        return _example_head(CardReduction(spec.dim), spec)


@dataclass(frozen=True)
class DeckShape:
    """Satisfies ExampleShape: one deck or card list input, pooled."""

    input: str

    @property
    def input_names(self) -> tuple[str, ...]:
        """See ExampleShape: (input,)."""
        return (self.input,)

    @property
    def flip(self) -> LabelFlip | None:
        """See ExampleShape: None."""
        return None

    def require_fits(self, declaration: MetricDeclaration) -> None:
        """See ExampleShape: input is a DeckColumn or CardListColumn; no
        pick label."""
        _require_input(declaration, self.input, (DeckColumn, CardListColumn))
        _require_label(declaration, options_shape=False)

    def laid_out(
        self, lists: Mapping[str, CardListInputTable], swapped: np.ndarray | None
    ) -> ExampleLayout:
        """See ExampleShape: unit e is example e's list (maybe empty).

        Example:
            >>> shape.laid_out({"deck": lists}, None).group_sizes()
            (60, 59)
        """
        decks = lists[self.input]
        examples = np.arange(decks.count, dtype=np.int64)
        units = np.repeat(examples, decks.lengths())
        rows = decks.card_rows.astype(np.int64)
        return ExampleLayout(
            rows, decks.copies, units, examples, np.zeros_like(examples), False
        )

    @property
    def lesson_reads(self) -> "LessonReads":
        """See ExampleShape: the deck."""
        return LessonReads(cards=False, roles=(0,))

    def lesson_width(self, tables: SplitTables) -> int:
        """See ExampleShape: 1, the deck."""
        return 1

    def head(self, spec: HeadSpec) -> MetricHead[Any]:
        """See ExampleShape: PooledReduction and the label's readout."""
        return _example_head(PooledReduction(spec.dim, spec.pooling), spec)


@dataclass(frozen=True)
class GroupPairShape:
    """Satisfies ExampleShape: two deck or card list inputs, each pooled,
    joined in order; with a flip, TRAIN swaps the sides at random."""

    first: str
    second: str
    flip: LabelFlip | None = None

    @property
    def input_names(self) -> tuple[str, ...]:
        """See ExampleShape: (first, second)."""
        return (self.first, self.second)

    def require_fits(self, declaration: MetricDeclaration) -> None:
        """See ExampleShape: two distinct deck or list inputs; no pick
        label; a flip the label can take (SWAP_CLASSES: two classes;
        COMPLEMENT and NEGATE: a float label)."""
        if self.first == self.second:
            raise ValueError(f"{declaration.name}: a pair needs two distinct inputs")
        for name in self.input_names:
            _require_input(declaration, name, (DeckColumn, CardListColumn))
        _require_label(declaration, options_shape=False)
        if self.flip is not None:
            _require_flip(declaration, self.flip)

    def laid_out(
        self, lists: Mapping[str, CardListInputTable], swapped: np.ndarray | None
    ) -> ExampleLayout:
        """See ExampleShape: units 2e (role 0) and 2e + 1 (role 1), the
        first input's list first unless swapped[e].

        Example:
            >>> shape.laid_out(lists, np.array([True])).unit_roles
            array([0, 1])
        """
        first, second = lists[self.first], lists[self.second]
        if (first.copies is None) != (second.copies is None):
            first, second = with_copies(first), with_copies(second)
        count = first.count
        examples = np.arange(count, dtype=np.int64)
        flipped = np.zeros(count, dtype=bool) if swapped is None else swapped

        # Each example's two lists, its leading side first
        leading = np.where(flipped, examples + count, examples)
        trailing = np.where(flipped, examples, examples + count)
        sides = np.stack([leading, trailing], axis=1).ravel()
        pairs = CardListInputTable.concatenated([first, second]).gathered(sides)
        units = np.repeat(np.arange(2 * count, dtype=np.int64), pairs.lengths())
        return ExampleLayout(
            pairs.card_rows.astype(np.int64),
            pairs.copies,
            units,
            np.repeat(examples, 2),
            np.tile(np.array([0, 1], dtype=np.int64), count),
            False,
        )

    @property
    def lesson_reads(self) -> "LessonReads":
        """See ExampleShape: first, then second."""
        return LessonReads(cards=False, roles=(0, 1))

    def lesson_width(self, tables: SplitTables) -> int:
        """See ExampleShape: 2, both sides."""
        return 2

    def head(self, spec: HeadSpec) -> MetricHead[Any]:
        """See ExampleShape: PairReduction and the label's readout."""
        return _example_head(PairReduction(spec.dim, spec.pooling), spec)


@dataclass(frozen=True)
class OptionsShape:
    """Satisfies ExampleShape: the pick label's options (named again here,
    checked to match), each its own unit, and an optional context (a deck
    or card list) pooled."""

    options: str
    context: str | None = None

    @property
    def input_names(self) -> tuple[str, ...]:
        """See ExampleShape: (options,) or (options, context)."""
        return (self.options,) if self.context is None else (self.options, self.context)

    @property
    def flip(self) -> LabelFlip | None:
        """See ExampleShape: None."""
        return None

    def require_fits(self, declaration: MetricDeclaration) -> None:
        """See ExampleShape: a PickIndexLabel over options; the context a
        distinct deck or list input."""
        _require_label(declaration, options_shape=True)
        label = declaration.label
        assert isinstance(label, PickIndexLabel)
        if label.options != self.options:
            raise ValueError(
                f"{declaration.name}: the options shape reads {self.options!r}, the "
                f"pick label {label.options!r}"
            )
        if self.context is not None:
            if self.context == self.options:
                raise ValueError(f"{declaration.name}: the context is not the options")
            _require_input(declaration, self.context, (DeckColumn, CardListColumn))

    def laid_out(
        self, lists: Mapping[str, CardListInputTable], swapped: np.ndarray | None
    ) -> ExampleLayout:
        """See ExampleShape: example e's options (role 0, one row each),
        then its context unit (role 1, maybe empty) when there is one.

        Example:
            >>> shape.laid_out(lists, None).unit_roles
            array([0, 0, 0, 1])
        """
        options = lists[self.options]
        counts = options.lengths().astype(np.int64)
        examples = np.arange(options.count, dtype=np.int64)
        if self.context is None:
            units = np.arange(len(options.card_rows), dtype=np.int64)
            unit_examples = np.repeat(examples, counts)
            roles = np.zeros_like(unit_examples)
            rows = options.card_rows.astype(np.int64)
            return ExampleLayout(
                rows, options.copies, units, unit_examples, roles, True
            )

        # Per example its options, then its context (one unit)
        joined = joined_lists([options, lists[self.context]])
        first_units = offsets_of(counts + 1)[:-1]
        owners = np.repeat(examples, joined.lengths())
        places = (
            np.arange(len(joined.card_rows), dtype=np.int64) - joined.offsets[owners]
        )
        units = first_units[owners] + np.minimum(places, counts[owners])
        unit_examples = np.repeat(examples, counts + 1)
        roles = np.arange(len(unit_examples)) == np.repeat(
            first_units + counts, counts + 1
        )
        return ExampleLayout(
            joined.card_rows.astype(np.int64),
            joined.copies,
            units,
            unit_examples,
            roles.astype(np.int64),
            False,
        )

    @property
    def lesson_reads(self) -> "LessonReads":
        """See ExampleShape: the context (-1 without one), then each option."""
        return LessonReads(cards=False, roles=(1, 0))

    def lesson_width(self, tables: SplitTables) -> int:
        """See ExampleShape: the context's read, then the most options any
        split's example holds. Exceptions: ValueError for options that
        are not card lists."""
        most = 0
        for table in tables.splits.values():
            options = table.inputs[self.options]
            if not isinstance(options, CardListInputTable):
                raise ValueError(f"the options {self.options!r} are not card lists")
            most = max(most, int(options.lengths().max(initial=0)))
        return 1 + most

    def head(self, spec: HeadSpec) -> MetricHead[Any]:
        """See ExampleShape: OptionsReduction and OptionChoiceReadout."""
        assert isinstance(spec.label, PickIndexLabel)
        reduction = OptionsReduction(
            spec.dim, spec.pooling, self.context is not None, spec.label.can_skip
        )
        readout = OptionChoiceReadout(
            reduction.option_size,
            reduction.skip_size,
            spec.capacity,
            spec.label.can_skip,
        )
        return MetricHead(reduction, readout)


def _example_head(reduction: ExampleReduction, spec: HeadSpec) -> MetricHead[Any]:
    """reduction with spec's label's example readout.

    Private helper - callers are the example shapes' head.
    Inputs: reduction, spec. Output: MetricHead. Side effects:
        initializes parameters. Exceptions: as example_readout_of.
    """
    readout = example_readout_of(
        spec.label, spec.train, reduction.example_size, spec.capacity
    )
    return MetricHead(reduction, readout)


def _require_input(
    declaration: MetricDeclaration,
    name: str,
    kinds: tuple[type[CardColumn] | type[CardListColumn] | type[DeckColumn], ...],
) -> None:
    """Raise unless declaration has an input name whose encoder is one of
    kinds.

    Private helper - callers are the shapes' require_fits.
    Inputs: declaration, name, kinds. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    column = next((c for c in declaration.inputs if c.name == name), None)
    if column is None or not isinstance(column.encoder, kinds):
        wanted = " or ".join(kind.__name__ for kind in kinds)
        raise ValueError(f"{declaration.name}: {name!r} is not a {wanted} input")


def _require_label(declaration: MetricDeclaration, options_shape: bool) -> None:
    """Raise unless the label is a PickIndexLabel exactly when the shape
    is the options shape (option choice is its own cell).

    Private helper - callers are the shapes' require_fits.
    Inputs: declaration, options_shape. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    if isinstance(declaration.label, PickIndexLabel) != options_shape:
        raise ValueError(
            f"{declaration.name}: a pick label goes with the options shape, and "
            "only there"
        )


def _require_flip(declaration: MetricDeclaration, flip: LabelFlip) -> None:
    """Raise unless the label can take flip: SWAP_CLASSES a two-class
    label, COMPLEMENT and NEGATE a FloatLabel.

    Private helper - single caller is GroupPairShape.require_fits.
    Inputs: declaration, flip. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    label = declaration.label
    if flip is LabelFlip.SWAP_CLASSES:
        classes = None
        if isinstance(label, ClassLabel):
            classes = len(label.values)
        elif isinstance(label, BucketedClassLabel):
            classes = len(label.names)
        fits = classes == 2
    else:
        fits = isinstance(label, FloatLabel)
    if not fits:
        raise ValueError(
            f"{declaration.name}: a {flip.value} flip does not fit a "
            f"{type(label).__name__}"
        )
