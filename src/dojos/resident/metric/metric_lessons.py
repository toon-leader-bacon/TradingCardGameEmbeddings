"""Metric lessons: a metric dojo's kept examples as lesson rows of its
head shape (plans/archive/step_program.md, build step 2; S1: answers travel with
the step as values, read from the host label tables).

One lesson per example. Its reads follow the shape's LessonReads, in
StepInput's numbering (a card index; a deck read StepShape.deck_read(d);
EMPTY_UNIT_READ for a unit without cards; -1 unused):

| Shape | Reads |
|---|---|
| single card | [the card] |
| deck | [the deck] |
| group pair | [first, second] (as the draw laid them: swapped sides stay swapped) |
| options | [the context or -1, each option in order, -1 past them] |

A step's decks for one add are its draft's non-empty units, in unit
order (write_task and add_examples number both segment by segment), so
unit u's deck is the add's first deck + the non-empty units before u.

Its answer is the example's label value (ExampleLabels' layout: a
number, a class index, a distribution or multi-hot row, a pick index
among the options, the option count for a skip; a masked vector with NaN
where unobserved, which a grader must replace before any arithmetic),
flipped by the shape's LabelFlip where the draw swapped a pair. Its
weight is 1: per-dojo means are the grader's (by head index).
"""

import numpy as np
import torch

from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.metric.example_shapes import ExampleShape, LessonReads
from src.dojos.resident.metric.metric_drafting import MetricDraft
from src.dojos.tensor_tables.split_tables import SplitTables
from src.schema.splits import Split
from src.utils.step_planning.step_builder import AddedExamples, LessonRows
from src.utils.step_planning.step_input import EMPTY_UNIT_READ, StepShape


class MetricLessonWriter:
    """Satisfies LessonWriter[MetricDraft]: one metric dojo's lessons."""

    def __init__(
        self,
        head_shape: HeadShape,
        shape: ExampleShape,
        tables: SplitTables,
        reads: int,
    ) -> None:
        """Inputs: head_shape (the dojo's), shape (its example shape: the
            reads and the flip), tables (its host tables: labels per
            split), reads (the dojo's R: 1, 2, or 1 + its most options).
        Output: none. Side effects: none.
        Exceptions: ValueError for reads below the shape's roles.

        Example:
            >>> writer = dojo.lesson_writer()
        """
        self._plan: LessonReads = shape.lesson_reads
        if reads < len(self._plan.roles):
            raise ValueError(
                f"a lesson of roles {self._plan.roles} needs >= {len(self._plan.roles)} "
                f"reads, got {reads}"
            )
        if len(self._plan.roles) > 2:
            raise ValueError(f"lessons read at most two roles, got {self._plan.roles}")
        self._head_shape = head_shape
        self._shape = shape
        self._tables = tables
        self._reads = reads

    @property
    def head_shape(self) -> HeadShape:
        """See LessonWriter. Inputs: none. Output: HeadShape. Side effects:
        none. Exceptions: none."""
        return self._head_shape

    @property
    def reads(self) -> int:
        """See LessonWriter: the dojo's R (what assembly sizes the block
        to). Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return self._reads

    def lessons_of(
        self,
        draft: MetricDraft,
        added: AddedExamples,
        step: StepShape,
        head_index: int,
    ) -> LessonRows:
        """draft's examples as lessons: each example's units in the
        shape's read order, its label (flipped where swapped) as the
        answer, as wide as the step's block for the head shape.

        Inputs: draft (write_task's, for added's kept examples), added
            (where they sit in the step: cards and decks), step (its
            shape: deck reads and the block's R), head_index (the dojo's
            in its bank).
        Output: LessonRows, one per kept example, in draft order.
        Side effects: none.
        Exceptions: KeyError when step has no block for the head shape;
            ValueError when draft disagrees with added (another add's
            draft) or an example has more units than the block's R.

        Example:
            >>> rows = writer.lessons_of(draft, added, builder.shape, 3)
            >>> rows.count == added.fill.examples_kept
            True
        """
        # Validate the draft against the add; the block's width
        _require_draft_matches(draft, added)
        width = step.lessons[self._head_shape.name].reads

        # Reads: each unit's step read, placed by its example and role
        unit_reads = _unit_reads(draft, added, step, self._plan.cards)
        reads = _example_reads(draft, unit_reads, self._plan.roles, width)

        # Answers: the host labels of the drawn examples, flipped where swapped
        answers = self._answers(draft)
        count = len(draft.example_ids)
        result = LessonRows(
            head_indices=np.full(count, head_index, dtype=np.int32),
            reads=reads,
            weights=np.ones(count, dtype=np.float32),
            answers=answers,
            scope_ids=None,
        )
        return result

    def _answers(self, draft: MetricDraft) -> np.ndarray:
        """draft's examples' labels from the host table of its split,
        NaN where a masked vector is unobserved, flipped where swapped.

        Private helper - single consumer is lessons_of.
        Inputs: draft. Output: [E, *answer_shape] (ExampleLabels' dtype).
        Side effects: none. Exceptions: none.
        """
        values = label_answers(self._tables, draft.split, draft.example_ids)
        flip = self._shape.flip
        if draft.swapped is not None and flip is not None:
            flipped = flip.flipped(
                torch.from_numpy(values), torch.from_numpy(draft.swapped)
            )
            values = flipped.numpy()
        return values


def label_answers(
    tables: SplitTables, split: Split, example_ids: np.ndarray
) -> np.ndarray:
    """example_ids' labels on split as lesson answers: ExampleLabels'
    values, NaN where a masked vector is unobserved (never flipped).

    Inputs: tables (the dojo's host tables), split, example_ids (int64).
    Output: [n, *answer_shape] in the labels' dtype. Side effects: none.
    Exceptions: IndexError for an id out of range.

    Example:
        >>> label_answers(tables, Split.TRAIN, np.array([0, 3])).shape
        (2,)
    """
    labels = tables.splits[split].labels.gathered(example_ids)
    result = labels.values
    if labels.mask is not None:
        result = np.where(labels.mask, result, np.float32(np.nan))
    return result


def _require_draft_matches(draft: MetricDraft, added: AddedExamples) -> None:
    """Refuse a draft whose examples, cards or non-empty units differ from
    added's kept examples, cards and decks.

    Private helper - single consumer is MetricLessonWriter.lessons_of.
    Inputs: draft, added. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    cards = int((draft.units >= 0).sum())
    units = len(draft.unit_examples)
    filled = np.bincount(draft.units[draft.units >= 0], minlength=units)
    decks = int((filled > 0).sum())
    drafted = (len(draft.example_ids), cards, decks)
    placed = (added.fill.examples_kept, len(added.cards), len(added.decks))
    if drafted != placed:
        raise ValueError(
            f"the draft holds (examples, cards, decks) {drafted}, the add {placed}: "
            "a draft of another add"
        )


def _unit_reads(
    draft: MetricDraft, added: AddedExamples, step: StepShape, cards: bool
) -> np.ndarray:
    """Each unit's read in the step: with cards, each unit's one card
    index (added.cards.start + its row); else each non-empty unit's deck
    read (the add's decks are its non-empty units in unit order), an
    empty one EMPTY_UNIT_READ.

    Private helper - single consumer is MetricLessonWriter.lessons_of.
    Inputs: draft, added, step, cards (LessonReads.cards).
    Output: int32 [U]. Side effects: none.
    Exceptions: ValueError when cards and a unit holds other than one
        card.
    """
    units = len(draft.unit_examples)
    rows = np.flatnonzero(draft.units >= 0)
    owners = draft.units[rows]
    sizes = np.bincount(owners, minlength=units)
    result = np.full(units, EMPTY_UNIT_READ, dtype=np.int64)
    if cards:
        if not (sizes == 1).all():
            raise ValueError("a card-read shape holds one card per unit")
        result[owners] = added.cards.start + rows
    else:
        filled = sizes > 0
        decks = added.decks.start + np.cumsum(filled) - 1
        result[filled] = step.deck_reads(decks[filled])
    return result.astype(np.int32)


def _example_reads(
    draft: MetricDraft, unit_reads: np.ndarray, roles: tuple[int, ...], width: int
) -> np.ndarray:
    """Each example's reads in role order: column 0 its roles[0] unit (-1
    when it has none), then its roles[1] units in unit order, -1 past
    them. Units are numbered example by example, so each role's units
    are in example order.

    Private helper - single consumer is MetricLessonWriter.lessons_of.
    Inputs: draft, unit_reads (int32 [U]), roles (one or two), width (R).
    Output: int32 [E, R]. Side effects: none.
    Exceptions: ValueError for units not numbered example by example, an
        example with two roles[0] units or more units than R holds.
    """
    examples = len(draft.example_ids)
    result = np.full((examples, width), -1, dtype=np.int32)
    for place, role in enumerate(roles):
        mask = draft.unit_roles == role
        owners = draft.unit_examples[mask]
        if (np.diff(owners) < 0).any():
            raise ValueError("units are numbered example by example")
        ranks = np.arange(len(owners)) - np.searchsorted(owners, owners, side="left")
        columns = ranks if place == 0 else 1 + ranks
        if place == 0 and len(ranks) and ranks.max() > 0:
            raise ValueError(f"an example holds two units of role {role}")
        if len(columns) and columns.max() >= width:
            raise ValueError(
                f"an example reads {int(columns.max()) + 1} units, the block holds {width}"
            )
        result[owners, columns] = unit_reads[mask]
    return result
