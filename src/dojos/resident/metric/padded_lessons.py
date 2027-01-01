"""Padded lessons (Decorators): a dojo's lesson writer and card server
writing into its padded bank's block (padded_heads.py). Each reports the
bank's head shape and pads its inner one's answers; reads, weights and
head indices pass through. The inner one sees the step through its own
shape (Adapter, _own_view): the bank's block under its own shape's name,
where it looks up the block's R.
"""

from dataclasses import replace
from typing import Generic, TypeVar

from src.dojos.resident.card_examples import (
    CardExampleIndex,
    CardServer,
    ServedPicks,
)
from src.dojos.resident.example_feed import LessonWriter
from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.metric.padded_heads import HeadPadding
from src.dojos.resident.planned_dojo import DrafterView
from src.utils.step_planning.step_builder import AddedExamples, LessonRows
from src.utils.step_planning.step_input import StepShape

DraftT = TypeVar("DraftT")


class PaddedLessonWriter(Generic[DraftT]):
    """Satisfies LessonWriter[DraftT]: inner's lessons in the padded bank's
    block."""

    def __init__(self, inner: LessonWriter[DraftT], padding: HeadPadding) -> None:
        """Inputs: inner (the dojo's writer), padding (the dojo's).
        Output: none. Side effects: none.
        Exceptions: ValueError when inner's shape is not padding's own.

        Example:
            >>> writer = PaddedLessonWriter(dojo.lesson_writer(scopes), padding)
        """
        _require_own_shape(inner.head_shape, padding)
        self._inner = inner
        self._padding = padding

    @property
    def head_shape(self) -> HeadShape:
        """See LessonWriter: the bank's."""
        return self._padding.bank

    @property
    def reads(self) -> int:
        """See LessonWriter: inner's."""
        return self._inner.reads

    def lessons_of(
        self, draft: DraftT, added: AddedExamples, step: StepShape, head_index: int
    ) -> LessonRows:
        """See LessonWriter: inner's rows, answers padded."""
        rows = self._inner.lessons_of(
            draft, added, _own_view(step, self._padding), head_index
        )
        return _padded_rows(rows, self._padding)


class PaddedCardServer:
    """Satisfies CardServer: inner's served lessons in the padded bank's
    block."""

    def __init__(self, inner: CardServer, padding: HeadPadding) -> None:
        """Inputs: inner (the dojo's server), padding (the dojo's).
        Output: none. Side effects: none.
        Exceptions: ValueError when inner's shape is not padding's own.

        Example:
            >>> server = PaddedCardServer(dojo.card_server(), padding)
        """
        _require_own_shape(inner.head_shape, padding)
        self._inner = inner
        self._padding = padding

    @property
    def head_shape(self) -> HeadShape:
        """See CardServer: the bank's."""
        return self._padding.bank

    def card_index(self, view: DrafterView) -> CardExampleIndex:
        """See CardServer: inner's."""
        return self._inner.card_index(view)

    def served_lessons(
        self, picks: ServedPicks, step: StepShape, head_index: int
    ) -> LessonRows:
        """See CardServer: inner's rows, answers padded."""
        rows = self._inner.served_lessons(
            picks, _own_view(step, self._padding), head_index
        )
        return _padded_rows(rows, self._padding)


def _padded_rows(rows: LessonRows, padding: HeadPadding) -> LessonRows:
    """rows with padding's answers.

    Private helper - consumers are both decorators.
    Inputs: rows, padding. Output: LessonRows. Side effects: none.
    Exceptions: as LessonRows.
    """
    return replace(rows, answers=padding.padded_answers(rows.answers))


def _own_view(step: StepShape, padding: HeadPadding) -> StepShape:
    """step as the inner writer or server reads it: the bank's block
    alone, under padding's own shape's name (an inner reads only its
    block's R and the step's deck reads).

    Private helper - consumers are both decorators.
    Inputs: step, padding. Output: StepShape. Side effects: none.
    Exceptions: KeyError when step has no block for the bank.
    """
    budget = step.lessons[padding.bank.name]
    return replace(step, lessons={padding.own.name: budget}, quotas={})


def _require_own_shape(inner: HeadShape, padding: HeadPadding) -> None:
    """Refuse an inner writer or server of another shape than padding's own.

    Private helper - consumers are both decorators' __init__.
    Inputs: inner (its shape), padding. Output: none. Side effects: none.
    Exceptions: ValueError naming both shapes.
    """
    if inner != padding.own:
        raise ValueError(
            f"a writer or server of {inner.name!r} pads from {padding.own.name!r} only"
        )
