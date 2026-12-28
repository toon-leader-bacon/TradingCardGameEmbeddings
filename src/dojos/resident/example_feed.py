"""Example feeds: what a step composer draws dojo examples from
(plans/step_program.md, component 2).

A feed serves examples to its dojos: draw adds a dojo's next examples
from its cursor to a step, with one lesson each, written by the dojo's
LessonWriter. The cursor moves only through the step's manifest
(advance), after the step is finished. DrafterFeed is the one feed so
far: one dojo, over today's StepDrafter and its TRAIN cursor.
serve_from_step, the card id index and the holdout check come next
(build step 2, slice 3).

A draw that raises leaves its builder unusable: discard it (a fresh
builder's draw forgets the dropped one's).
"""

from dataclasses import dataclass
from typing import Generic, Mapping, Protocol, TypeVar

import numpy as np

from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.planned_dojo import DrafterView, StepDrafter
from src.utils.step_planning.candidates import Candidates
from src.utils.step_planning.example_cursors import ExampleCursor
from src.utils.step_planning.step_builder import (
    AddedExamples,
    BudgetFull,
    LessonRows,
    StepBuilder,
    StepManifest,
)
from src.utils.step_planning.step_input import StepShape

DraftT_contra = TypeVar("DraftT_contra", contravariant=True)
DraftT = TypeVar("DraftT")
DrawT = TypeVar("DrawT")


class LessonWriter(Protocol[DraftT_contra]):
    """A dojo's lessons from its drafts (host only)."""

    @property
    def head_shape(self) -> HeadShape:
        """The dojo's head shape: its lessons' block. Inputs: none.
        Output: HeadShape. Side effects: none. Exceptions: none."""
        ...

    @property
    def reads(self) -> int:
        """R, the most reads one of its lessons holds (what assembly sizes
        the block to). Inputs: none. Output: int (>= 1). Side effects:
        none. Exceptions: none."""
        ...

    def lessons_of(
        self,
        draft: DraftT_contra,
        added: AddedExamples,
        step: StepShape,
        head_index: int,
    ) -> LessonRows:
        """draft's examples as lessons, one each, in draft order, as wide
        as step's block for the head shape.

        Inputs: draft (the dojo's write_task for added), added, step,
            head_index (the dojo's in its bank).
        Output: LessonRows. Side effects: none.
        Exceptions: KeyError without a block; ValueError for a draft of
            another add.
        """
        ...


@dataclass(frozen=True)
class FeedWindow:
    """A window's start for a feed: window (the run-wide number), views
    (per dojo, its resident examples)."""

    window: int
    views: Mapping[str, DrafterView]


class ExampleFeed(Protocol):
    """Examples for its dojos, drawn into steps."""

    @property
    def dojos(self) -> frozenset[str]:
        """The dojos it serves. Inputs: none. Output: frozenset of names.
        Side effects: none. Exceptions: none."""
        ...

    def on_window(self, window: FeedWindow) -> None:
        """Start window: new cursors over its views, at pass 0.

        Inputs: window (a view for each of its dojos). Output: none.
        Side effects: replaces the cursors. Exceptions: KeyError for a
            dojo without a view; as the drafter's training_cursor.
        """
        ...

    def draw(
        self, dojo: str, builder: StepBuilder, limit: int, seeds: np.random.SeedSequence
    ) -> int:
        """Add dojo's next examples (at most limit, as many as fit) and
        their lessons to builder.

        Inputs: dojo (one of its dojos), builder (the step's, open),
            limit (>= 1), seeds (this draw's: mod draws).
        Output: examples added (0 when none fit or the pass ended).
        Side effects: builder's pending step; nothing on a 0.
        Exceptions: ValueError for a dojo it does not serve, no window
            yet, a second draw of dojo into one builder, or a draw after a
            finished step not yet advanced; KeyError when the step has no
            lesson block for the dojo's head shape.
        """
        ...

    def advance(self, manifest: StepManifest) -> None:
        """Move each of its dojos' cursors past what manifest drew.

        Inputs: manifest (a finished step's, holding this feed's draws).
        Output: none. Side effects: cursors. Exceptions: ValueError when
            manifest's draws for a dojo differ from this feed's.
        """
        ...


@dataclass(frozen=True)
class PendingDraw:
    """A draw not yet advanced past: the builder it went into, and its
    add (identity: the manifest must hold this very add)."""

    builder: StepBuilder
    added: AddedExamples


class DrafterFeed(Generic[DrawT, DraftT]):
    """Satisfies ExampleFeed: one dojo over its StepDrafter's TRAIN cursor
    and its LessonWriter."""

    def __init__(
        self,
        dojo: str,
        drafter: StepDrafter[DrawT, DraftT],
        writer: LessonWriter[DraftT],
        head_index: int,
    ) -> None:
        """Inputs: dojo (its name), drafter, writer, head_index (the
            dojo's in its bank).
        Output: none. Side effects: none.
        Exceptions: ValueError for head_index < 0.

        Example:
            >>> writer = dojo.lesson_writer()  # a contrastive dojo's takes a scope id
            >>> feed = DrafterFeed(dojo.name, dojo.drafter(chains, seed), writer, 0)
        """
        if head_index < 0:
            raise ValueError(f"a head index is >= 0, got {head_index}")
        self._dojo = dojo
        self._drafter = drafter
        self._writer = writer
        self._head_index = head_index
        self._cursor: ExampleCursor[DrawT] | None = None
        self._drawn: PendingDraw | None = None

    @property
    def dojos(self) -> frozenset[str]:
        """See ExampleFeed: its one dojo."""
        return frozenset({self._dojo})

    def on_window(self, window: FeedWindow) -> None:
        """See ExampleFeed: the drafter's TRAIN cursor over the dojo's
        view; a draw not advanced past is dropped with the old cursor.

        Example:
            >>> feed.on_window(FeedWindow(1, {dojo.name: dojo.drafter_view()}))
        """
        view = window.views[self._dojo]
        self._cursor = self._drafter.training_cursor(view, window.window)
        self._drawn = None

    def draw(
        self, dojo: str, builder: StepBuilder, limit: int, seeds: np.random.SeedSequence
    ) -> int:
        """See ExampleFeed: a peek of at most limit examples (fewer when
        the room's cards or the head shape's lessons are short), added
        through builder, then one lesson per kept example; a BudgetFull
        from the add is a 0. The peek is capped at the lessons left, so
        add_lessons cannot run out after the add.

        Example:
            >>> feed.draw(dojo.name, builder, 1024, seeds)
            512
        """
        cursor = self._drawable_cursor(dojo, builder)
        name = self._writer.head_shape.name
        if name not in builder.shape.lessons:
            raise KeyError(f"{self._dojo}: the step has no lesson block {name!r}")

        # The peek: at most limit, the cards' room and the lessons left
        peek = min(
            limit,
            builder.examples_to_peek(self._drafter.min_rows_per_example),
            builder.room().lessons[name],
        )
        if peek < 1:
            return 0
        candidates = cursor.peek(peek)
        if candidates.example_count == 0:
            return 0

        # The examples (recorded at once), then their lessons
        added = _added_or_none(builder, self._dojo, candidates, seeds)
        if added is None:
            return 0
        kept = added.fill.examples_kept
        self._drawn = PendingDraw(builder, added)
        draft = self._drafter.write_task(candidates, kept, builder.limits)
        rows = self._writer.lessons_of(draft, added, builder.shape, self._head_index)
        builder.add_lessons(name, rows)
        return kept

    def advance(self, manifest: StepManifest) -> None:
        """See ExampleFeed: the cursor moves by manifest's draws of the
        dojo (0 without any); manifest must hold this feed's pending add
        itself, not only its count.

        Example:
            >>> feed.advance(builder.finish(learning_rates))
        """
        drawn = manifest.drawn().get(self._dojo, 0)
        pending = self._drawn
        recorded = 0 if pending is None else pending.added.fill.examples_kept
        if drawn != recorded:
            raise ValueError(
                f"{self._dojo}: the manifest drew {drawn} examples, the feed {recorded}"
            )
        if pending is not None and not any(
            add is pending.added for add in manifest.adds
        ):
            raise ValueError(f"{self._dojo}: the manifest is another step's")
        if drawn:
            self._cursor_or_refuse().advance(drawn)
        self._drawn = None

    def _drawable_cursor(self, dojo: str, builder: StepBuilder) -> ExampleCursor[DrawT]:
        """The window's cursor, refusing another dojo, no window yet, a
        second draw into builder, or a finished step not advanced past (a
        draw into a builder dropped unfinished is forgotten).

        Private helper - single consumer is draw. Inputs: dojo, builder.
        Output: ExampleCursor. Side effects: forgets a dropped draw.
        Exceptions: ValueError.
        """
        if dojo != self._dojo:
            raise ValueError(f"the feed serves {self._dojo!r}, not {dojo!r}")
        cursor = self._cursor_or_refuse()
        if self._drawn is not None:
            if self._drawn.builder is builder:
                raise ValueError(f"{dojo} already drew into this step")
            if self._drawn.builder.finished:
                raise ValueError(f"{dojo}: advance past the finished step first")
            self._drawn = None
        return cursor

    def _cursor_or_refuse(self) -> ExampleCursor[DrawT]:
        """The window's cursor. Private helper - consumers draw, advance.
        Inputs: none. Output: ExampleCursor. Side effects: none.
        Exceptions: ValueError before on_window."""
        if self._cursor is None:
            raise ValueError(f"{self._dojo}: no window yet (on_window first)")
        return self._cursor


def _added_or_none(
    builder: StepBuilder,
    dojo: str,
    candidates: Candidates[DrawT],
    seeds: np.random.SeedSequence,
) -> AddedExamples | None:
    """builder.add_examples, None on BudgetFull (the step unchanged).

    Private helper - single consumer is DrafterFeed.draw. Inputs:
    builder, dojo, candidates, seeds. Output: AddedExamples or None.
    Side effects: builder's pending step. Exceptions: the builder's
    others.
    """
    try:
        return builder.add_examples(dojo, candidates, seeds)
    except BudgetFull:
        return None
