"""Example feeds: what a step composer draws dojo examples from
(plans/archive/step_program.md, component 2).

A feed serves examples to its dojos: draw adds a dojo's next examples
from its cursor to a step, with one lesson each, written by the dojo's
LessonWriter. The cursor moves only through the step's manifest
(advance), after the step is finished. DrafterFeed is the one feed so
far: one dojo, over today's StepDrafter and its TRAIN cursor.
serve_from_step adds lessons that cards already in the step answer
(through a CardServer's card -> examples index, `card_examples.py`):
they move no cursor, and the manifest records them as served.

A draw that raises leaves its builder unusable: discard it (a fresh
builder's draw forgets the dropped one's).
"""

from dataclasses import dataclass
from typing import Generic, Mapping, Protocol, TypeVar

import numpy as np

from src.dojos.resident.card_examples import (
    CardExampleIndex,
    CardServer,
    serve_picks,
)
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
from src.schema.splits import Split
from src.utils.step_planning.step_input import GraderName, StepShape
from src.utils.step_planning.step_limits import StepLimits

DraftT_contra = TypeVar("DraftT_contra", contravariant=True)
DraftT = TypeVar("DraftT")
DrawT = TypeVar("DrawT")

# A draw's limit that takes every example its room fits (the room caps the peek)
EVERY_EXAMPLE = 2**31 - 1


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
        self,
        dojo: str,
        builder: StepBuilder,
        limit: int,
        seeds: np.random.SeedSequence,
        ceiling: StepLimits | None = None,
    ) -> int:
        """Add dojo's next examples (at most limit, as many as fit within
        ceiling) and their lessons to builder.

        Inputs: dojo (one of its dojos), builder (the step's, open),
            limit (>= 1), seeds (this draw's: mod draws), ceiling (the
            most cards and slots the draw may take; None: the room).
        Output: examples added (0 when none fit or the pass ended).
        Side effects: builder's pending step; nothing on a 0.
        Exceptions: ValueError for a dojo it does not serve, no window
            yet, a second draw of dojo into one builder, or a draw after a
            finished step not yet advanced; KeyError when the step has no
            lesson block for the dojo's head shape.
        """
        ...

    def serves(self, dojo: str) -> bool:
        """Whether dojo can be served from a step's cards. Inputs: dojo
        (one of its dojos). Output: bool. Side effects: none.
        Exceptions: ValueError for a dojo it does not serve."""
        ...

    def serve_from_step(
        self,
        dojo: str,
        builder: StepBuilder,
        limit: int,
        per_card: int,
        seeds: np.random.SeedSequence,
    ) -> int:
        """Add lessons for dojo's examples that builder's cards answer:
        at most per_card per distinct card, at most limit (and the
        block's lessons left) in all, never reading a card dojo drew into
        this step.

        Inputs: dojo (one it serves), builder (the step's, open; a TRAIN
            step), limit (>= 0), per_card (>= 1), seeds (this serve's).
        Output: lessons added (0 when no card answers).
        Side effects: builder's pending lessons and served ids.
        Exceptions: ValueError for a dojo it cannot serve, no window yet,
            or a step of another split; KeyError without a lesson block;
            HoldoutRefused as add_lessons.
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
    and its LessonWriter, served through its CardServer when it has one."""

    def __init__(
        self,
        dojo: str,
        drafter: StepDrafter[DrawT, DraftT],
        writer: LessonWriter[DraftT],
        head_index: int,
        server: CardServer | None = None,
        quota: GraderName | None = None,
    ) -> None:
        """Inputs: dojo (its name), drafter, writer, head_index (the
            dojo's in its bank), server (the dojo's card_server(); None:
            it does not serve), quota (its member name in a shared block:
            its own head shape's, when padded into a merged bank; None:
            the block alone caps it).
        Output: none. Side effects: none.
        Exceptions: ValueError for head_index < 0, or a server of another
            head shape than writer's.

        Example:
            >>> writer = dojo.lesson_writer(scopes)
            >>> feed = DrafterFeed(dojo.name, dojo.drafter(chains, seed), writer, 0)
        """
        if head_index < 0:
            raise ValueError(f"a head index is >= 0, got {head_index}")
        if server is not None and server.head_shape != writer.head_shape:
            raise ValueError(
                f"{dojo}: its server's head shape {server.head_shape.name!r} is not its "
                f"writer's {writer.head_shape.name!r}"
            )
        self._dojo = dojo
        self._drafter = drafter
        self._writer = writer
        self._head_index = head_index
        self._server = server
        self._quota = quota
        self._cursor: ExampleCursor[DrawT] | None = None
        self._index: CardExampleIndex | None = None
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
        self._index = None if self._server is None else self._server.card_index(view)
        self._drawn = None

    def draw(
        self,
        dojo: str,
        builder: StepBuilder,
        limit: int,
        seeds: np.random.SeedSequence,
        ceiling: StepLimits | None = None,
    ) -> int:
        """See ExampleFeed: a peek of at most limit examples (fewer when
        the room's cards (within ceiling) or the head shape's lessons are short), added
        through builder, then one lesson per kept example; a BudgetFull
        from the add is a 0. The peek is capped at the lessons left, so
        add_lessons cannot run out after the add.

        Example:
            >>> feed.draw(dojo.name, builder, 1024, seeds)
            512
        """
        cursor = self._drawable_cursor(dojo, builder)
        added = self._added_with_lessons(cursor, builder, limit, seeds, ceiling)
        if added is None:
            return 0
        self._drawn = PendingDraw(builder, added)
        return added.fill.examples_kept

    def scoring_cursor(
        self,
        view: DrafterView,
        split: Split,
        pass_examples: int,
        generator: np.random.Generator,
    ) -> ExampleCursor[DrawT]:
        """One scoring pass's cursor over split's examples in view (the
        drafter's scoring_pass).

        Inputs: view (the dojo's), split (not TRAIN), pass_examples (>= 1),
            generator (the pass's order).
        Output: an ending cursor. Side effects: advances generator.
        Exceptions: as StepDrafter.scoring_pass.

        Example:
            >>> cursor = feed.scoring_cursor(view, Split.VALIDATION, 500, rng)
        """
        return self._drafter.scoring_pass(view, split, pass_examples, generator)

    def draw_scored(
        self,
        builder: StepBuilder,
        cursor: ExampleCursor[DrawT],
        seeds: np.random.SeedSequence,
    ) -> int:
        """As draw, from a scoring pass's cursor (scoring_cursor), which
        moves past the kept examples at once: a scoring step has no
        manifest the feed waits for, and the TRAIN cursor stays. (A
        finish that raises after it leaves the pass moved on: a scoring
        pass is abandoned on any exception.)

        Inputs: builder (a fresh one of a scoring split), cursor, seeds.
        Output: examples kept (0: the pass ended or nothing fit).
        Side effects: builder's pending step; advances cursor.
        Exceptions: as draw.

        Example:
            >>> kept = feed.draw_scored(builder, cursor, seeds)
        """
        added = self._added_with_lessons(cursor, builder, EVERY_EXAMPLE, seeds)
        if added is None:
            return 0
        kept = added.fill.examples_kept
        cursor.advance(kept)
        return kept

    def serves(self, dojo: str) -> bool:
        """See ExampleFeed: whether it has a CardServer."""
        self._require_dojo(dojo)
        return self._server is not None

    def serve_from_step(
        self,
        dojo: str,
        builder: StepBuilder,
        limit: int,
        per_card: int,
        seeds: np.random.SeedSequence,
    ) -> int:
        """See ExampleFeed: serve_picks over builder's cards, excluding
        hidden cards and every place of a card the dojo's own adds drew
        (so no example is both drawn and served in one step), capped at
        the block's (and its quota's) lessons left; the picks' lessons added as served.

        Example:
            >>> feed.serve_from_step(dojo.name, builder, 256, 2, seeds)
            37
        """
        server, index = self._serving(dojo, builder)
        name = self._block_name(builder)

        # The step's cards, less hidden ones and the dojo's own draws
        cards = builder.cards()
        excluded = cards.hidden | _drawn_by(builder, self._dojo, cards.codes)

        # The picks, within the lessons left
        room = min(limit, builder.room().lessons_for(name, self._quota))
        picks = serve_picks(
            index, cards.codes, excluded, room, per_card, np.random.default_rng(seeds)
        )
        if picks.count == 0:
            return 0
        rows = server.served_lessons(picks, builder.shape, self._head_index)
        builder.add_served_lessons(
            self._dojo, name, rows, picks.example_ids, self._quota
        )
        return picks.count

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

    def _added_with_lessons(
        self,
        cursor: ExampleCursor[DrawT],
        builder: StepBuilder,
        limit: int,
        seeds: np.random.SeedSequence,
        ceiling: StepLimits | None = None,
    ) -> AddedExamples | None:
        """A peek of at most limit of cursor's examples (fewer when the
        room's cards within ceiling or the block's lessons are short),
        added through builder, then one lesson per kept example; None
        when nothing was peeked or the add was BudgetFull.

        Private helper - consumers are draw and draw_scored.
        Inputs: cursor, builder, limit, seeds, ceiling (None: the room).
        Output: AddedExamples or None. Side effects: builder's pending step.
        Exceptions: as the builder and the drafter.
        """
        name = self._block_name(builder)

        # The peek: at most limit, the cards' room and the lessons left
        peek = min(
            limit,
            builder.examples_to_peek(self._drafter.min_rows_per_example, ceiling),
            builder.room().lessons_for(name, self._quota),
        )
        if peek < 1:
            return None
        candidates = cursor.peek(peek)
        if candidates.example_count == 0:
            return None

        # The examples, then their lessons
        added = _added_or_none(builder, self._dojo, candidates, seeds, ceiling)
        if added is None:
            return None
        draft = self._drafter.write_task(
            candidates, added.fill.examples_kept, builder.limits
        )
        rows = self._writer.lessons_of(draft, added, builder.shape, self._head_index)
        builder.add_lessons(name, rows, self._quota)
        return added

    def _drawable_cursor(self, dojo: str, builder: StepBuilder) -> ExampleCursor[DrawT]:
        """The window's cursor, refusing another dojo, no window yet, a
        second draw into builder, or a finished step not advanced past (a
        draw into a builder dropped unfinished is forgotten).

        Private helper - single consumer is draw. Inputs: dojo, builder.
        Output: ExampleCursor. Side effects: forgets a dropped draw.
        Exceptions: ValueError.
        """
        self._require_dojo(dojo)
        cursor = self._cursor_or_refuse()
        if self._drawn is not None:
            if self._drawn.builder is builder:
                raise ValueError(f"{dojo} already drew into this step")
            if self._drawn.builder.finished:
                raise ValueError(f"{dojo}: advance past the finished step first")
            self._drawn = None
        return cursor

    def _serving(
        self, dojo: str, builder: StepBuilder
    ) -> tuple[CardServer, CardExampleIndex]:
        """The server and the window's index, refusing another dojo, no
        server, no window yet, or a step other than TRAIN.

        Private helper - single consumer is serve_from_step.
        Inputs: dojo, builder. Output: (CardServer, CardExampleIndex).
        Side effects: none. Exceptions: ValueError.
        """
        self._require_dojo(dojo)
        if self._server is None:
            raise ValueError(f"{dojo} does not serve from a step's cards")
        if self._index is None:
            raise ValueError(f"{dojo}: no window yet (on_window first)")
        if builder.split is not Split.TRAIN:
            raise ValueError(f"{dojo} serves TRAIN steps, not {builder.split.value}")
        return self._server, self._index

    def _block_name(self, builder: StepBuilder) -> GraderName:
        """The writer's head shape's block name, refusing a step without it.

        Private helper - consumers _added_with_lessons and serve_from_step.
        Inputs: builder. Output: GraderName. Side effects: none.
        Exceptions: KeyError.
        """
        name = self._writer.head_shape.name
        if name not in builder.shape.lessons:
            raise KeyError(f"{self._dojo}: the step has no lesson block {name!r}")
        return name

    def _require_dojo(self, dojo: str) -> None:
        """Refuse another dojo. Private helper - consumers serves,
        _serving and _drawable_cursor. Inputs: dojo. Output: none.
        Side effects: none. Exceptions: ValueError."""
        if dojo != self._dojo:
            raise ValueError(f"the feed serves {self._dojo!r}, not {dojo!r}")

    def _cursor_or_refuse(self) -> ExampleCursor[DrawT]:
        """The window's cursor. Private helper - consumers draw, advance.
        Inputs: none. Output: ExampleCursor. Side effects: none.
        Exceptions: ValueError before on_window."""
        if self._cursor is None:
            raise ValueError(f"{self._dojo}: no window yet (on_window first)")
        return self._cursor


def _drawn_by(builder: StepBuilder, dojo: str, codes: np.ndarray) -> np.ndarray:
    """Which of the step's cards are, at any place, a card dojo's own adds
    placed (matched by code; absent cards never match).

    Private helper - single consumer is DrafterFeed.serve_from_step.
    Inputs: builder, dojo, codes (StepCards.codes). Output: bool [C].
    Side effects: none. Exceptions: none.
    """
    own = np.zeros(len(codes), dtype=bool)
    for added in builder.adds:
        if added.dojo == dojo:
            own[added.cards.start : added.cards.stop] = True
    drawn = codes[own & (codes >= 0)]
    return np.isin(codes, drawn) & (codes >= 0)


def _added_or_none(
    builder: StepBuilder,
    dojo: str,
    candidates: Candidates[DrawT],
    seeds: np.random.SeedSequence,
    ceiling: StepLimits | None,
) -> AddedExamples | None:
    """builder.add_examples, None on BudgetFull (the step unchanged).

    Private helper - single consumer is DrafterFeed._added_with_lessons. Inputs:
    builder, dojo, candidates, seeds, ceiling. Output: AddedExamples or None.
    Side effects: builder's pending step. Exceptions: the builder's
    others.
    """
    try:
        return builder.add_examples(dojo, candidates, seeds, ceiling)
    except BudgetFull:
        return None
