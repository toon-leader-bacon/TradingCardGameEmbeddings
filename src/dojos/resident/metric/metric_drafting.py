"""MetricDrafter: a metric dojo's host half on the step planner
(planned_dojo.py; plans/step_planner.md, "The dojo / planner split").

Cursors walk example ids in use order. A TRAIN pass is drawn from a
generator keyed by (run seed, dojo, window, pass): a permutation of the
resident ids, or, game-balanced (the default), as many draws with
replacement (a game uniformly among those with resident examples, then
one of its examples), as MetricDojo's TRAIN draws were; a swapping pair
shape draws each example's swap with it. A scoring pass is one
permutation of the resident ids from the caller's generator, cut at
pass_examples, never swapped. An example's content depends only on its
pass and position, so a rewound cursor peeks the same examples.

A peek lays its examples out by the shape, one candidate segment per
game in table order (example i owns rows only in its game's segment), so
the planner keeps a prefix in cursor order; write_task numbers the kept
examples segment by segment, as the bay holds their cards (as
MetricDojo._order_of numbers its segments; the two stay apart until 2h,
so the old path can check the new). A scoring cursor's window is
SCORING_WINDOW.
"""

import functools
import zlib
from dataclasses import dataclass
from typing import Callable, Mapping, NamedTuple

import numpy as np

from src.dojos.resident.metric.example_inputs import GameView, card_lists
from src.dojos.resident.metric.example_shapes import ExampleLayout, ExampleShape
from src.dojos.resident.planned_dojo import SCORING_WINDOW, ChainIndices, DrafterView
from src.dojos.resident.resident_dojo import require_scoring_request
from src.dojos.tensor_tables.columns import InputColumn
from src.dojos.tensor_tables.split_tables import SplitTables
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.step_planning.candidates import (
    CandidateSegment,
    Candidates,
    ExampleBounds,
)
from src.utils.step_planning.example_cursors import CursorState
from src.utils.step_planning.step_limits import StepLimits

# Metric dojos take as many examples as fit
METRIC_BOUNDS = ExampleBounds(1, None)

_EMPTY = np.zeros(0, dtype=np.int64)
_EMPTY.flags.writeable = False


class PassOrder(NamedTuple):
    """One pass's examples in use order: ids (int64 [n]) and swapped (bool
    [n], or None when the shape never swaps or the pass is scored)."""

    ids: np.ndarray
    swapped: np.ndarray | None


@dataclass(frozen=True, eq=False)
class MetricDraw:
    """Candidates.draw of a metric peek: the peeked examples and each
    game segment's layout.

    split: the examples' split. ids: int64 [m], in cursor order.
    swapped: bool [m] or None. layouts: one per candidate segment, in
        segment order: that game's peeked examples laid out by the shape.
    positions: per segment, int64 [m_g], each of its examples' place in
        ids (increasing).
    """

    split: Split
    ids: np.ndarray
    swapped: np.ndarray | None
    layouts: tuple[ExampleLayout, ...]
    positions: tuple[np.ndarray, ...]


@dataclass(frozen=True, eq=False)
class MetricDraft:
    """A planned step's metric task data on the host (MetricTask's fields
    but label_rows, which device_task reads from the residency): split,
    example_ids int64 [E] (segment by segment), units int64 [B_max] (-1
    past the kept cards), unit_examples and unit_roles int64 [U],
    swapped bool [E] or None."""

    split: Split
    example_ids: np.ndarray
    units: np.ndarray
    unit_examples: np.ndarray
    unit_roles: np.ndarray
    swapped: np.ndarray | None


class MetricDrafter:
    """Satisfies StepDrafter[MetricDraw, MetricDraft]."""

    def __init__(
        self,
        name: str,
        tables: SplitTables,
        shape: ExampleShape,
        columns: Mapping[str, InputColumn],
        views: Mapping[GameId, Callable[[Split], GameView]],
        row_bounds: Mapping[Split, np.ndarray],
        chains: ChainIndices,
        *,
        game_balanced: bool,
        seed: int,
    ) -> None:
        """Inputs: name (the dojo's), tables (host, every split's), shape,
            columns (by input name), views (per table game, its GameView on
            a split), row_bounds (per split, each example's row bound),
            chains (an entry per table game and split), game_balanced,
            seed (the run's).
        Output: none. Side effects: none.
        Exceptions: ValueError for a table game and split without a chain
            entry.

        Example:
            >>> drafter = dojo.drafter(run_chains.indices["rarity.mtg"], 0)
        """
        games = {game for table in tables.splits.values() for game in table.game_ranges}
        missing = sorted(
            f"{game.value}/{split.value}"
            for game in games
            for split in Split
            if (game, split) not in chains
        )
        if missing:
            raise ValueError(f"dojo {name!r} has no chain entry for {missing}")
        self._name = name
        self._tables = tables
        self._shape = shape
        self._columns = dict(columns)
        self._views = dict(views)
        self._chains = dict(chains)
        self._game_balanced = game_balanced
        self._seed = seed
        self._name_key = zlib.crc32(name.encode("utf-8"))
        bounds = [b for b in row_bounds.values() if len(b)]
        self._min_rows = max(1, min((int(b.min()) for b in bounds), default=1))
        self._max_rows = max((int(b.max()) for b in bounds), default=0)

    @property
    def bounds(self) -> ExampleBounds:
        """See StepDrafter: METRIC_BOUNDS."""
        return METRIC_BOUNDS

    @property
    def min_rows_per_example(self) -> int:
        """See StepDrafter: the smallest row bound over every split's
        examples, at least 1."""
        return self._min_rows

    @property
    def max_rows_per_example(self) -> int:
        """See StepDrafter: the largest row bound over every split's
        examples (0 for no example)."""
        return self._max_rows

    def training_cursor(self, view: DrafterView, window: int) -> "MetricCursor":
        """See StepDrafter: TRAIN passes keyed by (seed, name, window, pass).

        Example:
            >>> cursor = drafter.training_cursor(dojo.drafter_view(), 0)
        """
        if len(self._resident_ids(view, Split.TRAIN)) == 0:
            raise ValueError(f"dojo {self._name!r} has no TRAIN example to train on")
        return MetricCursor(
            self,
            Split.TRAIN,
            window,
            functools.partial(self._pass_order, view, window),
            ends=False,
        )

    def scoring_pass(
        self,
        view: DrafterView,
        split: Split,
        pass_examples: int,
        generator: np.random.Generator,
    ) -> "MetricCursor":
        """See StepDrafter: generator's permutation of the resident ids,
        cut at pass_examples (as MetricDojo.scoring_orders chose them).

        Example:
            >>> cursor = drafter.scoring_pass(view, Split.VALIDATION, 500, draws.host)
        """
        require_scoring_request(split, pass_examples)
        ids = self._resident_ids(view, split)
        if len(ids):
            ids = ids[generator.permutation(len(ids))[:pass_examples]]
        chosen = PassOrder(ids, None)
        return MetricCursor(
            self, split, SCORING_WINDOW, lambda _pass: chosen, ends=True
        )

    def write_task(
        self, candidates: Candidates[MetricDraw], kept: int, limits: StepLimits
    ) -> MetricDraft:
        """See StepDrafter: the kept examples segment by segment, their
        units and units' examples renumbered across segments, -1 units on
        the padding rows.

        Example:
            >>> draft = drafter.write_task(candidates, fill.examples_kept, limits)
            >>> draft.units.shape
            (1024,)
        """
        result_ids: list[np.ndarray] = []
        units: list[np.ndarray] = []
        unit_examples: list[np.ndarray] = []
        roles: list[np.ndarray] = []
        swaps: list[np.ndarray] = []

        # Validate inputs (a defensive check: the types pair them already)
        draw = _metric_draw_of(candidates)

        # Each segment's kept examples, numbered after the earlier segments'
        unit_base = example_base = cards = 0
        for segment, layout, positions in zip(
            candidates.segments, draw.layouts, draw.positions
        ):
            part = _kept_part(segment, layout, positions, kept)
            result_ids.append(draw.ids[positions[: part.examples]])
            units.append(layout.units[: part.cards] + unit_base)
            unit_examples.append(layout.unit_examples[: part.units] + example_base)
            roles.append(layout.unit_roles[: part.units])
            if draw.swapped is not None:
                swaps.append(draw.swapped[positions[: part.examples]])
            unit_base += part.units
            example_base += part.examples
            cards += part.cards
        units.append(np.full(limits.max_cards - cards, -1, dtype=np.int64))
        return MetricDraft(
            draw.split,
            _joined(result_ids),
            _joined(units),
            _joined(unit_examples),
            _joined(roles),
            None if draw.swapped is None else np.concatenate(swaps).astype(bool),
        )

    def candidates_of(self, split: Split, order: PassOrder) -> Candidates[MetricDraw]:
        """order's examples laid out as candidate segments, one per table
        game holding some of them (at least one segment: the first game's,
        empty, when order is).

        Single consumer is MetricCursor.peek.
        Duplicates MetricDojo._game_layout's lists and layout until 2h.
        Inputs: split (the examples' split; its chain entry), order.
        Output: Candidates[MetricDraw]. Side effects: none.
        Exceptions: none.
        """
        table = self._tables.splits[split]
        ids, swapped = order
        count = len(ids)
        segments: list[CandidateSegment] = []
        layouts: list[ExampleLayout] = []
        positions: list[np.ndarray] = []

        # Each game holding some of the examples: its layout as one segment
        for game, (start, stop) in table.game_ranges.items():
            places = np.flatnonzero((ids >= start) & (ids < stop))
            if len(places) == 0:
                continue
            view = self._views[game](split)
            lists = {
                name: card_lists(
                    self._columns[name], table.inputs[name].gathered(ids[places]), view
                )
                for name in self._shape.input_names
            }
            layout = self._shape.laid_out(
                lists, None if swapped is None else swapped[places]
            )
            segments.append(
                _segment_of(
                    game, layout, places, count, view, self._chains[game, split]
                )
            )
            layouts.append(layout)
            positions.append(places.astype(np.int64))

        # No example: one empty segment, so the candidates still have one
        if not segments:
            game = next(iter(self._views))
            segments.append(
                CandidateSegment.singles(
                    game, _EMPTY, np.zeros(0, dtype=bool), self._chains[game, split]
                )
            )
            layouts.append(ExampleLayout(_EMPTY, None, _EMPTY, _EMPTY, _EMPTY, True))
            positions.append(_EMPTY)
        draw = MetricDraw(split, ids, swapped, tuple(layouts), tuple(positions))
        return Candidates(tuple(segments), METRIC_BOUNDS, draw)

    def _pass_order(self, view: DrafterView, window: int, pass_index: int) -> PassOrder:
        """TRAIN pass pass_index of window over view's resident ids.

        Module-private helper - single consumer is training_cursor's
            passes (MetricCursor).
        Inputs: view, window, pass_index. Output: PassOrder.
        Side effects: none. Exceptions: none.
        """
        rng = np.random.default_rng((self._seed, self._name_key, window, pass_index))
        resident = self._resident_ids(view, Split.TRAIN)
        if self._game_balanced:
            ranges = self._tables.splits[Split.TRAIN].game_ranges.values()
            spans = np.searchsorted(resident, np.array(list(ranges), dtype=np.int64))
            ids = _balanced_ids(resident, spans, len(resident), rng)
        else:
            ids = resident[rng.permutation(len(resident))]
        swapped = None
        if self._shape.flip is not None:
            swapped = rng.random(len(ids)) < 0.5
        return PassOrder(ids, swapped)

    def _resident_ids(self, view: DrafterView, split: Split) -> np.ndarray:
        """view's resident ids of split (every id when it is not a slice).

        Private helper - consumers are the cursor builders and _pass_order.
        Inputs: view, split. Output: int64 [n], sorted. Side effects: none.
        Exceptions: none.
        """
        resident = view.resident.get(split)
        if resident is None:
            return np.arange(self._tables.splits[split].count, dtype=np.int64)
        return resident.astype(np.int64)


class KeptPart(NamedTuple):
    """One segment's share of a step's kept examples: its examples, their
    cards and their units (a prefix of the segment's layout each)."""

    examples: int
    cards: int
    units: int


class MetricCursor:
    """Satisfies ExampleCursor[MetricDraw]: passes of example ids, laid
    out on each peek (module docstring)."""

    def __init__(
        self,
        drafter: MetricDrafter,
        split: Split,
        window: int,
        passes: Callable[[int], PassOrder],
        ends: bool,
    ) -> None:
        """Inputs: drafter (lays the peeks out), split, window, passes (pass
            index -> its order; a pure function), ends (True: one pass,
            then nothing; False: pass after pass).
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> MetricCursor(drafter, Split.TRAIN, 3, passes, ends=False)
        """
        self._drafter = drafter
        self._split = split
        self._window = window
        self._passes = passes
        self._ends = ends
        self._pass_index = 0
        self._position = 0
        self._peeked = 0
        self._cache: dict[int, PassOrder] = {}

    def peek(self, max_examples: int) -> Candidates[MetricDraw]:
        """See ExampleCursor: the next max_examples examples, crossing
        into later passes unless the cursor ends.

        Example:
            >>> cursor.peek(1024).example_count
            1024
        """
        # Validate inputs
        if max_examples < 1:
            raise ValueError(f"a peek asks for >= 1 example, got {max_examples}")

        # The examples from the position on, pass after pass
        order = self._order_from(max_examples)
        return self._drafter.candidates_of(self._split, order)

    def advance(self, used: int) -> None:
        """See ExampleCursor: past used examples, into later passes; the
        next advance needs a new peek.

        Example:
            >>> cursor.advance(fill.examples_kept)
        """
        if not 0 <= used <= self._peeked:
            raise ValueError(f"{used} examples used, {self._peeked} were peeked")
        self._position += used
        while not self._ends and self._position >= len(
            self._pass(self._pass_index).ids
        ):
            self._position -= len(self._pass(self._pass_index).ids)
            self._pass_index += 1
        self._cache = {p: o for p, o in self._cache.items() if p >= self._pass_index}
        self._peeked = 0

    def position(self) -> CursorState:
        """See ExampleCursor. Example: >>> saved = cursor.position()"""
        return CursorState(self._window, self._pass_index, self._position)

    def rewind(self, state: CursorState) -> None:
        """See ExampleCursor: refuses another window's state.

        Example:
            >>> cursor.rewind(saved)
        """
        if state.window != self._window:
            raise ValueError(f"{state} is not of this cursor's window {self._window}")
        self._pass_index = state.pass_index
        self._position = state.position
        self._peeked = 0

    def _order_from(self, count: int) -> PassOrder:
        """The next count examples (fewer at an ending cursor's end), from
        the current pass and the ones after it.

        Private helper - single consumer is peek. Inputs: count (>= 1).
        Output: PassOrder. Side effects: caches the current pass and those
            after it that it read (passes behind the position are
            dropped). Exceptions: none.
        """
        ids: list[np.ndarray] = []
        swaps: list[np.ndarray] = []
        pass_index, position, remaining = self._pass_index, self._position, count

        # The rest of each pass in turn, until count or the end
        while remaining > 0:
            order = self._pass(pass_index)
            taken = slice(position, position + remaining)
            ids.append(order.ids[taken])
            if order.swapped is not None:
                swaps.append(order.swapped[taken])
            remaining -= len(ids[-1])
            if self._ends or len(order.ids) == 0:
                break
            pass_index, position = pass_index + 1, 0
        self._peeked = count - remaining
        return PassOrder(
            _joined(ids), np.concatenate(swaps).astype(bool) if swaps else None
        )

    def _pass(self, pass_index: int) -> PassOrder:
        """Pass pass_index's order, drawn once and cached (a pass dropped from
        the cache is drawn again alike: passes are pure).

            Private helper - consumers are _order_from and advance.
            Inputs: pass_index. Output: PassOrder. Side effects: the cache.
            Exceptions: none.
        """
        result = self._cache.get(pass_index)
        if result is None:
            result = self._passes(pass_index)
            self._cache[pass_index] = result
        return result


def _metric_draw_of(candidates: Candidates[MetricDraw]) -> MetricDraw:
    """candidates' MetricDraw.

    Private helper - single consumer is MetricDrafter.write_task.
    Inputs: candidates. Output: MetricDraw. Side effects: none.
    Exceptions: ValueError when its draw is not a MetricDraw.
    """
    draw = candidates.draw
    if not isinstance(draw, MetricDraw):
        raise ValueError(f"candidates of {type(draw).__name__}, not a metric peek")
    return draw


def _kept_part(
    segment: CandidateSegment, layout: ExampleLayout, positions: np.ndarray, kept: int
) -> KeptPart:
    """The segment's examples among the first kept, their cards and units.

    Private helper - single consumer is MetricDrafter.write_task.
    Inputs: segment, layout (its), positions (its examples' places in the
        peek), kept. Output: KeptPart. Side effects: none.
    Exceptions: none.
    """
    examples = int(np.searchsorted(positions, kept))
    units = int(np.searchsorted(layout.unit_examples, examples))
    return KeptPart(examples, int(segment.example_offsets[kept]), units)


def _balanced_ids(
    resident: np.ndarray, spans: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """count ids of resident, with replacement: a non-empty game span
    uniformly, then an id in it uniformly (vectorized).

    Private helper - single consumer is MetricDrafter._pass_order.
    Duplicates MetricDojo._balanced_positions until 2h.
    Inputs: resident (sorted int64 ids), spans (int64 [G, 2], each game's
        [start, stop) as positions in resident), count, rng.
    Output: int64 [count]. Side effects: advances rng. Exceptions: none.
    """
    filled = spans[spans[:, 1] > spans[:, 0]]
    picks = rng.integers(0, len(filled), size=count)
    return resident[rng.integers(filled[picks, 0], filled[picks, 1], dtype=np.int64)]


def _joined(parts: list[np.ndarray]) -> np.ndarray:
    """parts concatenated as int64 (empty for none).

    Private helper - single consumer is MetricDrafter.write_task.
    Duplicates metric_dojo._concatenated until 2h.
    Inputs: parts. Output: int64 ndarray. Side effects: none.
    Exceptions: none.
    """
    return np.concatenate(parts).astype(np.int64) if parts else _EMPTY.copy()


def _segment_of(
    game: GameId,
    layout: ExampleLayout,
    places: np.ndarray,
    count: int,
    view: GameView,
    chain_index: int,
) -> CandidateSegment:
    """layout as game's candidate segment among count peeked examples: its
    examples at places, every other example empty.

    Private helper - single consumer is MetricDrafter._candidates_of.
    Inputs: game, layout (game's examples, in peek order), places (their
        places in the peek), count (m), view (its Unknown row: absent
        cards), chain_index. Output: CandidateSegment.
    Side effects: none. Exceptions: none.
    """
    row_examples = places[layout.unit_examples[layout.units]]
    rows_per_example = np.bincount(row_examples, minlength=count)
    offsets = np.concatenate([[0], np.cumsum(rows_per_example)]).astype(np.int64)
    groups = (
        np.ones(len(layout.rows), dtype=np.int64)
        if layout.singletons
        else np.array(layout.group_sizes(), dtype=np.int64)
    )
    copies = None if layout.copies is None else layout.copies.astype(np.float32)
    return CandidateSegment(
        game=game,
        rows=layout.rows.astype(np.int64),
        absent=layout.rows == view.unknown_row,
        example_offsets=offsets,
        group_sizes=groups,
        copies=copies,
        chain_index=chain_index,
    )
