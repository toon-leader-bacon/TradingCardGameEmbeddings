"""MetricDrafter: a metric dojo's host half on the step planner
(planned_dojo.py; plans/step_planner.md, "The dojo / planner split").

Cursors walk example ids in use order. A TRAIN pass is drawn from a
generator keyed by (run seed, dojo, window, pass): a permutation of the
resident ids, or, game-balanced (the default), as many draws with
replacement (a game uniformly among those with resident examples, then
one of its examples); a swapping pair
shape draws each example's swap with it. A scoring pass is one
permutation of the resident ids from the caller's generator, cut at
pass_examples, never swapped. An example's content depends only on its
pass and position, so a rewound cursor peeks the same examples.

A peek lays its examples out by the shape, one candidate segment per
game in table order (example i owns rows only in its game's segment), so
the planner keeps a prefix in cursor order; write_task numbers the kept
examples segment by segment, as the bay holds their cards. A scoring
cursor's window is
SCORING_WINDOW. Its cursors are PassCursors (../pass_cursor.py), each
pass one block (a permutation needs the whole pass).
"""

import functools
from dataclasses import dataclass
from typing import Callable, Mapping, NamedTuple, Sequence

import numpy as np

from src.dojos.resident.metric.example_inputs import GameView, card_lists
from src.dojos.resident.metric.example_shapes import ExampleLayout, ExampleShape
from src.dojos.resident.pass_cursor import PassCursor, PassPlan, place_generator
from src.dojos.resident.planned_dojo import SCORING_WINDOW, ChainIndices, DrafterView
from src.dojos.tensor_tables.columns import InputColumn
from src.dojos.tensor_tables.split_tables import SplitTables
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.step_planning.candidates import (
    CandidateSegment,
    Candidates,
    ExampleBounds,
)
from src.utils.step_planning.step_limits import StepLimits

# Metric dojos take as many examples as fit
METRIC_BOUNDS = ExampleBounds(1, None)

_EMPTY = np.zeros(0, dtype=np.int64)
_EMPTY.flags.writeable = False


class MetricPassPart(NamedTuple):
    """One pass's examples in use order (satisfies PassPart): ids (int64
    [n]) and swapped (bool [n], or None when the shape never swaps or the
    pass is scored)."""

    ids: np.ndarray
    swapped: np.ndarray | None

    @property
    def example_count(self) -> int:
        """See PassPart: n.

        Example:
            >>> MetricPassPart(np.arange(3), None).example_count
            3
        """
        return len(self.ids)

    def sliced(self, start: int, stop: int) -> "MetricPassPart":
        """See PassPart.

        Example:
            >>> MetricPassPart(np.arange(3), None).sliced(1, 3).ids
            array([1, 2])
        """
        swapped = None if self.swapped is None else self.swapped[start:stop]
        return MetricPassPart(self.ids[start:stop], swapped)

    @classmethod
    def joined(cls, parts: Sequence["MetricPassPart"]) -> "MetricPassPart":
        """parts' examples in order (swaps kept when every part has them;
        a cursor's parts all have them or none do).
        Inputs: parts. Output: MetricPassPart. Side effects: none.
        Exceptions: none.

        Example:
            >>> MetricPassPart.joined([order.sliced(0, 1), order.sliced(1, 3)])
        """
        ids = _joined([part.ids for part in parts])
        swapped = None
        if parts and all(part.swapped is not None for part in parts):
            swaps = [part.swapped for part in parts if part.swapped is not None]
            swapped = np.concatenate(swaps).astype(bool)
        return MetricPassPart(ids, swapped)


MetricCursor = PassCursor[MetricPassPart, "MetricDraw"]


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
        count = len(self._resident_ids(view, Split.TRAIN))
        if count == 0:
            raise ValueError(f"dojo {self._name!r} has no TRAIN example to train on")
        plan = PassPlan(count, count, functools.partial(self._pass_order, view))
        candidates_of = functools.partial(self.candidates_of, Split.TRAIN)
        return PassCursor(plan, window, candidates_of, ends=False)

    def scoring_pass(
        self,
        view: DrafterView,
        split: Split,
        pass_examples: int,
        generator: np.random.Generator,
    ) -> "MetricCursor":
        """See StepDrafter: generator's permutation of the resident ids,
        cut at pass_examples (each example at most once).

        Example:
            >>> cursor = drafter.scoring_pass(view, Split.VALIDATION, 500, generator)
        """
        count = self._tables.splits[split].count
        ids = view.scoring_ids(split, count, pass_examples, generator)
        plan = PassPlan.whole(MetricPassPart(ids, None))
        candidates_of = functools.partial(self.candidates_of, split)
        return PassCursor(plan, SCORING_WINDOW, candidates_of, ends=True)

    def write_task(
        self, candidates: Candidates[MetricDraw], kept: int, limits: StepLimits
    ) -> MetricDraft:
        """See StepDrafter: the kept examples segment by segment, their
        units and units' examples renumbered across segments, -1 units on
        the padding rows. Exceptions: StepDrafter's, and ValueError for an
        all-singleton draft whose bay row r is not unit r.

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
        all_units = _joined(units)
        if all(layout.singletons for layout in draw.layouts):
            _require_rows_are_units(all_units, cards)
        return MetricDraft(
            draw.split,
            _joined(result_ids),
            all_units,
            _joined(unit_examples),
            _joined(roles),
            None if draw.swapped is None else np.concatenate(swaps).astype(bool),
        )

    def candidates_of(
        self, split: Split, parts: Sequence[MetricPassPart]
    ) -> Candidates[MetricDraw]:
        """parts' examples, in order, laid out as candidate segments, one
        per table game holding some of them (at least one segment: the
        first game's, empty, when there is no example).

        Consumers are the cursors (bound to split).
        Inputs: split (the examples' split; its chain entry), parts (a
            peek's slices). Output: Candidates[MetricDraw].
        Side effects: none. Exceptions: none.
        """
        table = self._tables.splits[split]
        ids, swapped = MetricPassPart.joined(parts)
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

    def _pass_order(
        self, view: DrafterView, window: int, pass_index: int, block_index: int
    ) -> MetricPassPart:
        """TRAIN pass pass_index of window over view's resident ids (its
        one block).

        Private helper - single consumer is training_cursor's PassPlan.
        Inputs: view, window, pass_index, block_index (always 0).
        Output: MetricPassPart. Side effects: none. Exceptions: none.
        """
        rng = place_generator(self._seed, self._name, window, pass_index)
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
        return MetricPassPart(ids, swapped)

    def _resident_ids(self, view: DrafterView, split: Split) -> np.ndarray:
        """view's resident ids of split (every id when it is not a slice).

        Private helper - consumers are training_cursor and _pass_order.
        Inputs: view, split. Output: int64 [n], sorted. Side effects: none.
        Exceptions: none.
        """
        return view.ids_of(split, self._tables.splits[split].count)


class KeptPart(NamedTuple):
    """One segment's share of a step's kept examples: its examples, their
    cards and their units (a prefix of the segment's layout each)."""

    examples: int
    cards: int
    units: int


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
    Inputs: resident (sorted int64 ids), spans (int64 [G, 2], each game's
        [start, stop) as positions in resident), count, rng.
    Output: int64 [count]. Side effects: advances rng. Exceptions: none.
    """
    filled = spans[spans[:, 1] > spans[:, 0]]
    picks = rng.integers(0, len(filled), size=count)
    return resident[rng.integers(filled[picks, 0], filled[picks, 1], dtype=np.int64)]


def _require_rows_are_units(units: np.ndarray, cards: int) -> None:
    """Refuse a singleton draft whose bay row r is not unit r: the card
    reduction takes the bay's first example_count rows as the examples
    (a host-sized slice, so no device mask), which holds only then.

    Private helper - single consumer is MetricDrafter.write_task.
    Inputs: units int64 [B_max], cards (the kept cards).
    Output: None. Side effects: none.
    Exceptions: ValueError when units is not 0..cards-1 then -1.
    """
    expected = np.full(units.shape[0], -1, dtype=np.int64)
    expected[:cards] = np.arange(cards, dtype=np.int64)
    if not np.array_equal(units, expected):
        raise ValueError("a singleton metric draft must hold unit r on bay row r")


def _joined(parts: list[np.ndarray]) -> np.ndarray:
    """parts concatenated as int64 (empty for none).

    Private helper - single consumer is MetricDrafter.write_task.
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

    Private helper - single consumer is MetricDrafter.candidates_of.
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
