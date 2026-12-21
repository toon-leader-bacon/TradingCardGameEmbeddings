"""MetricDojo: a ResidentDojo predicting a metric's label through a
MetricHead (Bridge: its tables, an example shape, a readout, its
DojoChains).

Orders are built on the host from the split's example tables: the
examples are drawn (TRAIN: uniformly with replacement from the resident
labels, the whole split or the resident slice's ids, by default
game-balanced: a game uniformly among those with resident TRAIN
examples, then an example of it, so a slice holding few of a game's
examples draws those often; scoring: a fixed permutation of the split,
cut at max_examples), packed in draw order while their row bounds fit
the budget (example_inputs.row_bounds), sorted by id (so by game), and
laid out by the shape as one segment per game; absent rows fill the
rest. The labels live on the device (one table per split, moved by
DojoPart, TRAIN possibly as a slice); the loss gathers them by the
task's label_rows. The example tables stay on the host, so a slice
saves only label bytes.
"""

import functools
from typing import Any, Iterator, Mapping, NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from src.dojos.resident.metric.example_inputs import GameView, card_lists, row_bounds
from src.dojos.resident.metric.example_shapes import ExampleLayout, OptionsShape
from src.dojos.resident.metric.metric_drafting import MetricDraft, MetricDrafter
from src.dojos.resident.metric.metric_head import MetricHead
from src.dojos.resident.metric.metric_recipes import MetricKnobs, MetricRecipe
from src.dojos.resident.metric.metric_task import LabelTensors, MetricTask
from src.dojos.resident.metric.option_novelty import OptionNovelty, option_novelty_of
from src.dojos.resident.dojo_chains import DojoChains
from src.dojos.resident.orders import (
    CardOrder,
    CardSegment,
    DojoLoss,
    Groups,
    Singletons,
    StepDraws,
    filled_segments,
)
from src.dojos.resident.planned_dojo import ChainIndices, DrafterView
from src.dojos.resident.resident_dojo import ResidentFootprint, require_scoring_request
from src.dojos.resident.split_tensors import SplitTensors
from src.dojos.resident.table_slicers import RowSlicer
from src.dojos.resident.stage_tier import (
    NO_SLICES,
    DojoPart,
    ExampleSlice,
    PartSlices,
    StageTier,
)
from src.dojos.tensor_tables.columns import InputColumn
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable
from src.dojos.tensor_tables.input_tables import ExampleLabels
from src.dojos.tensor_tables.split_tables import ExampleTable, SplitTables
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.utils.chunk_inputs.game_chunks import GameChunks
from src.utils.device_copy import pinned_host_tensor

# Rows (by bound) per block when card_rows_used expands a split's inputs
_COVERAGE_BLOCK_ROWS = 1 << 22


class GameParts(NamedTuple):
    """One game's parts a metric dojo lays orders out with: its X (for
    the Unknown row and absent rows) and, per deck input, the deck table
    it reads."""

    chunks: GameChunks
    deck_tables: Mapping[str, DeckTable]


class MetricDojo:
    """Satisfies ResidentDojo[MetricTask] and PlannedDojo[MetricTask,
    MetricDraft]."""

    def __init__(
        self,
        name: str,
        holdout: HoldoutSpec,
        recipe: MetricRecipe,
        tables: SplitTables,
        head: MetricHead[Any],
        chains: DojoChains,
        games: Mapping[GameId, GameParts],
        knobs: MetricKnobs,
    ) -> None:
        """Inputs: name, holdout (the run's), recipe (declaration and
            shape), tables (every split's, of games only), head (CPU),
            chains, games (at least one; every table game's parts),
            knobs (game_balanced is read here).
        Output: none. Side effects: pins the labels on the host (when the
            games' device is a GPU); computes every split's row bounds.
        Exceptions: ValueError for no games or a table game without parts.

        Example:
            >>> MetricDojo("card_average.mtg", holdout, recipe, tables, head, chains, games, knobs)
        """
        _require_parts(name, tables, games)
        self._name = name
        self._holdout = holdout
        self._shape = recipe.shape
        self._columns: dict[str, InputColumn] = {
            column.name: column for column in recipe.declaration.inputs
        }
        self._tables = tables
        self._head = head
        self._chains = chains
        self._games = dict(games)
        self._game_balanced = knobs.game_balanced
        self._device = next(iter(games.values())).chunks.device
        self._labels = SplitTensors(
            {
                split: _label_tensors(table.labels, self._device)
                for split, table in tables.splits.items()
            },
            self._device,
            # Labels share the example tables' ids; a slice gathers both
            RowSlicer(frozenset({"values", "mask"})),
        )
        self._bounds = {split: self._row_bounds_of(split) for split in Split}

    @property
    def name(self) -> str:
        """See ResidentDojo."""
        return self._name

    @property
    def holdout(self) -> HoldoutSpec:
        """See ResidentDojo."""
        return self._holdout

    def train_order(self, budget: int, draws: StepDraws) -> CardOrder[MetricTask]:
        """See ResidentDojo: drawn TRAIN examples packed into budget, the
        TRAIN chain on every real row; a swapping pair shape swaps each
        example with probability 1/2.

        Exceptions: ValueError with no TRAIN example, or when the first
            drawn example alone exceeds budget.

        Example:
            >>> dojo.train_order(1024, draws).size
            1024
        """
        if self.example_count(Split.TRAIN) == 0:
            raise ValueError(f"dojo {self._name!r} has no TRAIN example to train on")

        # Candidates: at most one per row; swaps for a swapping shape
        candidates = self._drawn_ids(Split.TRAIN, budget, draws.host)
        swapped = None
        if self._shape.flip is not None:
            swapped = draws.host.random(len(candidates)) < 0.5
        order = self._order_of(Split.TRAIN, candidates, swapped, budget)
        if order.examples == 0:
            raise ValueError(
                f"dojo {self._name!r}: a budget of {budget} rows cannot hold one "
                f"example of {int(self._bounds[Split.TRAIN][candidates[0]])} rows"
            )
        return order

    def scoring_orders(
        self, split: Split, budget: int, max_examples: int, draws: StepDraws
    ) -> Iterator[CardOrder[MetricTask]]:
        """See ResidentDojo: a fixed permutation of split's resident
        examples (its slice's when one is), cut at max_examples, packed
        order by order (task chain only, no swaps). Checked before the
        first order: split, max_examples.

        Example:
            >>> sum(o.examples for o in dojo.scoring_orders(Split.VALIDATION, 1024, 500, draws))
            500
        """
        require_scoring_request(split, max_examples)
        count = self.example_count(split)
        if count == 0:
            return iter(())
        resident = self._labels.resident_ids(split)
        ids = np.arange(count, dtype=np.int64) if resident is None else resident
        chosen = ids[draws.host.permutation(len(ids))[:max_examples]]
        return self._scoring_orders(split, chosen, budget)

    def loss(self, embeddings: Tensor, order: CardOrder[MetricTask]) -> DojoLoss:
        """See ResidentDojo: the order's labels (flipped where swapped)
        through the head.

        Example:
            >>> dojo.loss(embeddings, order).value.shape
            torch.Size([])
        """
        return self.task_loss(embeddings, order.task)

    def task_loss(self, embeddings: Tensor, task: MetricTask) -> DojoLoss:
        """See PlannedDojo: task's labels (flipped where swapped) through
        the head.

        Example:
            >>> dojo.task_loss(embeddings, dojo.device_task(draft)).value.shape
            torch.Size([])
        """
        labels = self._labels.of(task.split)
        values = labels.values[task.label_rows]
        mask = None if labels.mask is None else labels.mask[task.label_rows]
        if task.swapped is not None and self._shape.flip is not None:
            values = self._shape.flip.flipped(values, task.swapped)
        return self._head.loss(embeddings, task, LabelTensors(values, mask))

    def drafter(self, chains: ChainIndices, seed: int) -> MetricDrafter:
        """See PlannedDojo: a MetricDrafter over the dojo's host tables,
        row bounds and game views.

        Example:
            >>> drafter = dojo.drafter(run_chains.indices[dojo.name], plan.seed)
        """
        # Views from each game's Unknown row and deck tables alone: the
        # drafter never reaches the dojo or X
        views = {
            game: functools.partial(
                GameView,
                unknown_row=parts.chunks.unknown_row,
                deck_tables=parts.deck_tables,
            )
            for game, parts in self._games.items()
        }
        return MetricDrafter(
            self._name,
            self._tables,
            self._shape,
            self._columns,
            views,
            self._bounds,
            chains,
            game_balanced=self._game_balanced,
            seed=seed,
        )

    def drafter_view(self) -> DrafterView:
        """See PlannedDojo: each split's resident label ids.

        Example:
            >>> dojo.drafter_view().resident[Split.TRAIN]
        """
        return DrafterView({split: self._labels.resident_ids(split) for split in Split})

    def device_task(self, draft: MetricDraft) -> MetricTask:
        """See PlannedDojo: draft's arrays on the device, each example's
        label row from the residency now.

        Example:
            >>> dojo.device_task(draft).example_count
            512
        """
        swapped = draft.swapped
        return MetricTask(
            draft.split,
            self._on_device(draft.example_ids),
            self._on_device(draft.units),
            self._on_device(draft.unit_examples),
            self._on_device(draft.unit_roles),
            None if swapped is None else torch.as_tensor(swapped).to(self._device),
            self._on_device(self._labels.resident_rows(draft.split, draft.example_ids)),
        )

    def head(self) -> nn.Module | None:
        """See ResidentDojo: its MetricHead."""
        return self._head

    def reset_head(self) -> None:
        """See ResidentDojo: MetricHead.reset_parameters."""
        self._head.reset_parameters()

    def chains(self) -> DojoChains:
        """See ResidentDojo: its games' chains."""
        return self._chains

    def deck_sources(self) -> frozenset[DeckSourceId]:
        """See ResidentDojo: its tables' deck sources."""
        return frozenset(
            source
            for by_game in self._tables.deck_sources.values()
            for source in by_game.values()
        )

    def footprint(self) -> ResidentFootprint:
        """See ResidentDojo: its device labels per part, its head's
        parameter count (the example tables stay on the host)."""
        tables = self._labels.footprint()
        return tables._replace(head_parameters=self._head.parameter_count())

    def slice_bytes(self, part: DojoPart, example_slice: ExampleSlice) -> int:
        """See ResidentDojo: the slice's labels (the example tables stay on
        the host).

        Example:
            >>> dojo.slice_bytes(DojoPart.TRAIN_TABLES, ExampleSlice(0, 1000))
            4000
        """
        return self._labels.slice_bytes(part, example_slice)

    def move_to(
        self,
        tier: StageTier,
        parts: frozenset[DojoPart],
        slices: PartSlices = NO_SLICES,
    ) -> None:
        """See ResidentDojo: labels by part (a sliced part as its slice);
        HEAD in place (Module.to). A sliced split's orders then draw from
        the slice's ids.

        Example:
            >>> dojo.move_to(StageTier.DEVICE, frozenset(DojoPart),
            ...              {DojoPart.TRAIN_TABLES: ExampleSlice(0, 512)})
        """
        self._labels.move_to(tier, parts, slices)
        if DojoPart.HEAD in parts:
            device = self._device if tier is StageTier.DEVICE else torch.device("cpu")
            self._head.to(device)

    def example_count(self, split: Split) -> int:
        """See ResidentDojo: the split's table's count."""
        return self._tables.splits[split].count

    def option_novelty(
        self, split: Split, novel_rows: Mapping[GameId, np.ndarray]
    ) -> OptionNovelty | None:
        """The split's option choice novelty baseline (option_novelty.py),
        when the dojo picks among options; None otherwise or when no
        example's answer is a non-TRAIN option.

        Inputs: split; novel_rows (per table game, bool over its card
            rows: VALIDATION or TEST tier). Output: OptionNovelty or None.
        Side effects: none.
        Exceptions: as option_novelty_of.

        Example:
            >>> dojo.option_novelty(Split.VALIDATION, novel_rows).accuracy
            0.31
        """
        if not isinstance(self._shape, OptionsShape):
            return None
        return option_novelty_of(
            self._tables.splits[split], self._shape.options, novel_rows
        )

    def card_rows_used(self, split: Split) -> Mapping[GameId, np.ndarray]:
        """See ResidentDojo: per game, every card row the shape's inputs
        of a split's example read (deck entries visible on the split; the
        Unknown row never counts; a declaration input the shape does not
        lay out is not read).

        Example:
            >>> dojo.card_rows_used(Split.TRAIN)[GameId.MTG].sum()
            8021
        """
        table = self._tables.splits[split]
        result: dict[GameId, np.ndarray] = {}

        # Each game's examples, in blocks of bounded rows
        for game, parts in self._games.items():
            used = np.zeros(parts.chunks.card_count, dtype=bool)
            start, stop = table.game_ranges.get(game, (0, 0))
            view = self._view_of(split, game)
            for ids in _row_capped_blocks(self._bounds[split], start, stop):
                for name in self._shape.input_names:
                    column = self._columns[name]
                    lists = card_lists(column, table.inputs[name].gathered(ids), view)
                    used[lists.card_rows] = True
            used[parts.chunks.unknown_row] = False
            result[game] = used
        return result

    def _scoring_orders(
        self, split: Split, chosen: np.ndarray, budget: int
    ) -> Iterator[CardOrder[MetricTask]]:
        """Orders over chosen until every one is placed.

        Private helper - single caller is scoring_orders.
        Inputs: split, chosen (ids, in scoring order), budget.
        Output: generator. Side effects: copies to the device.
        Exceptions: ValueError for an example alone over budget.
        """
        while len(chosen):
            order = self._order_of(split, chosen, None, budget)
            if order.examples == 0:
                raise ValueError(
                    f"dojo {self._name!r}: a budget of {budget} rows cannot hold a "
                    f"{split.value} example of {int(self._bounds[split][chosen[0]])} rows"
                )
            chosen = chosen[order.examples :]
            yield order

    def _drawn_ids(
        self, split: Split, count: int, rng: np.random.Generator
    ) -> np.ndarray:
        """count example ids of split, with replacement, from its resident
        labels (the whole split, or the resident slice's ids): uniform, or
        a game uniformly among those with resident examples, then an
        example of it.

        Private helper - single caller is train_order.
        Inputs: split, count (>= 1), rng. Output: int64 [count].
        Side effects: advances rng. Exceptions: none.
        """
        table = self._tables.splits[split]
        resident = self._labels.resident_ids(split)
        spans = np.array([[0, table.count]], dtype=np.int64)
        if self._game_balanced:
            spans = np.array(list(table.game_ranges.values()), dtype=np.int64)

        # Spans as positions in the resident ids (ids themselves when whole)
        if resident is not None:
            spans = np.searchsorted(resident, spans).astype(np.int64)
        positions = _balanced_positions(spans, count, rng)
        return positions if resident is None else resident[positions]

    def _order_of(
        self,
        split: Split,
        candidates: np.ndarray,
        swapped: np.ndarray | None,
        budget: int,
    ) -> CardOrder[MetricTask]:
        """The order of candidates' longest prefix whose row bounds fit
        budget (its examples: how many it took).

        Private helper - callers are train_order and _scoring_orders.
        Inputs: split, candidates (int64 ids), swapped (bool, as
            candidates, or None), budget.
        Output: CardOrder of size budget (0 examples: absent rows only).
        Side effects: copies rows and task data to the device.
        Exceptions: none.
        """
        taken = int(
            np.searchsorted(np.cumsum(self._bounds[split][candidates]), budget, "right")
        )
        sort = np.argsort(candidates[:taken], kind="stable")
        ids = candidates[:taken][sort]
        flips = None if swapped is None else swapped[:taken][sort]

        # One segment per game; units and examples numbered across them
        segments: list[CardSegment] = []
        units, unit_examples, roles = [], [], []
        unit_base = example_base = 0
        for game, span in _games_of_ids(self._tables.splits[split], ids):
            layout = self._game_layout(
                split, game, ids[span], None if flips is None else flips[span]
            )
            segments.append(self._segment_of(game, layout, split))
            units.append(layout.units + unit_base)
            unit_examples.append(layout.unit_examples + example_base)
            roles.append(layout.unit_roles)
            unit_base += len(layout.unit_examples)
            example_base += span.stop - span.start
        padding_game = segments[-1].game if segments else next(iter(self._games))
        filled = filled_segments(
            self._games[padding_game].chunks, tuple(segments), budget
        )
        padding = budget - sum(segment.size for segment in segments)
        units.append(np.full(padding, -1, dtype=np.int64))

        task = MetricTask(
            split,
            self._on_device(ids),
            self._on_device(np.concatenate(units)),
            self._on_device(_concatenated(unit_examples)),
            self._on_device(_concatenated(roles)),
            None if flips is None else torch.as_tensor(flips).to(self._device),
            self._on_device(self._labels.resident_rows(split, ids)),
        )
        return CardOrder(filled, taken, task)

    def _game_layout(
        self, split: Split, game: GameId, ids: np.ndarray, swapped: np.ndarray | None
    ) -> ExampleLayout:
        """The shape's layout of game's examples ids on split.

        Private helper - single caller is _order_of.
        Inputs: split, game, ids (sorted, all game's), swapped.
        Output: ExampleLayout. Side effects: none. Exceptions: none.
        """
        view = self._view_of(split, game)
        table = self._tables.splits[split]
        lists = {
            name: card_lists(
                self._columns[name], table.inputs[name].gathered(ids), view
            )
            for name in self._shape.input_names
        }
        return self._shape.laid_out(lists, swapped)

    def _segment_of(
        self, game: GameId, layout: ExampleLayout, chain_split: Split
    ) -> CardSegment:
        """layout as one segment of game under chain_split's chain.

        Private helper - single caller is _order_of.
        Inputs: game, layout, chain_split. Output: CardSegment (device).
        Side effects: copies to the device. Exceptions: none.
        """
        rows = self._on_device(layout.rows)
        copies = None
        if layout.copies is not None:
            copies = torch.as_tensor(layout.copies, dtype=torch.float32).to(
                self._device
            )
        grouping = Singletons() if layout.singletons else Groups(layout.group_sizes())
        return CardSegment(
            game, rows, self._chains.chain_for(game, chain_split), grouping, copies
        )

    def _row_bounds_of(self, split: Split) -> np.ndarray:
        """Every example of split's row bound (the shape's inputs summed).

        Private helper - single caller is __init__.
        Inputs: split. Output: int64 [count]. Side effects: none.
        Exceptions: none.
        """
        table = self._tables.splits[split]
        result = np.zeros(table.count, dtype=np.int64)
        for game, (start, stop) in table.game_ranges.items():
            ids = np.arange(start, stop, dtype=np.int64)
            view = self._view_of(split, game)
            for name in self._shape.input_names:
                inputs = table.inputs[name].gathered(ids)
                result[start:stop] += row_bounds(self._columns[name], inputs, view)
        return result

    def _view_of(self, split: Split, game: GameId) -> GameView:
        """game's GameView on split.

        Private helper - callers are the layout and bound helpers.
        Inputs: split, game. Output: GameView. Side effects: none.
        Exceptions: none.
        """
        parts = self._games[game]
        return GameView(split, parts.chunks.unknown_row, parts.deck_tables)

    def _on_device(self, values: np.ndarray) -> Tensor:
        """int64 values on the dojo's device.

        Private helper - callers are the order builders.
        Inputs: values. Output: int64 Tensor. Side effects: one copy.
        Exceptions: none.
        """
        return torch.as_tensor(np.asarray(values, dtype=np.int64)).to(self._device)


def _require_parts(
    name: str, tables: SplitTables, games: Mapping[GameId, GameParts]
) -> None:
    """Raise unless there are games and every table game has its parts.

    Private helper - single caller is MetricDojo.__init__.
    Inputs: name, tables, games. Output: none. Side effects: none.
    Exceptions: ValueError naming the dojo.
    """
    if not games:
        raise ValueError(f"dojo {name!r} needs at least one game")
    missing = {
        game for table in tables.splits.values() for game in table.game_ranges
    } - set(games)
    if missing:
        raise ValueError(
            f"dojo {name!r} has examples of {sorted(missing)} but no parts"
        )


def _label_tensors(labels: ExampleLabels, device: torch.device) -> LabelTensors:
    """labels as host tensors (pinned for a GPU device).

    Private helper - single caller is MetricDojo.__init__.
    Inputs: labels, device. Output: LabelTensors. Side effects: may pin.
    Exceptions: none.
    """
    mask = None if labels.mask is None else pinned_host_tensor(labels.mask, device)
    return LabelTensors(pinned_host_tensor(labels.values, device), mask)


def _balanced_positions(
    spans: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """count positions, with replacement: a non-empty span uniformly,
    then a position in it uniformly.

    Private helper - single caller is MetricDojo._drawn_ids.
    Inputs: spans (int64 [S, 2], [start, stop) each; one non-empty at
        least: the caller's check), count, rng. Output: int64 [count].
    Side effects: advances rng. Exceptions: none.
    """
    filled = spans[spans[:, 1] > spans[:, 0]]
    picks = rng.integers(0, len(filled), size=count)
    return rng.integers(filled[picks, 0], filled[picks, 1], dtype=np.int64)


def _games_of_ids(table: ExampleTable, ids: np.ndarray) -> list[tuple[GameId, slice]]:
    """The sorted ids' slice of each game, in table order.

    Private helper - single caller is MetricDojo._order_of.
    Inputs: table, ids (sorted int64). Output: list of (game, slice).
    Side effects: none. Exceptions: none.
    """
    result = []
    for game, (start, stop) in table.game_ranges.items():
        low, high = np.searchsorted(ids, [start, stop])
        if high > low:
            result.append((game, slice(int(low), int(high))))
    return result


def _row_capped_blocks(
    bounds: np.ndarray, start: int, stop: int
) -> Iterator[np.ndarray]:
    """The ids [start, stop) in consecutive blocks of about
    _COVERAGE_BLOCK_ROWS bounded rows each (at least one id per block).

    Private helper - single caller is MetricDojo.card_rows_used.
    Inputs: bounds (the split's), start, stop. Output: generator of int64
        id arrays. Side effects: none. Exceptions: none.
    """
    totals = np.cumsum(bounds[start:stop])
    first = 0
    while first < stop - start:
        reached = totals[first - 1] if first else 0
        last = int(np.searchsorted(totals, reached + _COVERAGE_BLOCK_ROWS, "right"))
        last = max(last, first + 1)
        yield np.arange(start + first, start + last, dtype=np.int64)
        first = last


def _concatenated(parts: list[np.ndarray]) -> np.ndarray:
    """parts joined, or an empty int64 array for none.

    Private helper - callers are MetricDojo._order_of.
    Inputs: parts. Output: int64 ndarray. Side effects: none.
    Exceptions: none.
    """
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
