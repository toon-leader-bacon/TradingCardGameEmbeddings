"""MetricDojo: a ResidentDojo predicting a metric's label through a
MetricHead (Bridge: its tables, an example shape, a readout, its
DojoChains).

Its drafter (metric_drafting.py) draws and lays out the examples on the
host from the split's example tables (TRAIN: by default game-balanced
draws with replacement; scoring: a permutation of the resident
examples). The labels live on the device (one table per split, moved by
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
from src.dojos.resident.metric.example_shapes import OptionsShape, SingleCardShape
from src.dojos.resident.metric.metric_drafting import MetricDraft, MetricDrafter
from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.metric.metric_head import MetricHead
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.dojos.resident.metric.metric_lessons import MetricLessonWriter
from src.dojos.resident.metric.metric_serving import MetricCardServer
from src.dojos.resident.metric.metric_recipes import MetricKnobs, MetricRecipe
from src.dojos.resident.metric.metric_task import LabelTensors, MetricTask
from src.dojos.resident.metric.option_novelty import OptionNovelty, option_novelty_of
from src.dojos.resident.dojo_chains import DojoChains
from src.dojos.resident.dojo_loss import DojoLoss
from src.dojos.resident.planned_dojo import ChainIndices, DrafterView
from src.dojos.resident.resident_dojo import ResidentFootprint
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
from src.dojos.tensor_tables.split_tables import SplitTables
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.utils.chunk_inputs.game_chunks import GameChunks
from src.utils.device_copy import pinned_host_tensor
from src.utils.task_staging import TaskCopier

# Rows (by bound) per block when card_rows_used expands a split's inputs
_COVERAGE_BLOCK_ROWS = 1 << 22


class GameParts(NamedTuple):
    """One game's parts a metric dojo lays steps out with: its X (for
    the Unknown row and absent rows) and, per deck input, the deck table
    it reads."""

    chunks: GameChunks
    deck_tables: Mapping[str, DeckTable]


class MetricDojo:
    """Satisfies ResidentDojo[MetricTask, MetricDraft]."""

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
        self._masked = recipe.masked is not None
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

    def task_loss(self, embeddings: Tensor, task: MetricTask) -> DojoLoss:
        """See PlannedDojo: task's labels (flipped where swapped) through
        the head.

        Example:
            >>> dojo.task_loss(embeddings, dojo.device_task(draft, copier)).value.shape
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

    def head_shape(self) -> HeadShape:
        """The dojo's head shape: its readout's and reduction's class
        names, every head parameter's shape, the readout's settings, the
        label's answer shape and dtype (TRAIN's host labels); unscoped.

        Inputs: none. Output: HeadShape. Side effects: none.
        Exceptions: none.

        Example:
            >>> dojo.head_shape().grader
            'RegressionReadout'
        """
        values = self._tables.splits[Split.TRAIN].labels.values
        return HeadShape.of_head(
            type(self._head.readout).__name__,
            type(self._head.reduction).__name__,
            self._head,
            self._head.readout.settings(),
            tuple(values.shape[1:]),
            torch.from_numpy(values[:0]).dtype,
            scoped=False,
        )

    def lesson_writer(self, scopes: ScopeNumbering) -> MetricLessonWriter:
        """A MetricLessonWriter over the dojo's head shape, example shape
        and host tables; its reads the shape's lesson_width of them.

        Inputs: scopes (the run's; unread: a metric head shape is
            unscoped, the parameter keeps one writer call for every dojo).
        Output: MetricLessonWriter. Side effects: none.
        Exceptions: as ExampleShape.lesson_width.

        Example:
            >>> dojo.lesson_writer(scopes).reads
            1
        """
        reads = self._shape.lesson_width(self._tables)
        return MetricLessonWriter(self.head_shape(), self._shape, self._tables, reads)

    def card_server(self) -> MetricCardServer | None:
        """Its CardServer for serving from a step's cards: a single-card
        shape without masked fields serves (`../card_examples.py`); any
        other shape, or a masked-field recipe (it reads only cards masked
        for it), does not.

        Inputs: none. Output: MetricCardServer or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> dojo.card_server() is None
            False
        """
        if self._masked or not isinstance(self._shape, SingleCardShape):
            return None
        return MetricCardServer(self.head_shape(), self._tables, self._shape.input)

    def drafter_view(self) -> DrafterView:
        """See PlannedDojo: each split's resident label ids.

        Example:
            >>> dojo.drafter_view().resident[Split.TRAIN]
        """
        return DrafterView({split: self._labels.resident_ids(split) for split in Split})

    def device_task(self, draft: MetricDraft, copier: TaskCopier) -> MetricTask:
        """See PlannedDojo: draft's arrays on the device, each example's
        label row from the residency now.

        Example:
            >>> dojo.device_task(draft, copier).example_count
            512
        """
        swapped = draft.swapped
        label_rows = self._labels.resident_rows(draft.split, draft.example_ids)
        return MetricTask(
            draft.split,
            _int64_on_device(draft.units, copier),
            _int64_on_device(draft.unit_examples, copier),
            _int64_on_device(draft.unit_roles, copier),
            (
                None
                if swapped is None
                else copier.on_device(np.asarray(swapped, dtype=np.bool_))
            ),
            _int64_on_device(label_rows, copier),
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
        HEAD in place (Module.to). A sliced split's cursors then draw from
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

        Private helper - callers are card_rows_used and _row_bounds_of.
        Inputs: split, game. Output: GameView. Side effects: none.
        Exceptions: none.
        """
        parts = self._games[game]
        return GameView(split, parts.chunks.unknown_row, parts.deck_tables)


def _int64_on_device(values: np.ndarray, copier: TaskCopier) -> Tensor:
    """values as int64 on the device, through copier.

    Private helper - single consumer is MetricDojo.device_task.
    Inputs: values, copier (the step's). Output: int64 Tensor.
    Side effects: one copy. Exceptions: none.
    """
    return copier.on_device(np.asarray(values, dtype=np.int64))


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
