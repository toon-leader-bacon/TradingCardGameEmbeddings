"""Tests for the contrastive drafters (contrastive_drafting.py): TRAIN
cursors keyed by window and place, rewinds across passes, resident
slices, scoring passes that end (and an empty one), the drafted task;
and every style's planned task scoring as its order does given the same
rows (the old order path with its shuffle fixed)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.dojos.resident.contrastive import pooled_units_style
from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.contrastive.contrastive_drafting import (
    TRAINING_BLOCK_EXAMPLES,
    ContrastiveDrafter,
)
from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    ContrastiveStyleKind,
    DeckPositivesSpec,
)
from src.dojos.resident.contrastive.contrastive_style import (
    ContrastiveOrder,
    ContrastivePeek,
)
from src.dojos.resident.contrastive.deck_positives import DeckPositives
from src.dojos.resident.contrastive.group_layouts import (
    CardInContextsLayout,
    CrossSliceCardLayout,
    MissingCardLayout,
    SliceMatchLayout,
)
from src.dojos.resident.contrastive.neighbour_tables import neighbour_tables_of
from src.dojos.resident.contrastive.odd_one_out_style import OddOneOutStyle
from src.dojos.resident.contrastive.pair_objectives import (
    InfoNceObjective,
    TeacherKlObjective,
)
from src.dojos.resident.contrastive.pooled_units_style import PooledUnitsStyle
from src.dojos.resident.contrastive.positive_source import BlockDraw, PositiveLayout
from src.dojos.resident.contrastive.single_card_style import SingleCardStyle
from src.dojos.resident.contrastive.teacher_neighbour_positives import (
    TeacherNeighbourPositives,
)
from src.dojos.resident.head_reset_policy import NeverReset
from src.dojos.resident.planned_dojo import SCORING_WINDOW, PlannedDojo
from src.dojos.resident.stage_tier import DojoPart, ExampleSlice, StageTier
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_mods.staged_chain import EMPTY_CHAIN
from src.utils.step_planning.candidates import Candidates
from src.utils.step_planning.step_limits import StepLimits
from tests.dojos.resident.contrastive.contrastive_fakes import (
    DECKS,
    EMBEDDING_DIM,
    GENERATOR,
    build_context,
)
from tests.dojos.resident.contrastive.teacher_fakes import teacher_of, views_of
from tests.dojos.tensor_tables.deck_table_fakes import HOLDOUT
from tests.encoder_model.chunked.chunk_fakes import CPU

MTG_DECKS = DeckSourceId.main(GameId.MTG)
CHAINS = {(GameId.MTG, split): index for index, split in enumerate(Split)}
LIMITS = StepLimits.padded(24, 4)


def deck_dojo(
    tmp_path: Path,
    style: ContrastiveStyleKind = ContrastiveStyleKind.SINGLE_CARD,
    per_group: int = 2,
) -> ContrastiveDojo[Any]:
    """A decks dojo of style over the contrastive fake context."""
    spec = ContrastiveDojoSpec(
        name=f"decks.{style.value}",
        game=GameId.MTG,
        augmentation=None,
        head_reset=NeverReset(),
        positives=DeckPositivesSpec(),
        per_group=per_group,
        style=style,
    )
    dojo = spec.built(build_context(tmp_path))
    assert isinstance(dojo, ContrastiveDojo)
    return dojo


def _drafter(dojo: ContrastiveDojo[Any], seed: int = 0) -> ContrastiveDrafter:
    return dojo.drafter(CHAINS, seed)


def _peek(dojo: ContrastiveDojo[Any], window: int, count: int) -> ContrastiveOrder:
    cursor = _drafter(dojo).training_cursor(dojo.drafter_view(), window)
    return _order(cursor.peek(count))


def _order(candidates: Candidates[ContrastivePeek]) -> ContrastiveOrder:
    return candidates.draw.order


class TestTrainingCursor:
    def test_a_peek_is_one_segment_of_k_rows_per_example(self, tmp_path: Path) -> None:
        dojo = deck_dojo(tmp_path)
        cursor = _drafter(dojo).training_cursor(dojo.drafter_view(), 0)

        candidates = cursor.peek(5)

        (segment,) = candidates.segments
        assert dojo.example_count(Split.TRAIN) == 2
        assert segment.example_offsets.tolist() == [0, 2, 4, 6, 8, 10]
        assert segment.group_sizes.tolist() == [1] * 10
        assert segment.chain_index == CHAINS[GameId.MTG, Split.TRAIN]
        assert candidates.bounds.max_examples is None
        for row in _order(candidates).rows.tolist():
            assert row[0] != row[1]
            assert any(set(row) <= set(deck) for deck in DECKS[:2])

    def test_a_pass_is_keyed_by_its_window(self, tmp_path: Path) -> None:
        dojo = deck_dojo(tmp_path)

        first, again = _peek(dojo, 3, 64), _peek(dojo, 3, 64)
        other = _peek(dojo, 4, 64)

        assert np.array_equal(first.rows, again.rows)
        assert not np.array_equal(first.rows, other.rows)

    def test_a_rewind_across_passes_peeks_the_same_examples(
        self, tmp_path: Path
    ) -> None:
        dojo = deck_dojo(tmp_path)
        cursor = _drafter(dojo).training_cursor(dojo.drafter_view(), 0)
        # A pass of two decks rounds up to one block
        cursor.peek(TRAINING_BLOCK_EXAMPLES - 3)
        cursor.advance(TRAINING_BLOCK_EXAMPLES - 3)
        saved = cursor.position()
        ahead = _order(cursor.peek(8)).rows

        # Into pass 1: pass 0's block leaves the cache
        cursor.peek(8)
        cursor.advance(8)
        assert cursor.position().pass_index == 1
        cursor.rewind(saved)

        assert np.array_equal(_order(cursor.peek(8)).rows, ahead)

    def test_a_train_slice_draws_only_its_decks(self, tmp_path: Path) -> None:
        dojo = deck_dojo(tmp_path)
        dojo.move_to(
            StageTier.DEVICE,
            frozenset(DojoPart),
            {DojoPart.TRAIN_TABLES: ExampleSlice(0, 1)},
        )
        resident = dojo.drafter_view().resident[Split.TRAIN]
        assert resident is not None and len(resident) == 1

        order = _peek(dojo, 0, 32)

        assert set(order.example_ids.tolist()) == set(resident.tolist())

    def test_the_task_is_the_kept_prefix(self, tmp_path: Path) -> None:
        dojo = deck_dojo(tmp_path)
        drafter = _drafter(dojo)
        candidates = drafter.training_cursor(dojo.drafter_view(), 0).peek(12)

        draft = drafter.write_task(candidates, 7, LIMITS)

        assert draft.split is Split.TRAIN and draft.max_cards == 24
        assert np.array_equal(draft.order.rows, _order(candidates).rows[:7])

    def test_the_dojo_is_planned(self, tmp_path: Path) -> None:
        dojo = deck_dojo(tmp_path)

        assert isinstance(dojo, PlannedDojo)
        with pytest.raises(ValueError, match="no chain entry"):
            dojo.drafter({(GameId.MTG, Split.TRAIN): 0}, 0)


class TestScoringPass:
    def test_a_pass_ends_after_its_examples(self, tmp_path: Path) -> None:
        dojo = deck_dojo(tmp_path)
        cursor = _drafter(dojo).scoring_pass(
            dojo.drafter_view(), Split.VALIDATION, 10, np.random.default_rng(0)
        )

        first = cursor.peek(10)
        cursor.advance(1)
        after = cursor.peek(10)

        assert _order(first).example_count == 1
        assert cursor.position().window == SCORING_WINDOW
        assert _order(after).rows.shape == (0, 2)
        assert after.segments[0].example_count == 0

    def test_an_empty_split_peeks_an_empty_segment(self, tmp_path: Path) -> None:
        dojo = deck_dojo(tmp_path)
        view = dojo.drafter_view()
        empty = type(view)({**view.resident, Split.TEST: np.zeros(0, np.int64)})
        drafter = _drafter(dojo)
        cursor = drafter.scoring_pass(empty, Split.TEST, 10, np.random.default_rng(0))

        candidates = cursor.peek(4)

        assert candidates.segments[0].example_count == 0
        assert drafter.write_task(candidates, 0, LIMITS).order.example_count == 0

    def test_train_is_never_a_scoring_pass(self, tmp_path: Path) -> None:
        dojo = deck_dojo(tmp_path)
        with pytest.raises(ValueError):
            _drafter(dojo).scoring_pass(
                dojo.drafter_view(), Split.TRAIN, 0, np.random.default_rng(0)
            )


def _embeddings(count: int) -> torch.Tensor:
    return torch.randn(count, EMBEDDING_DIM, generator=torch.Generator().manual_seed(1))


def _block_rows(source: DeckPositives, count: int) -> tuple[np.ndarray, np.ndarray]:
    """count TRAIN example ids and their host block rows."""
    ids = np.random.default_rng(5).integers(0, source.example_count(Split.TRAIN), count)
    host = source.host_positives()
    return ids, host.block_of(Split.TRAIN, ids, np.random.default_rng(6)).rows


class TestPlannedLosses:
    def test_single_card_scores_as_its_order(self, tmp_path: Path) -> None:
        context = build_context(tmp_path)
        chunks = context.tables.chunks_of(GameId.MTG)
        source = DeckPositives(
            context.deck_tables.table_of(MTG_DECKS), chunks.pad_row + 1, 2, CPU
        )
        style = SingleCardStyle(chunks, PositiveLayout.CLIQUE, InfoNceObjective())
        ids, rows = _block_rows(source, 5)
        embeddings = _embeddings(12)

        old = style.order_of(
            BlockDraw(torch.from_numpy(rows)), 12, EMPTY_CHAIN, GENERATOR
        )
        task = style.device_task(ContrastiveOrder(ids, rows), 12, None)

        expected = style.loss(embeddings, old, 0.1)
        planned = style.task_loss(embeddings, task, 0.1)
        assert torch.equal(task.positives, old.task.positives)
        assert torch.equal(task.ignored, old.task.ignored)
        assert planned.value == pytest.approx(float(expected.value))
        assert planned.baseline == pytest.approx(float(expected.baseline))

    def test_teacher_kl_stars_score_as_their_order(self, tmp_path: Path) -> None:
        context = build_context(tmp_path)
        cards = context.card_snapshots[GameId.MTG]
        tables = neighbour_tables_of(
            views_of(teacher_of(cards, zero_rows=(9,))), cards, HOLDOUT, 2, True
        )
        source = TeacherNeighbourPositives(
            GameId.MTG,
            tables,
            cards.card_count,
            3,
            CPU,
            weighted_draw=False,
            weighted_positives=True,
        )
        chunks = context.tables.chunks_of(GameId.MTG)
        style = SingleCardStyle(chunks, PositiveLayout.STAR, TeacherKlObjective())
        host = source.host_positives()
        ids = np.array([0, 1, 0], dtype=np.int64)
        block = host.block_of(Split.TRAIN, ids, np.random.default_rng(0))
        targets = source.device_targets(Split.TRAIN)
        assert targets is not None
        rows = torch.from_numpy(block.rows)
        weights = None if block.weights is None else torch.from_numpy(block.weights)
        embeddings = _embeddings(12)

        old = style.order_of(
            BlockDraw(rows, weights, targets[rows]), 12, EMPTY_CHAIN, GENERATOR
        )
        task = style.device_task(
            ContrastiveOrder(ids, block.rows, block.weights), 12, targets
        )

        expected = style.loss(embeddings, old, 0.1)
        assert style.task_loss(embeddings, task, 0.1).value == pytest.approx(
            float(expected.value)
        )

    @pytest.mark.parametrize(
        "layout, per_group",
        [
            (MissingCardLayout(), 3),
            (CrossSliceCardLayout(), 2),
            (SliceMatchLayout(), 2),
            (CardInContextsLayout(), 3),
        ],
    )
    def test_group_layouts_score_as_their_order(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        layout: Any,
        per_group: int,
    ) -> None:
        context = build_context(tmp_path)
        chunks = context.tables.chunks_of(GameId.MTG)
        source = DeckPositives(
            context.deck_tables.table_of(MTG_DECKS), chunks.pad_row + 1, per_group, CPU
        )
        style = PooledUnitsStyle(chunks, layout)
        ids, rows = _block_rows(source, 3)
        host = style.host_layout(per_group)
        budget = 3 * host.rows_per_example + 2
        embeddings = _embeddings(budget)
        # The order path with its shuffle fixed, so both lay out the same rows
        monkeypatch.setattr(
            pooled_units_style, "shuffled_block_rows", lambda rows, generator: rows
        )

        old = style.order_of(
            BlockDraw(torch.from_numpy(rows)), budget, EMPTY_CHAIN, GENERATOR
        )
        arranged = rows[:, layout.example_columns(per_group)]
        task = style.device_task(ContrastiveOrder(ids, arranged), budget, None)

        expected = style.loss(embeddings, old, 0.1)
        planned = style.task_loss(embeddings, task, 0.1)
        assert host.group_sizes == layout.example_groups(per_group)
        assert planned.value == pytest.approx(float(expected.value))
        assert planned.baseline == pytest.approx(float(expected.baseline))

    def test_odd_one_out_intruders_are_clean_and_placed(self, tmp_path: Path) -> None:
        context = build_context(tmp_path)
        chunks = context.tables.chunks_of(GameId.MTG)
        source = DeckPositives(
            context.deck_tables.table_of(MTG_DECKS), chunks.pad_row + 1, 2, CPU
        )
        style = OddOneOutStyle(chunks, source)
        host = source.host_positives()
        ids = np.random.default_rng(2).integers(0, 2, 64)
        generator = np.random.default_rng(3)
        block = host.block_of(Split.TRAIN, ids, generator)

        order = style.host_layout(2).laid_out(block, ids, generator)

        assert order.intruders is not None and order.rows.shape == (64, 3)
        places, valid = order.intruders
        intruders = order.rows[np.arange(64), places]
        held = source.host_membership().holds(
            host.usable[Split.TRAIN][ids], intruders[:, None]
        )[:, 0]
        assert valid.any() and not held[valid].any()
        for row, place, drawn in zip(order.rows.tolist(), places, block.rows.tolist()):
            rest = row[:place] + row[place + 1 :]
            assert sorted(rest) == sorted(drawn)
        task = style.device_task(order, 200, None)
        assert task.width == 3 and task.valid.sum() == valid.sum()

    def test_a_lone_example_has_no_intruder(self, tmp_path: Path) -> None:
        context = build_context(tmp_path)
        chunks = context.tables.chunks_of(GameId.MTG)
        source = DeckPositives(
            context.deck_tables.table_of(MTG_DECKS), chunks.pad_row + 1, 2, CPU
        )
        host = source.host_positives()
        ids = np.array([0], dtype=np.int64)
        generator = np.random.default_rng(0)
        block = host.block_of(Split.TRAIN, ids, generator)

        order = (
            OddOneOutStyle(chunks, source)
            .host_layout(2)
            .laid_out(block, ids, generator)
        )

        assert order.intruders is not None
        assert not order.intruders.valid.any()
