"""Tests for StepPlanner, StepBuffers, the candidate types, StepLimits and
FixedCardsCursor."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    FrontierDepth,
)
from src.schema.game_id import GameId, game_at
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.step_planning.candidates import (
    CandidateSegment,
    Candidates,
    ExampleBounds,
)
from src.utils.step_planning.example_cursors import CursorState, FixedCardsCursor
from src.utils.step_planning.forest_shapes import ForestShapes, forest_shapes_of
from src.utils.chunk_mods.selection_forms import RateSelection
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.slot_budget import ReservedExpansion
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import PlannedChain, StepPlanner
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import canonical_batch, two_games

_LIMITS = StepLimits(32, 256)
_SEEDS = np.random.SeedSequence(0)
_EXAMPLES_FIRST = ReservedExpansion(0.0)


def _run(
    tmp_path: Path, kind: ChunkerKind, depths: tuple[FrontierDepth, ...]
) -> tuple[ChunkTables, ForestShapes, StepPlanner]:
    snapshots = {g: f.chunk_snapshot for g, f in two_games(tmp_path, kind).items()}
    tables = ChunkTables.build(snapshots, frozen_encoder(), CPU)
    shapes = forest_shapes_of(snapshots, tables, depths)
    planner = StepPlanner(
        shapes, tuple(PlannedChain(d) for d in depths), _LIMITS, _EXAMPLES_FIRST
    )
    return tables, shapes, planner


def _segment(
    rows: list[int], example_sizes: list[int], game: GameId = GameId.MTG
) -> CandidateSegment:
    offsets = np.concatenate([[0], np.cumsum(example_sizes)]).astype(np.int64)
    return CandidateSegment(
        game=game,
        rows=np.array(rows, dtype=np.int64),
        absent=np.zeros(len(rows), dtype=bool),
        example_offsets=offsets,
        group_sizes=np.array(example_sizes, dtype=np.int64),
        copies=None,
        chain_index=0,
    )


def _slots(bay: StepBuffers, first: int, stop: int) -> slice:
    """The packed slots of cards [first, stop)."""
    return slice(int(bay.card_offsets[first]), int(bay.card_offsets[stop]))


class TestAcceptance:
    """The planned pointers, gathered from the run table, are the
    canonical cards gathered straight from X, slot for slot."""

    @pytest.mark.parametrize(
        "kind, depth",
        [
            (ChunkerKind.FIELD, FIELD_DEPTH),
            (ChunkerKind.TREE, FIELD_DEPTH),
            (ChunkerKind.TREE, ROOT_DEPTH),
            (ChunkerKind.WHOLE_CARD, ROOT_DEPTH),
        ],
    )
    def test_planned_cards_are_the_canonical_cards(
        self, tmp_path: Path, kind: ChunkerKind, depth: FrontierDepth
    ) -> None:
        tables, _, planner = _run(tmp_path, kind, (depth,))
        files = two_games(tmp_path, kind)
        bay = StepBuffers.allocate(_LIMITS, 1, pinned=False)

        for game, chunks in tables.games.items():
            rows = np.arange(chunks.card_count)
            fill = planner.plan(FixedCardsCursor(game, rows, 0).peek(32), _SEEDS, bay)
            snapshot = files[game].chunk_snapshot
            batch = canonical_batch(tables, snapshot, torch.from_numpy(rows), depth)

            n, slots = batch.card_count, batch.slot_count
            ids = bay.chunk_ids[:slots].long()
            assert fill.examples_kept == n
            assert torch.equal(bay.card_offsets[: n + 1], batch.card_offsets)
            assert torch.equal(tables.run_table[ids].float(), batch.vectors)
            assert torch.equal(bay.weights[:slots], batch.weights)
            assert torch.equal(tables.run_chunk_key_ids[ids], batch.key_ids)
            assert not bay.weights[slots:].any()
            assert (bay.card_offsets[n:] == slots).all()


class TestCut:
    def test_the_longest_example_prefix_within_b_max(self, tmp_path: Path) -> None:
        _, _, planner = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        bay = StepBuffers.allocate(_LIMITS, 1, pinned=False)
        sizes = [10, 10, 10, 10]  # 40 cards; B_max is 32
        segment = _segment([1 + i % 4 for i in range(40)], sizes)

        fill = planner.plan(
            Candidates((segment,), ExampleBounds(1, None), None), _SEEDS, bay
        )

        assert (fill.examples_kept, fill.examples_peeked, fill.cards) == (3, 4, 30)
        assert bay.absent[30:].all() and not bay.absent[:30].any()
        assert bay.group_ids[:30].tolist() == [0] * 10 + [1] * 10 + [2] * 10
        assert (bay.group_ids[30:] == -1).all() and (bay.rows[30:] == -1).all()

    def test_max_examples_caps_the_cut(self, tmp_path: Path) -> None:
        _, _, planner = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        bay = StepBuffers.allocate(_LIMITS, 1, pinned=False)
        segment = _segment(list(range(6)), [2, 2, 2])

        fill = planner.plan(
            Candidates((segment,), ExampleBounds(1, 2), None), _SEEDS, bay
        )

        assert fill.examples_kept == 2

    def test_fewer_than_min_examples_fitting_is_refused(self, tmp_path: Path) -> None:
        _, _, planner = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        bay = StepBuffers.allocate(_LIMITS, 1, pinned=False)
        segment = _segment([i % 12 for i in range(40)], [20, 20])

        with pytest.raises(ValueError, match="drafter's 2 examples take 40 cards"):
            planner.plan(Candidates((segment,), ExampleBounds(2, 2), None), _SEEDS, bay)

    def test_a_short_last_peek_is_admitted_below_min_examples(
        self, tmp_path: Path
    ) -> None:
        _, _, planner = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        bay = StepBuffers.allocate(_LIMITS, 1, pinned=False)
        segment = _segment([0, 1], [2])

        fill = planner.plan(
            Candidates((segment,), ExampleBounds(4, 4), None), _SEEDS, bay
        )

        assert fill.examples_kept == 1


class TestLayout:
    @pytest.mark.parametrize("gundam_chain, gundam_selected", [(0, True), (1, False)])
    def test_segments_share_an_entrys_mask_by_their_chains(
        self, tmp_path: Path, gundam_chain: int, gundam_selected: bool
    ) -> None:
        snapshots = {
            g: f.chunk_snapshot
            for g, f in two_games(tmp_path, ChunkerKind.FIELD).items()
        }
        tables = ChunkTables.build(snapshots, frozen_encoder(), CPU)
        shapes = forest_shapes_of(snapshots, tables, (FIELD_DEPTH,))
        every = ((RateSelection(1.0), 0),)
        chains = (
            PlannedChain(FIELD_DEPTH, vector_selections=every),
            PlannedChain(FIELD_DEPTH),
        )
        planner = StepPlanner(shapes, chains, _LIMITS, _EXAMPLES_FIRST)
        bay = StepBuffers.allocate(_LIMITS, 2, pinned=False, vector_mods=1)
        mtg = _segment([0, 1], [1, 1])
        gundam = _segment([0, 1], [1, 1], GameId.GUNDAM)
        gundam = dataclasses.replace(gundam, chain_index=gundam_chain)

        planner.plan(
            Candidates((mtg, gundam), ExampleBounds(1, None), None), _SEEDS, bay
        )

        real = bay.weights > 0
        mask = bay.vector_selections[0]
        mtg_slots, gundam_slots = _slots(bay, 0, 2), _slots(bay, 2, 4)
        rest = slice(gundam_slots.stop, None)
        assert torch.equal(mask[mtg_slots], real[mtg_slots])
        assert torch.equal(mask[gundam_slots], real[gundam_slots] & gundam_selected)
        assert not mask[rest].any()

    def test_two_segments_back_to_back(self, tmp_path: Path) -> None:
        tables, shapes, planner = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        bay = StepBuffers.allocate(_LIMITS, 2, pinned=False)
        mtg = _segment([0, 1, 2], [2, 1])
        gundam = CandidateSegment(
            game=GameId.GUNDAM,
            rows=np.array([1, 2, 3], dtype=np.int64),
            absent=np.array([False, True, False]),
            example_offsets=np.array([0, 1, 3], dtype=np.int64),
            group_sizes=np.array([1, 2], dtype=np.int64),
            copies=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            chain_index=0,
        )

        planner.plan(
            Candidates((mtg, gundam), ExampleBounds(1, None), None), _SEEDS, bay
        )

        assert bay.segment_count.item() == 2
        assert bay.segment_bounds[:3].tolist() == [0, 3, 6]
        assert [game_at(int(g)) for g in bay.segment_games[:2]] == [
            GameId.MTG,
            GameId.GUNDAM,
        ]
        assert bay.group_ids[:6].tolist() == [0, 0, 1, 2, 3, 3]
        assert bay.copies[:6].tolist() == [1, 1, 1, 1, 2, 3]
        assert bay.absent[:6].tolist() == [False] * 4 + [True, False]
        assert bay.card_offsets[4] == bay.card_offsets[5]  # absent: no slot
        gundam_start = tables.chunk_starts[GameId.GUNDAM]
        third = _slots(bay, 3, 4)
        real = bay.chunk_ids[third][bay.weights[third] > 0]
        assert (real >= gundam_start).all()
        assert (bay.chunk_ids[_slots(bay, 0, 3)] < gundam_start).all()
        assert (bay.chunk_ids[_slots(bay, 6, 6).stop :] == shapes.pad_id).all()

    def test_a_smaller_step_leaves_no_trace_of_a_larger_one(
        self, tmp_path: Path
    ) -> None:
        _, shapes, planner = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        bay = StepBuffers.allocate(_LIMITS, 1, pinned=False)
        planner.plan(
            FixedCardsCursor(GameId.MTG, np.arange(12), 0).peek(32), _SEEDS, bay
        )

        planner.plan(
            FixedCardsCursor(GameId.MTG, np.arange(3), 0).peek(32), _SEEDS, bay
        )

        assert bay.absent[3:].all() and (bay.rows[3:] == -1).all()
        end = _slots(bay, 0, 3).stop
        assert (bay.card_offsets[3:] == end).all()
        assert not bay.weights[end:].any()
        assert (bay.chunk_ids[end:] == shapes.pad_id).all()
        assert bay.segment_bounds[:2].tolist() == [0, 3]

    @pytest.mark.parametrize("row", [-1, 13])  # 12 cards and the Unknown row
    def test_a_row_outside_its_game_is_refused(self, tmp_path: Path, row: int) -> None:
        _, _, planner = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        bay = StepBuffers.allocate(_LIMITS, 1, pinned=False)

        with pytest.raises(ValueError, match="rows outside"):
            planner.plan(
                FixedCardsCursor(GameId.MTG, np.array([row]), 0).peek(1), _SEEDS, bay
            )

    def test_the_unknown_row_is_absent_whatever_the_drafter_says(
        self, tmp_path: Path
    ) -> None:
        tables, _, planner = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        bay = StepBuffers.allocate(_LIMITS, 1, pinned=False)
        unknown = tables.chunks_of(GameId.MTG).unknown_row
        rows = np.array([unknown, unknown + 1])

        planner.plan(FixedCardsCursor(GameId.MTG, rows, 0).peek(2), _SEEDS, bay)

        assert bay.absent[:2].tolist() == [True, False]

    def test_buffers_of_other_limits_are_refused(self, tmp_path: Path) -> None:
        _, _, planner = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        bay = StepBuffers.allocate(StepLimits(16, 128), 1, pinned=False)

        with pytest.raises(ValueError, match="buffers are for"):
            planner.plan(
                Candidates((_segment([0], [1]),), ExampleBounds(1, None), None),
                _SEEDS,
                bay,
            )

    def test_widest_card_is_the_widest_base_card(self, tmp_path: Path) -> None:
        _, shapes, planner = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))

        assert planner.widest_card(0) == shapes.widest_card(FIELD_DEPTH)
        assert planner.example_slots == _LIMITS.max_slots


class TestTypes:
    @pytest.mark.parametrize("cards, slots", [(0, 1), (2, 0)])
    def test_limits_are_refused(self, cards: int, slots: int) -> None:
        with pytest.raises(ValueError):
            StepLimits(cards, slots)

    def test_negative_vector_mods_are_refused(self) -> None:
        with pytest.raises(ValueError, match="vector_mods"):
            StepBuffers.allocate(_LIMITS, 1, pinned=False, vector_mods=-1)

    def test_the_peek_is_capped_by_rows_and_slots(self, tmp_path: Path) -> None:
        _, shapes, _ = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        narrowest = shapes.narrowest_card(FIELD_DEPTH)

        def peek(cards: int, slots: int, rows: int) -> int:
            limits = StepLimits(cards, slots)
            chains = (PlannedChain(FIELD_DEPTH),)
            return StepPlanner(
                shapes, chains, limits, _EXAMPLES_FIRST
            ).examples_to_peek(rows)

        assert peek(1024, 1024 * 40 * narrowest, 40) == 25
        assert peek(8, 256, 40) == 1
        assert peek(1024, 10 * narrowest, 1) == 10
        with pytest.raises(ValueError, match=">= 1 row"):
            peek(8, 256, 0)

    @pytest.mark.parametrize("low, high", [(0, None), (3, 2)])
    def test_bounds_are_refused(self, low: int, high: int | None) -> None:
        with pytest.raises(ValueError):
            ExampleBounds(low, high)

    def test_a_group_spanning_two_examples_is_refused(self) -> None:
        with pytest.raises(ValueError, match="spans two examples"):
            CandidateSegment(
                game=GameId.MTG,
                rows=np.arange(4, dtype=np.int64),
                absent=np.zeros(4, dtype=bool),
                example_offsets=np.array([0, 2, 4], dtype=np.int64),
                group_sizes=np.array([1, 2, 1], dtype=np.int64),
                copies=None,
                chain_index=0,
            )

    def test_segments_of_different_example_counts_are_refused(self) -> None:
        with pytest.raises(ValueError, match="hold"):
            Candidates(
                (_segment([0, 1], [1, 1]), _segment([0], [1])),
                ExampleBounds(1, None),
                None,
            )

    def test_a_prefix_keeps_whole_groups(self) -> None:
        segment = _segment(list(range(6)), [2, 1, 3])

        kept = segment.prefix(2)

        assert kept.rows.tolist() == [0, 1, 2]
        assert kept.group_sizes.tolist() == [2, 1]
        assert kept.example_offsets.tolist() == [0, 2, 3]


class TestFixedCardsCursor:
    def test_peek_advance_rewind_and_end(self) -> None:
        cursor = FixedCardsCursor(GameId.MTG, np.arange(5), 0)

        assert cursor.peek(3).segments[0].rows.tolist() == [0, 1, 2]
        cursor.advance(2)
        saved = cursor.position()
        assert saved == CursorState(0, 0, 2)
        assert cursor.peek(10).segments[0].rows.tolist() == [2, 3, 4]
        cursor.advance(3)
        assert cursor.peek(10).example_count == 0

        cursor.rewind(saved)
        assert cursor.peek(1).segments[0].rows.tolist() == [2]

    def test_bad_moves_are_refused(self) -> None:
        cursor = FixedCardsCursor(GameId.MTG, np.arange(5), 0)

        with pytest.raises(ValueError):
            cursor.advance(6)
        with pytest.raises(ValueError):
            cursor.rewind(CursorState(1, 0, 0))
        with pytest.raises(ValueError):
            cursor.peek(0)


class TestSlotBudget:
    def test_slots_bind_before_cards(self, tmp_path: Path) -> None:
        tables, shapes, _ = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        rows = list(range(1, 9))
        cards = shapes.cards_of(GameId.MTG, np.array(rows))
        widths = shapes.pointers_at(FIELD_DEPTH, cards).lengths
        # Room for the first three cards' slots, no more
        limits = StepLimits(32, int(widths[:3].sum()))
        planner = StepPlanner(
            shapes, (PlannedChain(FIELD_DEPTH),), limits, _EXAMPLES_FIRST
        )
        bay = StepBuffers.allocate(limits, 1, pinned=False)

        fill = planner.plan(
            Candidates((_segment(rows, [1] * 8),), ExampleBounds(1, None), None),
            _SEEDS,
            bay,
        )

        assert (fill.examples_kept, fill.cards, fill.slots_left) == (3, 3, 0)
        assert fill.examples_topped_up == 0 and fill.expansions_refused == 0
        assert bay.card_offsets[:4].tolist() == [0, *np.cumsum(widths[:3]).tolist()]

    def test_the_peek_is_priced_across_segments(self, tmp_path: Path) -> None:
        _, shapes, planner = _run(tmp_path, ChunkerKind.FIELD, (FIELD_DEPTH,))
        bay = StepBuffers.allocate(_LIMITS, 2, pinned=False)
        mtg = _segment([1, 2, 3], [1, 1, 1])
        gundam = _segment([1, 2, 3], [1, 1, 1], GameId.GUNDAM)

        fill = planner.plan(
            Candidates((mtg, gundam), ExampleBounds(1, None), None), _SEEDS, bay
        )

        mtg_slots = shapes.pointers_at(
            FIELD_DEPTH, shapes.cards_of(GameId.MTG, mtg.rows)
        )
        gundam_slots = shapes.pointers_at(
            FIELD_DEPTH, shapes.cards_of(GameId.GUNDAM, gundam.rows)
        )
        used = int(mtg_slots.lengths.sum() + gundam_slots.lengths.sum())
        assert (fill.examples_kept, fill.cards) == (3, 6)
        assert fill.slots_left == _LIMITS.max_slots - used
