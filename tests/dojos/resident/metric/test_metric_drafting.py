"""Tests for MetricDrafter and MetricCursor: passes keyed by place, rewind,
scoring passes, candidate segments and the task written for a kept
prefix."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.metric.metric_drafting import MetricDraft, MetricDrafter
from src.dojos.resident.planned_dojo import SCORING_WINDOW, DrafterView
from src.dojos.resident.stage_tier import DojoPart, ExampleSlice, StageTier
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.step_planning.example_cursors import CursorState
from src.utils.step_planning.step_limits import StepLimits
from src.utils.task_staging import DirectTaskCopier
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MTG,
    MetricFixture,
    card_dojo,
    deck_dojo,
    drafter_of,
    embeddings,
    pair_dojo,
    two_game_dojo,
)

_COPIES = DirectTaskCopier(torch.device("cpu"))
LIMITS = StepLimits.padded(16, 8)


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


def _drafter(dojo: MetricDojo, seed: int = 0) -> MetricDrafter:
    return drafter_of(dojo, seed)


def _ids(cursor, count: int) -> list[int]:  # type: ignore[no-untyped-def]
    return cursor.peek(count).draw.ids.tolist()


class TestTrainingCursor:
    def test_passes_are_keyed_by_place(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        view = dojo.drafter_view()

        one = _drafter(dojo).training_cursor(view, 2)
        two = _drafter(dojo).training_cursor(view, 2)
        other = _drafter(dojo).training_cursor(view, 3)

        assert _ids(one, 20) == _ids(two, 20)
        assert _ids(one, 20) != _ids(other, 20)

    def test_a_rewind_peeks_the_same_examples(self, fixture: MetricFixture) -> None:
        cursor = _drafter(card_dojo(fixture)).training_cursor(
            card_dojo(fixture).drafter_view(), 0
        )
        cursor.peek(5)
        cursor.advance(3)
        saved = cursor.position()
        ahead = _ids(cursor, 7)

        cursor.peek(9)
        cursor.advance(9)
        cursor.rewind(saved)

        assert _ids(cursor, 7) == ahead

    def test_peeks_cross_passes_and_advance_follows(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture, game_balanced=False)
        count = dojo.example_count(Split.TRAIN)
        cursor = _drafter(dojo).training_cursor(dojo.drafter_view(), 0)

        first = _ids(cursor, count)
        crossing = _ids(cursor, count + 2)
        cursor.peek(count + 2)
        cursor.advance(count + 2)

        # A uniform pass is a permutation of the TRAIN ids
        assert sorted(first) == list(range(count))
        assert crossing[:count] == first
        assert cursor.position() == CursorState(0, 1, 2)

    def test_a_train_slice_is_walked_alone(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        dojo.move_to(
            StageTier.DEVICE,
            frozenset(DojoPart),
            {DojoPart.TRAIN_TABLES: ExampleSlice(0, 3)},
        )
        resident = dojo.drafter_view().resident[Split.TRAIN]
        assert resident is not None

        ids = _ids(_drafter(dojo).training_cursor(dojo.drafter_view(), 0), 30)

        assert set(ids) <= set(resident.tolist())

    def test_a_rewind_to_another_window_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        cursor = _drafter(dojo).training_cursor(dojo.drafter_view(), 4)

        with pytest.raises(ValueError, match="window 4"):
            cursor.rewind(CursorState(5, 0, 0))

    def test_a_rewind_into_a_dropped_pass_peeks_the_same_examples(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        count = dojo.example_count(Split.TRAIN)
        cursor = _drafter(dojo).training_cursor(dojo.drafter_view(), 0)
        cursor.peek(count - 2)
        cursor.advance(count - 2)
        saved = cursor.position()
        ahead = _ids(cursor, 6)

        # Into pass 1: pass 0 leaves the cache
        cursor.peek(3)
        cursor.advance(3)
        assert cursor.position().pass_index == 1
        cursor.rewind(saved)

        assert _ids(cursor, 6) == ahead

    def test_a_second_advance_needs_a_new_peek(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        cursor = _drafter(dojo).training_cursor(dojo.drafter_view(), 0)
        cursor.peek(5)
        cursor.advance(3)

        with pytest.raises(ValueError, match="2 examples used, 0"):
            cursor.advance(2)

    def test_advancing_past_the_peek_is_refused(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        cursor = _drafter(dojo).training_cursor(dojo.drafter_view(), 0)
        cursor.peek(2)

        with pytest.raises(ValueError, match="3 examples used, 2"):
            cursor.advance(3)

    def test_no_train_example_is_refused(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        empty = DrafterView({Split.TRAIN: np.zeros(0, dtype=np.int64)})

        with pytest.raises(ValueError, match="no TRAIN example"):
            _drafter(dojo).training_cursor(empty, 0)


class TestScoringPass:
    def test_it_chooses_a_fixed_cut_of_the_split_and_ends(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        view = dojo.drafter_view()
        again = _drafter(dojo).scoring_pass(
            view, Split.VALIDATION, 3, np.random.default_rng(0)
        )
        cursor = _drafter(dojo).scoring_pass(
            view, Split.VALIDATION, 3, np.random.default_rng(0)
        )

        peeked = cursor.peek(10)
        cursor.advance(peeked.example_count)

        ids = peeked.draw.ids.tolist()
        assert len(set(ids)) == 3 and set(ids) <= set(range(4))
        assert again.peek(10).draw.ids.tolist() == ids
        assert cursor.peek(10).example_count == 0
        assert cursor.position().window == SCORING_WINDOW

    def test_train_is_refused(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        with pytest.raises(ValueError, match="not TRAIN"):
            _drafter(dojo).scoring_pass(
                dojo.drafter_view(), Split.TRAIN, 3, np.random.default_rng(0)
            )


class TestCandidatesAndTask:
    def test_single_cards_are_singles_of_their_rows(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        cursor = _drafter(dojo).scoring_pass(
            dojo.drafter_view(), Split.VALIDATION, 10, np.random.default_rng(0)
        )

        candidates = cursor.peek(10)

        (segment,) = candidates.segments
        assert segment.example_offsets.tolist() == list(range(len(segment.rows) + 1))
        assert segment.group_sizes.tolist() == [1] * len(segment.rows)
        assert not segment.absent.any()

    def test_decks_are_groups_with_the_unknown_row_absent(
        self, fixture: MetricFixture
    ) -> None:
        dojo = deck_dojo(fixture)
        cursor = _drafter(dojo).training_cursor(dojo.drafter_view(), 0)

        (segment,) = cursor.peek(3).segments

        assert np.diff(segment.example_offsets).tolist() == segment.group_sizes.tolist()
        unknown = fixture.context.tables.chunks_of(MTG).unknown_row
        assert segment.absent.tolist() == (segment.rows == unknown).tolist()

    def test_the_task_numbers_the_kept_prefix_and_pads(
        self, fixture: MetricFixture
    ) -> None:
        dojo = deck_dojo(fixture)
        drafter = _drafter(dojo)
        candidates = drafter.training_cursor(dojo.drafter_view(), 0).peek(3)
        kept_cards = int(candidates.segments[0].example_offsets[2])

        draft = drafter.write_task(candidates, 2, LIMITS)

        assert isinstance(draft, MetricDraft)
        assert draft.example_ids.tolist() == candidates.draw.ids[:2].tolist()
        assert draft.units.shape == (LIMITS.max_cards,)
        assert (draft.units[kept_cards:] == -1).all()
        assert draft.unit_examples.tolist() == [0, 1]

    def test_pairs_swap_on_train_and_the_task_keeps_the_swaps(
        self, fixture: MetricFixture
    ) -> None:
        dojo = pair_dojo(fixture)
        drafter = _drafter(dojo)
        candidates = drafter.training_cursor(dojo.drafter_view(), 0).peek(4)

        draft = drafter.write_task(candidates, 4, StepLimits.padded(64, 8))

        assert draft.swapped is not None
        assert draft.swapped.tolist() == candidates.draw.swapped[:4].tolist()
        assert draft.unit_roles.tolist() == [0, 1] * 4

    def test_the_device_task_reads_label_rows_from_the_residency(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        drafter = _drafter(dojo)
        candidates = drafter.training_cursor(dojo.drafter_view(), 0).peek(4)

        draft = drafter.write_task(candidates, 4, LIMITS)
        task = dojo.device_task(draft, _COPIES)

        assert task.label_rows.tolist() == draft.example_ids.tolist()
        assert task.units.shape == (LIMITS.max_cards,)

    def test_a_two_game_peek_is_one_segment_per_game_in_cursor_order(
        self, fixture: MetricFixture
    ) -> None:
        dojo = two_game_dojo(fixture)
        drafter = _drafter(dojo)
        candidates = drafter.training_cursor(dojo.drafter_view(), 0).peek(12)
        draw = candidates.draw
        kept = 7

        draft = drafter.write_task(candidates, kept, StepLimits.padded(64, 8))

        # Example i has rows only in its own game's segment
        assert {segment.game for segment in candidates.segments} == {
            MTG,
            GameId.GUNDAM,
        }
        # The peek mixes the games (a game's places are not one run)
        assert any((np.diff(places) > 1).any() for places in draw.positions)
        kept_rows = []
        for segment, places in zip(candidates.segments, draw.positions):
            rows = np.diff(segment.example_offsets)
            assert (rows[np.setdiff1d(np.arange(12), places)] == 0).all()
            kept_rows.append(rows[places[places < kept]])
        # The kept prefix, segment by segment, its units numbered across
        expected = np.concatenate([draw.ids[p[p < kept]] for p in draw.positions])
        assert draft.example_ids.tolist() == expected.tolist()
        assert draft.unit_examples.tolist() == list(range(kept))
        per_unit = np.concatenate(kept_rows)
        real = draft.units[: per_unit.sum()]
        assert real.tolist() == np.repeat(np.arange(kept), per_unit).tolist()
        assert (draft.units[per_unit.sum() :] == -1).all()

    def test_label_rows_are_positions_in_the_train_slice(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        dojo.move_to(
            StageTier.DEVICE,
            frozenset(DojoPart),
            {DojoPart.TRAIN_TABLES: ExampleSlice(1, 3)},
        )
        resident = dojo.drafter_view().resident[Split.TRAIN]
        assert resident is not None
        drafter = _drafter(dojo)
        candidates = drafter.training_cursor(dojo.drafter_view(), 0).peek(8)

        draft = drafter.write_task(candidates, 8, LIMITS)
        task = dojo.device_task(draft, _COPIES)

        ids = draft.example_ids
        assert task.label_rows.tolist() == np.searchsorted(resident, ids).tolist()
        assert torch.isfinite(dojo.task_loss(embeddings(16), task).value)

    def test_row_bounds_bound_the_peek(self, fixture: MetricFixture) -> None:
        drafter = _drafter(deck_dojo(fixture))

        assert 1 <= drafter.min_rows_per_example <= drafter.max_rows_per_example
