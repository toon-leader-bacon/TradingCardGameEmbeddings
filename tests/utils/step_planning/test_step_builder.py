"""Tests for StepBuilder and StepManifest: examples planned into a step's
room, lessons, and the finished StepInput's arrays."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.frontier_depth import FIELD_DEPTH
from src.schema.game_id import GameId, game_index_of
from src.schema.splits import Split
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.step_planning.candidates import (
    CandidateSegment,
    Candidates,
    ExampleBounds,
)
from src.utils.step_planning.forest_shapes import forest_shapes_of
from src.utils.step_planning.slot_budget import ExamplesDoNotFit, ReservedExpansion
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_builder import BudgetFull, LessonRows, StepBuilder
from src.utils.step_planning.step_input import (
    GraderName,
    LessonBudget,
    LessonQuota,
    StepInput,
    StepShape,
)
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import PlannedChain, StepPlanner
from src.utils.step_planning.visible_cards import VisibleCards
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import two_games

_LIMITS = StepLimits(32, 256)
REGRESSION = GraderName("RegressionReadout")
INFO_NCE = GraderName("InfoNceObjective")
# Two members merged into the regression block
NARROW = GraderName("narrow")
WIDE = GraderName("wide")


def _planner(tmp_path: Path) -> StepPlanner:
    snapshots = {
        g: f.chunk_snapshot for g, f in two_games(tmp_path, ChunkerKind.FIELD).items()
    }
    tables = ChunkTables.build(snapshots, frozen_encoder(), CPU)
    shapes = forest_shapes_of(snapshots, tables, (FIELD_DEPTH,))
    return StepPlanner(
        shapes, (PlannedChain(FIELD_DEPTH),), _LIMITS, ReservedExpansion(0.0)
    )


def _shape(
    max_decks: int = 16,
    max_segments: int = 3,
    quotas: dict[GraderName, LessonQuota] | None = None,
) -> StepShape:
    return StepShape(
        max_slots=_LIMITS.max_slots,
        max_cards=_LIMITS.max_cards,
        max_decks=max_decks,
        bins=1,
        max_segments=max_segments,
        vector_mods=0,
        lessons={
            REGRESSION: LessonBudget(4, 1, (), torch.float32, scoped=False),
            INFO_NCE: LessonBudget(3, 2, (), torch.int64, scoped=True),
        },
        quotas=quotas or {},
    )


def _candidates(
    rows: list[int],
    group_sizes: list[int],
    game: GameId = GameId.MTG,
    min_examples: int = 1,
    absent: list[bool] | None = None,
) -> Candidates[None]:
    """One segment, each group its own example."""
    offsets = np.concatenate([[0], np.cumsum(group_sizes)]).astype(np.int64)
    segment = CandidateSegment(
        game=game,
        rows=np.array(rows, dtype=np.int64),
        absent=np.array(absent or [False] * len(rows)),
        example_offsets=offsets,
        group_sizes=np.array(group_sizes, dtype=np.int64),
        copies=None,
        chain_index=0,
    )
    return Candidates((segment,), ExampleBounds(min_examples, None), None)


def _builder(
    tmp_path: Path, shape: StepShape | None = None
) -> tuple[StepBuilder, StepInput]:
    target = StepInput.allocate(shape or _shape(), CPU, pinned=False)
    planner = _planner(tmp_path)
    return StepBuilder(planner, target, _every_card(planner)), target


def _every_card(planner: StepPlanner) -> VisibleCards:
    return VisibleCards.every_card(Split.TRAIN, planner.shapes)


def _seeds(n: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(n)


def _regression_rows(reads: list[int]) -> LessonRows:
    n = len(reads)
    return LessonRows(
        head_indices=np.arange(n, dtype=np.int32),
        reads=np.array(reads, dtype=np.int32).reshape(n, 1),
        weights=np.ones(n, dtype=np.float32),
        answers=np.arange(n, dtype=np.float32) + 0.5,
        scope_ids=None,
    )


class TestExamples:
    def test_one_add_lays_out_as_the_planner_does(self, tmp_path: Path) -> None:
        builder, target = _builder(tmp_path)
        planner = _planner(tmp_path)
        bay = StepBuffers.allocate(_LIMITS, 3, pinned=False)
        candidates = _candidates([1, 2, 3, 4, 1, 2], [3, 1, 2])

        planner.plan(candidates, _seeds(0), bay)
        builder.add_examples("a", candidates, _seeds(0))
        builder.finish((0.0, 0.0))

        batch = target.batch
        assert torch.equal(batch.chunk_ids, bay.chunk_ids)
        assert torch.equal(batch.weights, bay.weights)
        assert torch.equal(batch.card_offsets, bay.card_offsets)
        assert torch.equal(batch.card_rows, bay.rows)
        assert torch.equal(batch.deck_ids[:6], bay.group_ids[:6])

    def test_adds_follow_each_other_in_cards_decks_and_segments(
        self, tmp_path: Path
    ) -> None:
        builder, target = _builder(tmp_path)

        first = builder.add_examples("a", _candidates([1, 2, 3], [3]), _seeds(0))
        second = builder.add_examples(
            "b", _candidates([0, 1], [1, 1], game=GameId.GUNDAM), _seeds(1)
        )
        manifest = builder.finish((3e-4, 3e-3))

        assert (first.cards, first.decks) == (range(0, 3), range(0, 1))
        assert (second.cards, second.decks) == (range(3, 5), range(1, 3))
        assert target.batch.deck_ids[:5].tolist() == [0, 0, 0, 1, 2]
        assert target.batch.deck_games[:4].tolist() == [
            game_index_of(GameId.MTG),
            game_index_of(GameId.GUNDAM),
            game_index_of(GameId.GUNDAM),
            -1,
        ]
        assert int(target.batch.segment_count[0]) == 2
        assert manifest.drawn() == {"a": 1, "b": 2}
        assert (manifest.fill.cards, manifest.fill.decks, manifest.fill.bins) == (
            5,
            3,
            1,
        )

    def test_padding_cards_each_have_a_deck_past_max_decks(
        self, tmp_path: Path
    ) -> None:
        builder, target = _builder(tmp_path, _shape(max_decks=16))

        builder.add_examples("a", _candidates([1, 2], [2]), _seeds(0))
        builder.finish((0.0, 0.0))

        assert target.batch.deck_ids[2:5].tolist() == [16, 17, 18]
        positions = target.batch.bin_positions.tolist()
        assert sorted(positions) == list(range(_LIMITS.max_cards))

    def test_card_ids_are_run_wide_and_absent_cards_none(self, tmp_path: Path) -> None:
        builder, target = _builder(tmp_path)
        shapes = _planner(tmp_path).shapes

        builder.add_examples(
            "a",
            _candidates([1, 2], [1, 1], game=GameId.GUNDAM, absent=[False, True]),
            _seeds(0),
        )
        builder.finish((0.0, 0.0))

        expected = int(shapes.cards_of(GameId.GUNDAM, np.array([1]))[0])
        assert target.batch.card_ids[:3].tolist() == [expected, -1, -1]

    def test_a_full_step_refuses_and_stays_unchanged(self, tmp_path: Path) -> None:
        builder, _ = _builder(tmp_path)
        builder.add_examples("a", _candidates([1] * 30, [10, 10, 10]), _seeds(0))
        before = builder.room()

        with pytest.raises(BudgetFull):
            builder.add_examples("b", _candidates([1, 2, 3], [3]), _seeds(1))

        assert builder.room() == before

    def test_min_examples_past_the_room_is_budget_full(self, tmp_path: Path) -> None:
        builder, _ = _builder(tmp_path)
        builder.add_examples("a", _candidates([1] * 20, [20]), _seeds(0))

        with pytest.raises(BudgetFull, match="examples take"):
            builder.add_examples(
                "b", _candidates([1] * 20, [10, 10], min_examples=2), _seeds(1)
            )

    def test_min_examples_past_a_fresh_step_are_an_assembly_error(
        self, tmp_path: Path
    ) -> None:
        builder, _ = _builder(tmp_path)

        with pytest.raises(ExamplesDoNotFit):
            builder.add_examples(
                "a", _candidates([1] * 40, [20, 20], min_examples=2), _seeds(0)
            )

    def test_decks_past_the_budget_are_budget_full(self, tmp_path: Path) -> None:
        builder, _ = _builder(tmp_path, _shape(max_decks=2))

        with pytest.raises(BudgetFull, match="decks"):
            builder.add_examples(
                "a", _candidates([1, 2, 3], [1, 1, 1], min_examples=3), _seeds(0)
            )

    def test_segments_past_the_budget_are_budget_full(self, tmp_path: Path) -> None:
        builder, _ = _builder(tmp_path, _shape(max_segments=1))
        builder.add_examples("a", _candidates([1], [1]), _seeds(0))

        with pytest.raises(BudgetFull, match="segments"):
            builder.add_examples("b", _candidates([2], [1]), _seeds(1))

    def test_a_planner_of_other_limits_is_refused(self, tmp_path: Path) -> None:
        shape = StepShape(256, 16, 16, 1, 1, 0, {})

        with pytest.raises(ValueError, match="the planner is for"):
            planner = _planner(tmp_path)
            StepBuilder(
                planner,
                StepInput.allocate(shape, CPU, pinned=False),
                _every_card(planner),
            )


class TestCeilings:
    def test_a_ceiling_caps_the_add_below_the_room(self, tmp_path: Path) -> None:
        builder, _ = _builder(tmp_path)
        added = builder.add_examples(
            "a", _candidates([1] * 12, [3, 3, 3, 3]), _seeds(0), StepLimits(7, 256)
        )
        assert added.fill.examples_kept == 2  # 6 cards of the 7 allowed

    def test_a_ceiling_never_refuses_the_first_example(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        builder, _ = _builder(tmp_path)
        with caplog.at_level("WARNING"):
            added = builder.add_examples(
                "a", _candidates([1] * 20, [10, 10]), _seeds(0), StepLimits(4, 256)
            )
        assert added.fill.examples_kept == 1  # that one example, no more
        assert builder.room().cards == _LIMITS.max_cards - 10
        assert "passed this add's share" in caplog.text

    def test_a_slot_refused_first_example_is_admitted_alone(
        self, tmp_path: Path
    ) -> None:
        builder, _ = _builder(tmp_path)
        added = builder.add_examples(
            "a", _candidates([1] * 12, [3, 3, 3, 3]), _seeds(0), StepLimits(30, 1)
        )
        assert added.fill.examples_kept == 1  # cards fit the share, slots did not

    def test_past_a_ceiling_the_room_still_refuses(self, tmp_path: Path) -> None:
        builder, _ = _builder(tmp_path)
        builder.add_examples("a", _candidates([1] * 30, [10, 10, 10]), _seeds(0))
        with pytest.raises(BudgetFull):
            builder.add_examples(
                "b", _candidates([1] * 5, [5]), _seeds(1), StepLimits(1, 256)
            )

    def test_the_peek_is_at_least_one_under_a_tight_ceiling(
        self, tmp_path: Path
    ) -> None:
        builder, _ = _builder(tmp_path)
        assert builder.examples_to_peek(10, StepLimits(1, 1)) >= 1


class TestLessons:
    def test_lessons_are_written_then_padded(self, tmp_path: Path) -> None:
        builder, target = _builder(tmp_path)
        shape = target.shape
        builder.add_examples("a", _candidates([1, 2, 3], [3]), _seeds(0))

        builder.add_lessons(REGRESSION, _regression_rows([0, shape.deck_read(0)]))
        manifest = builder.finish((3e-4, 3e-3))

        block = target.lessons[REGRESSION]
        assert block.head_indices.tolist() == [0, 1, -1, -1]
        assert block.reads[:, 0].tolist() == [0, shape.deck_read(0), -1, -1]
        assert block.answers.tolist() == [0.5, 1.5, 0.0, 0.0]
        assert target.lessons[INFO_NCE].weights.tolist() == [0.0, 0.0, 0.0]
        scopes = target.lessons[INFO_NCE].scope_ids
        assert scopes is not None and scopes.tolist() == [-1, -1, -1]
        assert manifest.fill.lessons == {REGRESSION: 2, INFO_NCE: 0}
        assert target.learning_rates.tolist() == pytest.approx([3e-4, 3e-3])

    def test_lessons_are_copied_when_added(self, tmp_path: Path) -> None:
        builder, target = _builder(tmp_path)
        builder.add_examples("a", _candidates([1, 2, 3], [3]), _seeds(0))
        rows = _regression_rows([0])

        builder.add_lessons(REGRESSION, rows)
        rows.answers[:] = 9.0
        builder.finish((0.0, 0.0))

        assert target.lessons[REGRESSION].answers[0].item() == 0.5

    def test_lessons_past_the_budget_are_budget_full(self, tmp_path: Path) -> None:
        builder, _ = _builder(tmp_path)
        builder.add_examples("a", _candidates([1, 2, 3], [3]), _seeds(0))
        builder.add_lessons(REGRESSION, _regression_rows([0, 1, 2]))

        with pytest.raises(BudgetFull, match="1 left"):
            builder.add_lessons(REGRESSION, _regression_rows([0, 1]))
        assert builder.room().lessons[REGRESSION] == 1

    def test_a_member_s_quota_caps_its_lessons_in_a_shared_block(
        self, tmp_path: Path
    ) -> None:
        quotas = {NARROW: LessonQuota(REGRESSION, 1), WIDE: LessonQuota(REGRESSION, 3)}
        builder, _ = _builder(tmp_path, _shape(quotas=quotas))
        builder.add_examples("a", _candidates([1, 2, 3], [3]), _seeds(0))

        builder.add_lessons(REGRESSION, _regression_rows([0]), NARROW)
        assert builder.room().lessons_for(REGRESSION, NARROW) == 0
        with pytest.raises(BudgetFull, match="0 left"):
            builder.add_lessons(REGRESSION, _regression_rows([1]), NARROW)

        # The other member keeps its own quota; the block counts both
        assert builder.room().lessons_for(REGRESSION, WIDE) == 3
        builder.add_lessons(REGRESSION, _regression_rows([0, 1, 2]), WIDE)
        room = builder.room()
        assert room.lessons[REGRESSION] == 0
        assert room.quotas == {NARROW: 0, WIDE: 0}

    def test_a_block_without_quotas_ignores_a_quota_name(self, tmp_path: Path) -> None:
        builder, _ = _builder(tmp_path)
        builder.add_examples("a", _candidates([1, 2, 3], [3]), _seeds(0))

        assert builder.room().lessons_for(REGRESSION, NARROW) == 4
        builder.add_lessons(REGRESSION, _regression_rows([0, 1, 2]), NARROW)
        assert builder.room().lessons[REGRESSION] == 1

    def test_an_add_naming_no_quota_of_a_shared_block_is_refused(
        self, tmp_path: Path
    ) -> None:
        quotas = {NARROW: LessonQuota(REGRESSION, 1), WIDE: LessonQuota(REGRESSION, 3)}
        builder, _ = _builder(tmp_path, _shape(quotas=quotas))
        builder.add_examples("a", _candidates([1, 2, 3], [3]), _seeds(0))

        for quota in (None, GraderName("stray")):
            with pytest.raises(ValueError, match="holds quotas"):
                builder.add_lessons(REGRESSION, _regression_rows([0]), quota)
        assert builder.room().lessons[REGRESSION] == 4

    def test_a_quota_of_another_block_is_refused(self, tmp_path: Path) -> None:
        quotas = {NARROW: LessonQuota(INFO_NCE, 1)}
        builder, _ = _builder(tmp_path, _shape(quotas=quotas))
        builder.add_examples("a", _candidates([1, 2, 3], [3]), _seeds(0))

        with pytest.raises(ValueError, match="InfoNceObjective"):
            builder.add_lessons(REGRESSION, _regression_rows([0]), NARROW)
        assert builder.room().lessons[REGRESSION] == 4

    def test_quotas_past_their_block_or_of_no_block_are_refused(self) -> None:
        with pytest.raises(ValueError, match="quotas of 5"):
            _shape(
                quotas={
                    NARROW: LessonQuota(REGRESSION, 2),
                    WIDE: LessonQuota(REGRESSION, 3),
                }
            )
        with pytest.raises(ValueError, match="no lesson block"):
            _shape(quotas={NARROW: LessonQuota(GraderName("missing"), 1)})
        with pytest.raises(ValueError, match=">= 0"):
            LessonQuota(REGRESSION, -1)

    def test_a_read_outside_the_step_is_refused(self, tmp_path: Path) -> None:
        builder, target = _builder(tmp_path)
        builder.add_examples("a", _candidates([1, 2, 3], [3]), _seeds(0))

        with pytest.raises(ValueError, match="reads outside"):
            builder.add_lessons(REGRESSION, _regression_rows([3]))
        with pytest.raises(ValueError, match="reads outside"):
            builder.add_lessons(
                REGRESSION, _regression_rows([target.shape.deck_read(1)])
            )

    def test_lessons_of_another_layout_are_refused(self, tmp_path: Path) -> None:
        builder, _ = _builder(tmp_path)
        builder.add_examples("a", _candidates([1, 2, 3], [3]), _seeds(0))

        with pytest.raises(ValueError, match="another layout"):
            builder.add_lessons(INFO_NCE, _regression_rows([0]))

    def test_disagreeing_lesson_arrays_are_refused(self) -> None:
        with pytest.raises(ValueError, match="disagree"):
            LessonRows(
                np.zeros(2, dtype=np.int32),
                np.zeros((3, 1), dtype=np.int32),
                np.ones(2, dtype=np.float32),
                np.zeros(2, dtype=np.float32),
                None,
            )


class TestLifecycle:
    def test_a_finished_builder_refuses_more(self, tmp_path: Path) -> None:
        builder, _ = _builder(tmp_path)
        builder.finish((0.0, 0.0))

        with pytest.raises(ValueError, match="finished"):
            builder.add_examples("a", _candidates([1], [1]), _seeds(0))
        with pytest.raises(ValueError, match="finished"):
            builder.finish((0.0, 0.0))

    def test_an_empty_step_is_all_padding(self, tmp_path: Path) -> None:
        builder, target = _builder(tmp_path)

        manifest = builder.finish((0.0, 0.0))

        assert manifest.adds == () and manifest.drawn() == {}
        assert target.batch.absent.all()
        assert (target.batch.card_ids == -1).all()
        assert target.batch.deck_ids.tolist() == list(range(16, 16 + _LIMITS.max_cards))
