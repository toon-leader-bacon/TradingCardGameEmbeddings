"""Tests for the resident order types: groupings, segments, orders,
chain pairs and the absent segment."""

from pathlib import Path

import pytest
import torch

from src.dojos.resident.orders import (
    CardOrder,
    CardSegment,
    ChainPair,
    Groups,
    Singletons,
    absent_segment,
)
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import two_games


def _segment(count: int = 4, **changes: object) -> CardSegment:
    fields: dict[str, object] = {
        "game": GameId.MTG,
        "rows": torch.arange(count),
        "chain": (),
        "grouping": Singletons(),
        "copies": None,
    }
    fields.update(changes)
    return CardSegment(**fields)  # type: ignore[arg-type]


class TestGroups:
    def test_sizes_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="at least one row"):
            Groups((2, 0))

    def test_empty_is_allowed(self) -> None:
        assert Groups(()).sizes == ()


class TestCardSegment:
    def test_size_is_the_rows(self) -> None:
        assert _segment(5).size == 5

    def test_groups_must_cover_the_rows(self) -> None:
        assert _segment(5, grouping=Groups((2, 3))).size == 5
        with pytest.raises(ValueError, match="group sizes sum to 4"):
            _segment(5, grouping=Groups((1, 3)))

    def test_rows_must_be_int64_vector(self) -> None:
        with pytest.raises(ValueError, match="rows are torch.int32"):
            _segment(rows=torch.arange(3, dtype=torch.int32))
        with pytest.raises(ValueError, match="rows are"):
            _segment(rows=torch.zeros((2, 2), dtype=torch.int64))

    def test_copies_must_match_the_rows(self) -> None:
        assert _segment(3, copies=torch.ones(3)).copies is not None
        with pytest.raises(ValueError, match="copies are"):
            _segment(3, copies=torch.ones(2))
        with pytest.raises(ValueError, match="copies are"):
            _segment(3, copies=torch.ones(3, dtype=torch.float64))


class TestCardOrder:
    def test_size_sums_the_segments(self) -> None:
        order = CardOrder((_segment(3), _segment(5)), examples=2, task=None)
        assert order.size == 8

    def test_needs_a_segment(self) -> None:
        with pytest.raises(ValueError, match="at least one segment"):
            CardOrder((), examples=0, task=None)

    def test_examples_not_negative(self) -> None:
        with pytest.raises(ValueError, match="examples"):
            CardOrder((_segment(),), examples=-1, task=None)


class TestChainPair:
    def test_train_runs_task_then_augmentation(self) -> None:
        task, augmentation = object(), object()
        pair = ChainPair((task,), (augmentation,))  # type: ignore[arg-type]
        assert pair.for_split(Split.TRAIN) == (task, augmentation)

    @pytest.mark.parametrize("split", [Split.VALIDATION, Split.TEST])
    def test_scoring_runs_the_task_only(self, split: Split) -> None:
        task, augmentation = object(), object()
        pair = ChainPair((task,), (augmentation,))  # type: ignore[arg-type]
        assert pair.for_split(split) == (task,)


class TestAbsentSegment:
    def test_unknown_rows_alone_without_mods(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = ChunkTables.build(
            {game: f.chunk_snapshot for game, f in files.items()},
            frozen_encoder(),
            CPU,
        )
        chunks = tables.chunks_of(GameId.GUNDAM)

        segment = absent_segment(chunks, 3)

        assert segment.game is GameId.GUNDAM
        assert torch.equal(segment.rows, torch.full((3,), chunks.unknown_row))
        assert segment.chain == ()
        assert segment.grouping == Singletons()
        assert segment.copies is None

    def test_zero_and_negative_counts(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = ChunkTables.build(
            {game: f.chunk_snapshot for game, f in files.items()},
            frozen_encoder(),
            CPU,
        )
        chunks = tables.chunks_of(GameId.MTG)
        assert absent_segment(chunks, 0).size == 0
        with pytest.raises(ValueError, match="count"):
            absent_segment(chunks, -1)
