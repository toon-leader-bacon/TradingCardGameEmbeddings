"""Tests for SplitTensors' TRAIN slices: the fixed example order, the
row slicer, residency and the id-to-row map."""

from typing import NamedTuple

import numpy as np
import pytest
import torch

from src.dojos.resident.example_order import example_order, slice_ids
from src.dojos.resident.split_tensors import SplitIds, SplitTensors
from src.dojos.resident.stage_tier import DojoPart, ExampleSlice, StageTier
from src.dojos.resident.table_slicers import RowSlicer
from src.schema.splits import Split

CPU = torch.device("cpu")
TRAIN_PART = frozenset({DojoPart.TRAIN_TABLES})


class _Rows(NamedTuple):
    """Per-example values and mask, and one per-card table."""

    values: torch.Tensor
    mask: torch.Tensor | None
    per_card: torch.Tensor


def _rows(count: int) -> _Rows:
    return _Rows(
        torch.arange(count, dtype=torch.float32) * 10,
        None,
        torch.ones(3, dtype=torch.float32),
    )


def _tensors(train: int = 10) -> SplitTensors[_Rows]:
    host = {Split.TRAIN: _rows(train), Split.VALIDATION: _rows(4), Split.TEST: _rows(2)}
    return SplitTensors(host, CPU, RowSlicer(frozenset({"values", "mask"})))


class TestExampleOrder:
    def test_a_fixed_permutation(self) -> None:
        first = example_order(Split.TRAIN, 50)

        assert sorted(first.tolist()) == list(range(50))
        assert np.array_equal(first, example_order(Split.TRAIN, 50))
        assert not np.array_equal(first, example_order(Split.VALIDATION, 50))

    def test_slices_partition_the_split(self) -> None:
        parts = [
            slice_ids(example_order(Split.TRAIN, 10), ExampleSlice(a, b))
            for a, b in [(0, 4), (4, 10)]
        ]

        assert all(np.all(np.diff(ids) > 0) for ids in parts)
        assert sorted(np.concatenate(parts).tolist()) == list(range(10))

    @pytest.mark.parametrize(
        "bad", [ExampleSlice(3, 3), ExampleSlice(0, 11), ExampleSlice(-1, 2)]
    )
    def test_a_slice_outside_the_split_is_refused(self, bad: ExampleSlice) -> None:
        with pytest.raises(ValueError, match="non-empty range"):
            slice_ids(example_order(Split.TRAIN, 10), bad)


class TestRowSlicer:
    def test_per_example_fields_gather_and_the_rest_stays(self) -> None:
        slicer = RowSlicer(frozenset({"values", "mask"}))
        rows = _rows(5)
        ids = torch.tensor([1, 3])

        sliced = slicer.sliced(rows, ids)

        assert sliced.values.tolist() == [10.0, 30.0]
        assert sliced.mask is None and sliced.per_card is rows.per_card
        assert slicer.sliced_bytes(rows, ids) == 2 * 4 + 3 * 4
        assert slicer.example_count(rows) == 5

    @pytest.mark.parametrize(
        ("fields", "match"),
        [
            ({"value"}, "no fields"),
            ({"mask"}, "is None"),
            ({"values", "per_card"}, "differ"),
        ],
    )
    def test_misnamed_or_misshaped_fields_are_refused(
        self, fields: set[str], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            RowSlicer(frozenset(fields)).require_shaped(_rows(5))

    def test_no_field_is_refused(self) -> None:
        with pytest.raises(ValueError, match="needs a per-example field"):
            RowSlicer(frozenset())


class TestResidency:
    def test_a_train_slice_is_resident_with_its_ids(self) -> None:
        tensors = _tensors()

        tensors.move_to(StageTier.DEVICE, frozenset(DojoPart), ExampleSlice(2, 6))

        ids = tensors.resident_ids(Split.TRAIN)
        assert ids is not None and ids.tolist() == sorted(ids.tolist())
        assert tensors.of(Split.TRAIN).values.tolist() == [10.0 * i for i in ids]
        assert tensors.resident_ids(Split.VALIDATION) is None
        assert tensors.of(Split.VALIDATION).values.shape == (4,)
        assert tensors.example_count(Split.TRAIN) == 10
        assert tensors.train_slice_bytes(ExampleSlice(2, 6)) == 4 * 4 + 3 * 4

    def test_resident_rows_map_ids_into_the_slice(self) -> None:
        tensors = _tensors()
        tensors.move_to(StageTier.DEVICE, TRAIN_PART, ExampleSlice(0, 5))
        ids = tensors.resident_ids(Split.TRAIN)
        assert ids is not None

        rows = tensors.resident_rows(Split.TRAIN, ids[::-1].copy())

        assert rows.tolist() == list(range(5))[::-1]
        outside = sorted(set(range(10)) - set(ids.tolist()))[0]
        with pytest.raises(ValueError, match="outside the resident slice"):
            tensors.resident_rows(Split.TRAIN, np.array([outside]))

    def test_whole_tables_map_ids_to_themselves(self) -> None:
        tensors = _tensors()
        tensors.move_to(StageTier.DEVICE, TRAIN_PART, ExampleSlice(0, 10))

        assert tensors.resident_ids(Split.TRAIN) is None
        assert tensors.resident_rows(Split.TRAIN, np.array([7, 2])).tolist() == [7, 2]

    def test_the_same_slice_stays_and_another_replaces_it(self) -> None:
        tensors = _tensors()
        tensors.move_to(StageTier.DEVICE, TRAIN_PART, ExampleSlice(0, 4))
        first = tensors.of(Split.TRAIN)

        tensors.move_to(StageTier.DEVICE, TRAIN_PART, ExampleSlice(0, 4))
        assert tensors.of(Split.TRAIN) is first

        tensors.move_to(StageTier.DEVICE, TRAIN_PART, ExampleSlice(4, 10))
        second = tensors.resident_ids(Split.TRAIN)
        assert second is not None and len(second) == 6
        tensors.move_to(StageTier.PINNED, TRAIN_PART)
        assert tensors.resident_ids(Split.TRAIN) is None
        assert tensors.of(Split.TRAIN).values.shape == (10,)

    @pytest.mark.parametrize(
        ("tier", "parts"),
        [
            (StageTier.PINNED, TRAIN_PART),
            (StageTier.DEVICE, frozenset({DojoPart.SCORING_TABLES})),
        ],
    )
    def test_a_slice_the_move_cannot_use_is_refused(
        self, tier: StageTier, parts: frozenset[DojoPart]
    ) -> None:
        with pytest.raises(ValueError, match="TRAIN slice moves only"):
            _tensors().move_to(tier, parts, ExampleSlice(0, 2))

    def test_split_ids_draw_from_their_slice(self) -> None:
        host = {split: np.arange(100, 120, dtype=np.int64) for split in Split}
        ids = SplitIds(host, CPU)
        ids.move_to(StageTier.DEVICE, frozenset(DojoPart), ExampleSlice(0, 5))
        resident = set(ids.of(Split.TRAIN).tolist())

        drawn = ids.drawn(Split.TRAIN, 200, torch.Generator().manual_seed(0))

        assert len(resident) == 5 and set(drawn.tolist()) <= resident
        assert ids.count(Split.TRAIN) == 20
