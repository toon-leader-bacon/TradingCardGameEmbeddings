import numpy as np
import pytest
import torch

from src.schema.splits import Split
from src.training.resident_training.game_tensors import GameTensors, SplitPositives
from src.training.resident_training.target_table import (
    TargetTable,
    build_target_table,
)
from tests.training.resident_structures import (
    deck_groups,
    inputs_of,
    rows_of,
    teacher_of,
)

_ROWS = rows_of(8)


class TestSplitPositives:
    def test_train_and_test_in_their_places(self) -> None:
        positives = SplitPositives(
            deck_groups(_ROWS, Split.TRAIN, [[1, 2]]),
            deck_groups(_ROWS, Split.TEST, [[3, 4]]),
        )
        tensors = GameTensors(inputs_of(_ROWS), positives)

        assert tensors.positives_for(Split.TRAIN) is positives.train
        assert tensors.positives_for(Split.TEST) is positives.test

    def test_swapped_splits_are_refused(self) -> None:
        with pytest.raises(ValueError, match="TRAIN and TEST"):
            SplitPositives(
                deck_groups(_ROWS, Split.TEST, [[1, 2]]),
                deck_groups(_ROWS, Split.TRAIN, [[3, 4]]),
            )

    def test_an_empty_split_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no group left"):
            SplitPositives(
                deck_groups(_ROWS, Split.TRAIN, [[1, 2]]),
                deck_groups(_ROWS, Split.TEST, []),
            )

    def test_two_row_spaces_are_refused(self) -> None:
        other = rows_of(9)
        with pytest.raises(ValueError, match="TEST structures"):
            SplitPositives(
                deck_groups(_ROWS, Split.TRAIN, [[1, 2]]),
                deck_groups(other, Split.TEST, [[3, 4]]),
            )


class TestGameTensors:
    def test_structures_of_another_row_space_are_refused(self) -> None:
        other = rows_of(9)
        positives = SplitPositives(
            deck_groups(other, Split.TRAIN, [[1, 2]]),
            deck_groups(other, Split.TEST, [[3, 4]]),
        )
        with pytest.raises(ValueError, match="positive structures"):
            GameTensors(inputs_of(_ROWS), positives)


class TestBuildTargetTable:
    def test_unit_vectors_in_card_rows_and_zeros_elsewhere(self) -> None:
        teacher = teacher_of(_ROWS, [3, 6], [[3.0, 4.0], [0.0, 0.0]], [[], []])

        table = build_target_table(teacher, _ROWS, Split.TRAIN)

        assert table.vectors.shape == (_ROWS.count, 2)
        assert table.vectors[3].tolist() == pytest.approx([0.6, 0.8])
        assert table.vectors[6].tolist() == [0.0, 0.0]
        assert np.flatnonzero(table.covered.numpy()).tolist() == [3]
        assert table.split is Split.TRAIN

    def test_a_table_of_the_wrong_size_is_refused(self) -> None:
        with pytest.raises(ValueError, match="float32"):
            TargetTable(
                _ROWS,
                Split.TRAIN,
                torch.zeros((_ROWS.count - 1, 2)),
                torch.zeros(_ROWS.count, dtype=torch.bool),
            )
