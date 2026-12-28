"""Tests for StepShape, LessonBudget and StepInput."""

import pytest
import torch

from src.utils.step_planning.step_input import (
    BIN_WIDTH,
    GraderName,
    LessonBudget,
    StepInput,
    StepShape,
)
from src.utils.step_planning.step_limits import StepLimits

CPU = torch.device("cpu")
REGRESSION = GraderName("RegressionReadout")
INFO_NCE = GraderName("InfoNceObjective")


def _shape() -> StepShape:
    return StepShape(
        max_slots=64,
        max_cards=16,
        max_decks=8,
        bins=1,
        max_segments=2,
        vector_mods=1,
        lessons={
            REGRESSION: LessonBudget(4, 1, (), torch.float32, scoped=False),
            INFO_NCE: LessonBudget(6, 2, (), torch.int64, scoped=True),
        },
    )


class TestStepShape:
    def test_its_limits_are_the_planners(self) -> None:
        assert _shape().limits == StepLimits(16, 64)

    def test_a_deck_read_follows_the_cards(self) -> None:
        assert _shape().deck_read(3) == 19

    def test_its_lessons_are_read_only(self) -> None:
        budget = LessonBudget(1, 1, (), torch.float32, False)
        with pytest.raises(TypeError):
            _shape().lessons[REGRESSION] = budget  # type: ignore[index]

    def test_too_few_bins_for_the_cards_are_refused(self) -> None:
        with pytest.raises(ValueError, match="bins"):
            StepShape(64, BIN_WIDTH + 1, 8, 1, 1, 0, {})

    def test_a_maximum_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            StepShape(64, 16, 0, 1, 1, 0, {})

    @pytest.mark.parametrize(
        "count, reads, answer", [(-1, 1, ()), (1, 0, ()), (1, 1, (0,))]
    )
    def test_a_budget_out_of_range_is_refused(
        self, count: int, reads: int, answer: tuple[int, ...]
    ) -> None:
        with pytest.raises(ValueError, match="lesson budget"):
            LessonBudget(count, reads, answer, torch.float32, scoped=False)


class TestAllocation:
    def test_every_array_is_at_its_maximum(self) -> None:
        step = StepInput.allocate(_shape(), CPU, pinned=False)
        arrays = dict(step.batch.tensors())

        assert arrays["chunk_ids"].shape == (64,)
        assert arrays["vector_selections"].shape == (1, 64)
        assert arrays["card_offsets"].shape == (17,)
        assert arrays["deck_ids"].dtype == torch.int32
        assert arrays["deck_games"].shape == (8 + 16,)  # K + C: padding decks too
        assert arrays["segment_bounds"].shape == (3,)
        assert step.learning_rates.shape == (2,)

    def test_each_class_has_its_block_scope_ids_only_when_scoped(self) -> None:
        step = StepInput.allocate(_shape(), CPU, pinned=False)

        regression, info_nce = step.lessons[REGRESSION], step.lessons[INFO_NCE]
        assert regression.scope_ids is None and regression.answers.shape == (4,)
        assert info_nce.reads.shape == (6, 2) and info_nce.answers.dtype == torch.int64
        assert [name for name, _ in info_nce.tensors()][-1] == "scope_ids"

    def test_pinning_a_device_array_is_refused(self) -> None:
        with pytest.raises(ValueError, match="pinned"):
            StepInput.allocate(_shape(), torch.device("meta"), pinned=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
class TestCopy:
    def test_a_copy_lands_every_array(self) -> None:
        shape = _shape()
        host = StepInput.allocate(shape, CPU, pinned=True)
        device_set = StepInput.allocate(shape, torch.device("cuda"), pinned=False)
        for _, tensor in host.batch.tensors():
            tensor.fill_(1)
        for block in host.lessons.values():
            for _, tensor in block.tensors():
                tensor.fill_(2)
        host.learning_rates.copy_(torch.tensor([3e-4, 3e-3]))

        host.copy_to(device_set, torch.cuda.Stream()).synchronize()

        assert all((t.cpu() == 1).all() for _, t in device_set.batch.tensors())
        assert (device_set.lessons[INFO_NCE].scope_ids.cpu() == 2).all()  # type: ignore[union-attr]
        assert torch.equal(device_set.learning_rates.cpu(), host.learning_rates)

    def test_a_copy_into_another_shape_is_refused(self) -> None:
        host = StepInput.allocate(_shape(), CPU, pinned=True)
        other = StepInput.allocate(
            StepShape(64, 16, 8, 1, 2, 1, {}), torch.device("cuda"), False
        )

        with pytest.raises(ValueError, match="its own shape"):
            host.copy_to(other, torch.cuda.Stream())
