"""Tests for DeviceStep: one bay's device arrays, allocated once and
copied into."""

import pytest
import torch

from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits

CPU = torch.device("cpu")
LIMITS = StepLimits.padded(4, 3)


def _filled_bay(limits: StepLimits = LIMITS, vector_mods: int = 2) -> StepBuffers:
    """A bay whose held arrays hold seeded values (not a planned step)."""
    bay = StepBuffers.allocate(limits, 1, pinned=False, vector_mods=vector_mods)
    generator = torch.Generator().manual_seed(0)
    shape = bay.chunk_ids.shape
    bay.chunk_ids.copy_(torch.randint(0, 50, shape, generator=generator))
    bay.weights.copy_(torch.rand(shape, generator=generator))
    bay.vector_selections.copy_(
        torch.rand(bay.vector_selections.shape, generator=generator) > 0.5
    )
    bay.group_ids.copy_(torch.tensor([0, 0, 1, -1]))
    bay.copies.copy_(torch.tensor([1.0, 2.0, 1.0, 1.0]))
    return bay


def _held(step: DeviceStep | StepBuffers) -> tuple[torch.Tensor, ...]:
    return (
        step.chunk_ids,
        step.weights,
        step.card_offsets,
        step.vector_selections,
        step.group_ids,
        step.copies,
    )


class TestDeviceStep:
    def test_a_copy_holds_the_bays_arrays(self) -> None:
        bay = _filled_bay()
        step = DeviceStep.allocate(LIMITS, 2, CPU)

        step.copy_from(bay, non_blocking=False)

        for copied, held in zip(_held(step), _held(bay)):
            assert copied.dtype == held.dtype
            assert torch.equal(copied, held)
            assert copied.data_ptr() != held.data_ptr()

    def test_copying_again_overwrites_in_place(self) -> None:
        step = DeviceStep.allocate(LIMITS, 2, CPU)
        pointers = [array.data_ptr() for array in _held(step)]
        step.copy_from(_filled_bay(), non_blocking=False)
        other = _filled_bay()
        other.weights.fill_(0.25)

        step.copy_from(other, non_blocking=False)

        assert [array.data_ptr() for array in _held(step)] == pointers
        assert torch.equal(step.weights, torch.full_like(step.weights, 0.25))

    def test_copied_from_shares_no_storage(self) -> None:
        bay = _filled_bay()

        step = DeviceStep.copied_from(bay, CPU)
        bay.weights.fill_(0.5)

        assert not torch.equal(step.weights, bay.weights)

    def test_byte_count_is_the_allocated_bytes(self) -> None:
        step = DeviceStep.allocate(LIMITS, 2, CPU)

        held = sum(array.numel() * array.element_size() for array in _held(step))

        assert DeviceStep.byte_count(LIMITS, 2) == held
        assert DeviceStep.byte_count(StepLimits.padded(1024, 64), 2) == 667652

    def test_no_vector_mods_hold_an_empty_mask(self) -> None:
        step = DeviceStep.allocate(LIMITS, 0, CPU)

        step.copy_from(_filled_bay(vector_mods=0), non_blocking=False)

        assert step.vector_selections.shape == (0, 12)

    @pytest.mark.parametrize(
        "limits, vector_mods",
        [(StepLimits.padded(5, 3), 2), (StepLimits.padded(4, 2), 2), (LIMITS, 1)],
    )
    def test_a_bay_of_other_shapes_is_refused(
        self, limits: StepLimits, vector_mods: int
    ) -> None:
        step = DeviceStep.allocate(limits, vector_mods, CPU)

        with pytest.raises(ValueError, match="into a device step"):
            step.copy_from(_filled_bay(), non_blocking=False)

    def test_negative_vector_mods_are_refused(self) -> None:
        with pytest.raises(ValueError, match="vector_mods"):
            DeviceStep.allocate(LIMITS, -1, CPU)
