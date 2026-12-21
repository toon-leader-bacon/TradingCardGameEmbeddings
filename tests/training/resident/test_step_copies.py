"""Tests for the step copies: the inline set copied synchronously, and on
a GPU the side stream's ping-pong sets, each copy behind its set's
released event."""

import time
from typing import NamedTuple

import pytest
import torch

from src.training.resident.step_copies import (
    COPY_DONE,
    CopiedStep,
    SIDE_COPY_SETS,
    InlineStepCopies,
    SideStepCopies,
    bays_pinned_for,
    step_copies_for,
)
from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits

CPU = torch.device("cpu")
LIMITS = StepLimits.padded(64, 32)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# GPU cycles a compute-stream spin holds the stream for (about a second),
# and how long the host lets an unblocked copy land meanwhile
_SPIN_CYCLES = 2_000_000_000
_LANDING_S = 0.05


def _bay(value: float, pinned: bool = False) -> StepBuffers:
    """A bay whose weights all hold value, its other arrays seeded."""
    bay = StepBuffers.allocate(LIMITS, 1, pinned=pinned, vector_mods=1)
    bay.chunk_ids.fill_(3)
    bay.weights.fill_(value)
    bay.vector_selections.fill_(True)
    bay.group_ids.copy_(torch.arange(LIMITS.max_cards))
    bay.copies.fill_(1.0)
    return bay


class TestInlineStepCopies:
    def test_a_copy_is_over_when_it_returns(self) -> None:
        copies = InlineStepCopies(LIMITS, 1, CPU)

        copied = copies.copied(_bay(0.5))

        assert copied.landed is COPY_DONE and copied.landed.done()
        assert torch.equal(
            copied.step.weights, torch.full_like(copied.step.weights, 0.5)
        )
        copies.finished(copied)

    def test_the_one_set_is_reused(self) -> None:
        copies = InlineStepCopies(LIMITS, 1, CPU)
        first = copies.copied(_bay(0.5))
        copies.finished(first)

        second = copies.copied(_bay(0.25))

        assert second.step is first.step

    def test_another_objects_step_is_refused(self) -> None:
        copies = InlineStepCopies(LIMITS, 1, CPU)
        other = InlineStepCopies(LIMITS, 1, CPU).copied(_bay(0.5))

        with pytest.raises(ValueError, match="another StepCopies"):
            copies.finished(other)


class TestStepCopiesFor:
    def test_a_cpu_run_copies_inline_from_pageable_bays(self) -> None:
        assert isinstance(step_copies_for(LIMITS, 1, CPU), InlineStepCopies)
        assert not bays_pinned_for(CPU)

    def test_side_copies_need_a_gpu(self) -> None:
        with pytest.raises(ValueError, match="CUDA device"):
            SideStepCopies(LIMITS, 1, CPU)

    @needs_gpu
    def test_a_gpu_run_copies_on_a_side_stream_from_pinned_bays(self) -> None:
        cuda = torch.device("cuda")

        assert isinstance(step_copies_for(LIMITS, 1, cuda), SideStepCopies)
        assert bays_pinned_for(cuda)


class _Reuse(NamedTuple):
    """_spun_set_reused's: first (set 0), read (its step's read of it),
    spun (recorded after the spin), other_landed (set 1's copy had landed
    after the pause), again (set 0's second copy)."""

    first: DeviceStep
    read: torch.Tensor
    spun: torch.cuda.Event
    other_landed: bool
    again: CopiedStep


@needs_gpu
class TestSideStepCopies:
    def _copies(self) -> SideStepCopies:
        return SideStepCopies(LIMITS, 1, torch.device("cuda"))

    def test_the_sets_are_used_in_turn(self) -> None:
        copies = self._copies()
        steps = []
        for index in range(SIDE_COPY_SETS + 1):
            copied = copies.copied(_bay(float(index), pinned=True))
            steps.append(copied.step)
            copies.finished(copied)

        assert steps[0] is not steps[1]
        assert steps[SIDE_COPY_SETS] is steps[0]

    def test_the_compute_stream_reads_the_copied_bay(self) -> None:
        copies = self._copies()
        bay = _bay(0.75, pinned=True)

        copied = copies.copied(bay)
        read = copied.step.weights.sum()  # queued on the compute stream
        copies.finished(copied)

        assert read.item() == pytest.approx(0.75 * LIMITS.max_cards * LIMITS.max_width)
        copied.landed.wait()
        assert copied.landed.done()

    def _spun_set_reused(self) -> "_Reuse":
        """Set 0 copied and read by a step held on the GPU (a spin), set 1
        copied, then set 0 copied into again while the spin runs."""
        copies = self._copies()
        first = copies.copied(_bay(1.0, pinned=True))
        torch.cuda._sleep(_SPIN_CYCLES)  # the step on set 0 still runs
        spun = torch.cuda.Event()
        spun.record()
        read = first.step.weights.sum()  # the step's read of set 0
        copies.finished(first)
        other = copies.copied(_bay(2.0, pinned=True))  # set 1: nothing to wait for
        copies.finished(other)
        again = copies.copied(_bay(3.0, pinned=True))  # set 0 again
        time.sleep(_LANDING_S)
        return _Reuse(first.step, read, spun, other.landed.done(), again)

    def test_a_reused_set_is_overwritten_after_its_step_read_it(self) -> None:
        reuse = self._spun_set_reused()
        torch.cuda.synchronize()

        cells = LIMITS.max_cards * LIMITS.max_width
        assert reuse.read.item() == pytest.approx(1.0 * cells)
        assert reuse.again.step is reuse.first
        assert torch.equal(
            reuse.first.weights, torch.full_like(reuse.first.weights, 3.0)
        )

    def test_a_copy_waits_for_its_sets_last_step(self) -> None:
        reuse = self._spun_set_reused()
        running = not reuse.spun.query()
        waited = not reuse.again.landed.done()
        torch.cuda.synchronize()
        if not (running and reuse.other_landed):
            pytest.skip("this GPU runs no side-stream copy beside compute work")

        assert waited

    def test_a_failed_copy_leaves_its_set_free(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        copies = self._copies()

        def broken(step: DeviceStep, bay: StepBuffers, non_blocking: bool) -> None:
            raise RuntimeError("a broken copy")

        with monkeypatch.context() as patched:
            patched.setattr(DeviceStep, "copy_from", broken)
            with pytest.raises(RuntimeError, match="a broken copy"):
                copies.copied(_bay(0.5, pinned=True))

        # Neither set is waiting on a finish: both are copied into again
        for index in range(SIDE_COPY_SETS):
            copies.copied(_bay(float(index), pinned=True))

    def test_a_pageable_bay_is_refused(self) -> None:
        with pytest.raises(ValueError, match="pinned bay"):
            self._copies().copied(_bay(0.5))

    def test_a_set_not_finished_is_refused(self) -> None:
        copies = self._copies()
        for index in range(SIDE_COPY_SETS):
            copies.copied(_bay(float(index), pinned=True))

        with pytest.raises(ValueError, match="before its last step was finished"):
            copies.copied(_bay(9.0, pinned=True))

    def test_another_objects_step_is_refused(self) -> None:
        other = self._copies().copied(_bay(0.5, pinned=True))

        with pytest.raises(ValueError, match="another StepCopies"):
            self._copies().finished(other)
