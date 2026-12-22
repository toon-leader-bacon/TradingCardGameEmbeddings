"""Tests for src/utils/task_staging.py."""

import time

import numpy as np
import pytest
import torch

from tests.utils.gpu_sleep import SLEEP_MS, GpuSleep
from src.utils.task_staging import (
    SLOT_ALIGNMENT,
    TASK_DTYPES,
    DirectTaskCopier,
    PinnedTaskStager,
    task_slot_bytes,
    task_staging_for,
)

CPU = torch.device("cpu")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _arrays() -> list[np.ndarray]:
    """One array per staged dtype, one of them non-contiguous."""
    return [
        np.array([True, False, True]),
        np.arange(6, dtype=np.int32).reshape(2, 3),
        np.arange(24, dtype=np.int64).reshape(4, 6)[:, ::2],  # a view
        np.linspace(0, 1, 5, dtype=np.float32),
    ]


class TestDirectTaskCopier:
    def test_values_dtypes_and_shapes_survive(self) -> None:
        copier = DirectTaskCopier(CPU)
        for array in _arrays():
            staged = copier.on_device(array)
            assert staged.dtype == TASK_DTYPES[array.dtype]
            assert staged.shape == array.shape
            assert np.array_equal(staged.numpy(), array)

    def test_the_copy_never_shares_the_draft(self) -> None:
        array = np.arange(4, dtype=np.int64)
        staged = DirectTaskCopier(CPU).on_device(array)
        array[0] = 99
        assert staged[0].item() == 0

    def test_another_dtype_is_refused(self) -> None:
        with pytest.raises(TypeError, match="float64"):
            DirectTaskCopier(CPU).on_device(np.zeros(2))

    def test_step_hands_out_itself(self) -> None:
        copier = DirectTaskCopier(CPU)
        with copier.step() as stepped:
            assert stepped is copier


class TestSizing:
    def test_slot_bytes_are_128_per_card(self) -> None:
        assert task_slot_bytes(1024) == 131072

    def test_slot_bytes_refuse_no_cards(self) -> None:
        with pytest.raises(ValueError, match="max_cards"):
            task_slot_bytes(0)

    def test_staging_is_direct_on_the_cpu(self) -> None:
        assert isinstance(task_staging_for(CPU, 8, 3), DirectTaskCopier)

    def test_staging_refuses_one_slot_on_every_device(self) -> None:
        with pytest.raises(ValueError, match="slots"):
            task_staging_for(CPU, 8, 1)


@needs_gpu
class TestPinnedTaskStager:
    def _stager(self, slot_bytes: int = 4096, slots: int = 3) -> PinnedTaskStager:
        return PinnedTaskStager(torch.device("cuda"), slot_bytes, slots)

    def test_slot_bytes_round_up_to_the_alignment(self) -> None:
        assert self._stager(slot_bytes=100).slot_bytes == 2 * SLOT_ALIGNMENT

    def test_staging_for_cuda_is_pinned(self) -> None:
        assert isinstance(
            task_staging_for(torch.device("cuda"), 8, 3), PinnedTaskStager
        )

    def test_values_dtypes_and_shapes_survive(self) -> None:
        stager = self._stager()
        with stager.step() as copier:
            staged = [copier.on_device(array) for array in _arrays()]
        for array, tensor in zip(_arrays(), staged):
            assert (
                tensor.device.type == "cuda"
                and tensor.dtype == TASK_DTYPES[array.dtype]
            )
            assert np.array_equal(tensor.cpu().numpy(), array)

    def test_every_array_starts_aligned(self) -> None:
        stager = self._stager()
        with stager.step() as copier:
            staged = [copier.on_device(array) for array in _arrays()]
        base = staged[0].untyped_storage().data_ptr()
        for tensor in staged:
            assert (tensor.data_ptr() - base) % SLOT_ALIGNMENT == 0

    def test_an_overflowing_step_is_refused(self) -> None:
        stager = self._stager(slot_bytes=64)
        with stager.step() as copier:
            copier.on_device(np.zeros(8, dtype=np.int64))
            with pytest.raises(ValueError, match="task slot"):
                copier.on_device(np.zeros(1, dtype=np.int64))

    def test_a_copier_refuses_arrays_after_its_step(self) -> None:
        stager = self._stager()
        with stager.step() as copier:
            pass
        with pytest.raises(ValueError, match="after its step"):
            copier.on_device(np.zeros(1, dtype=np.int64))

    def test_another_dtype_is_refused(self) -> None:
        with self._stager().step() as copier:
            with pytest.raises(TypeError, match="uint8"):
                copier.on_device(np.zeros(2, dtype=np.uint8))

    @pytest.mark.parametrize(
        "device, slot_bytes, slots, match",
        [
            ("cpu", 64, 3, "CUDA"),
            ("cuda", 0, 3, "slot_bytes"),
            ("cuda", 64, 1, "slots"),
        ],
    )
    def test_constructor_refusals(
        self, device: str, slot_bytes: int, slots: int, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            PinnedTaskStager(torch.device(device), slot_bytes, slots)

    def test_a_step_does_not_wait_for_the_gpu(self) -> None:
        stager = self._stager()
        with stager.step() as copier:  # warm: the first pinned use may wait once
            copier.on_device(_arrays()[2])
        sleep = GpuSleep(SLEEP_MS)
        started = time.perf_counter()
        with stager.step() as copier:
            for array in _arrays():
                copier.on_device(array)
        host_ms = (time.perf_counter() - started) * 1e3
        slept_ms = sleep.measured_ms()
        assert slept_ms > 10 and host_ms < slept_ms / 2

    def test_a_slot_is_not_rewritten_while_its_copy_is_pending(self) -> None:
        stager = self._stager(slots=2)
        GpuSleep(SLEEP_MS)
        staged = []
        # Three steps over two slots: the third reuses slot 0 and must
        # wait for its copy, queued behind the sleep, before writing it
        for value in range(3):
            with stager.step() as copier:
                staged.append(copier.on_device(np.full(4, value, dtype=np.int64)))
            if value == 0:
                first = staged[0].clone()
        torch.cuda.synchronize()
        assert first.tolist() == [0, 0, 0, 0]
        assert staged[2].tolist() == [2, 2, 2, 2]
