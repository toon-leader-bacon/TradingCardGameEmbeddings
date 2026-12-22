"""Task staging: a planned step's host task arrays to the device with no
host sync (plans/step_planner.md, "Profiled (2026-12-22)").

On this ROCm stack a non-blocking host-to-device copy waits for the GPU
when its source is pageable or non-contiguous, so copying each draft's
numpy arrays directly (as `to_device` does) synchronized every step. A
`PinnedTaskStager` holds a ring of slots, each one pinned host block and
one device block of the same size, allocated once at run start: within
`step()` every array is copied (contiguous) into the slot's host block,
then into its device block on the current stream, and a typed view of the
device block is returned. A slot is written again `slots` steps later,
after the event recorded at the end of its step has completed, so the
host never writes a block a pending copy still reads; the device block's
readers are queued earlier on the same stream than its next copy, so
stream order protects it.

Lifetime rule: a staged tensor is valid for kernels queued on the
current stream before its slot is next written, that is before the
`slots`-th further `step()` call, so through `slots - 1` further steps
(one staging step per training or scoring step,
its backward queued before the next). Closing a copier at the end of its
`step()` does not invalidate the tensors it returned; anything kept past
that is cloned. Only the dtypes of TASK_DTYPES are staged.

`DirectTaskCopier` copies each array directly (CPU runs and tests).

Layering: src/utils; dojos import TaskCopier, the trainer task_staging_for.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from typing import Iterator, Protocol

import numpy as np
import torch

SLOT_ALIGNMENT = 64  # bytes: every array starts on a multiple
_TASK_ARRAY_BYTES_PER_CARD = 128  # see task_slot_bytes
_MIN_SLOTS = 2

# The numpy dtypes a task may stage, and their torch dtypes
TASK_DTYPES: dict[np.dtype, torch.dtype] = {
    np.dtype(np.bool_): torch.bool,
    np.dtype(np.int32): torch.int32,
    np.dtype(np.int64): torch.int64,
    np.dtype(np.float32): torch.float32,
}


class TaskCopier(Protocol):
    """One step's host task arrays to the device."""

    def on_device(self, array: np.ndarray) -> torch.Tensor:
        """array's values on the staging device, same dtype and shape.

        Inputs: array (any layout; a TASK_DTYPES dtype).
        Output: Tensor, under the module's lifetime rule (valid for
            kernels queued on the current stream before its slot is next
            written; clone anything kept longer).
        Side effects: copies. Exceptions: TypeError for another dtype;
            ValueError when the step's arrays overflow a slot, or the
            copier's step has ended (PinnedTaskStager).
        """
        ...


class TaskStaging(Protocol):
    """Hands out one TaskCopier per step."""

    def step(self) -> AbstractContextManager[TaskCopier]:
        """A copier for one step's arrays; on exit the step's copies are
        all issued (the slot's event is recorded on the current stream).

        Inputs: none. Output: context of TaskCopier.
        Side effects: may wait for a slot's earlier copies (host wait only
            when the GPU is `slots` steps behind). Exceptions: none.
        """
        ...


class DirectTaskCopier:
    """Satisfies TaskCopier and TaskStaging: each array copied directly
    (an explicit host copy, never sharing the draft's memory, then to
    the device). Syncs on a GPU under ROCm Windows: for CPU runs and
    tests."""

    def __init__(self, device: torch.device) -> None:
        """Inputs: device. Output: none. Side effects: none.
        Exceptions: none.

        Example:
            >>> DirectTaskCopier(torch.device("cpu")).on_device(np.arange(3)).tolist()
            [0, 1, 2]
        """
        self._device = device

    def on_device(self, array: np.ndarray) -> torch.Tensor:
        """See TaskCopier: a contiguous host copy, then to the device.

        Example:
            >>> DirectTaskCopier(torch.device("cpu")).on_device(np.ones(2, np.float32)).dtype
            torch.float32
        """
        _torch_dtype_of(array)
        host = torch.from_numpy(np.array(array, copy=True, order="C"))
        return host.to(self._device, non_blocking=True)

    @contextmanager
    def step(self) -> Iterator[TaskCopier]:
        """See TaskStaging: itself, nothing recorded.

        Example:
            >>> with DirectTaskCopier(torch.device("cpu")).step() as copier:
            ...     copier.on_device(np.arange(2)).tolist()
            [0, 1]
        """
        yield self


class PinnedTaskStager:
    """Satisfies TaskStaging: a ring of pinned host and device slots
    (module docstring). Training-thread only: not thread-safe. Copies and
    events use the current stream of the current device, which must be
    the stager's (one GPU)."""

    def __init__(self, device: torch.device, slot_bytes: int, slots: int) -> None:
        """Every slot allocated now, never per step.

        Inputs: device (a CUDA device), slot_bytes (> 0; rounded up to
            SLOT_ALIGNMENT), slots (>= 2).
        Output: none. Side effects: allocates slots x slot_bytes pinned
            host and device memory; one event per slot.
        Exceptions: ValueError for a non-CUDA device, slot_bytes <= 0 or
            slots < 2.

        Example:
            >>> stager = PinnedTaskStager(device, task_slot_bytes(limits.max_cards), 3)
        """
        # Validate inputs
        if device.type != "cuda":
            raise ValueError(f"a pinned task stager needs a CUDA device, got {device}")
        if slot_bytes <= 0:
            raise ValueError(f"slot_bytes must be > 0, got {slot_bytes}")
        _require_slots(slots)

        # Each slot's pinned host block, device block and event
        size = _aligned(slot_bytes)
        self._device = device
        self._slots = [
            _Slot(
                torch.empty(size, dtype=torch.uint8, pin_memory=True),
                torch.empty(size, dtype=torch.uint8, device=device),
            )
            for _ in range(slots)
        ]
        self._next = 0

    @property
    def slot_bytes(self) -> int:
        """Each slot's size in bytes. Inputs: none. Output: int.
        Side effects: none. Exceptions: none.

        Example:
            >>> stager.slot_bytes
            131072
        """
        return int(self._slots[0].host.shape[0])

    @contextmanager
    def step(self) -> Iterator[TaskCopier]:
        """See TaskStaging: the next slot, after its last step's copies.

        Example:
            >>> with stager.step() as copier:
            ...     task = dojo.device_task(draft, copier)
        """
        # The next slot; wait for its previous step's copies if pending
        slot = self._next_slot()
        copier = _SlotCopier(slot)
        try:
            yield copier
        finally:
            # Every copy issued: the slot is free once they complete; the
            # copier takes no more arrays
            copier.close()
            slot.copied.record(torch.cuda.current_stream())

    def _next_slot(self) -> "_Slot":
        """The slot after the last one, its earlier copies waited for.

        Private helper - single caller is step.
        Inputs: none. Output: _Slot. Side effects: waits on its event (a
            never-recorded event returns at once); advances the ring.
        Exceptions: none.
        """
        result = self._slots[self._next]
        self._next = (self._next + 1) % len(self._slots)
        result.copied.synchronize()
        return result


class _Slot:
    """One slot: host (pinned uint8 [slot_bytes]), host_bytes (a numpy
    view of the same memory), device (uint8 [slot_bytes]), copied (its
    last step's event; never recorded before the slot's first step)."""

    def __init__(self, host: torch.Tensor, device: torch.Tensor) -> None:
        """Inputs: host, device. Output: none. Side effects: an event.
        Exceptions: none."""
        self.host = host
        self.host_bytes = host.numpy()  # shares the pinned memory
        self.device = device
        self.copied = torch.cuda.Event()


class _SlotCopier:
    """Satisfies TaskCopier: arrays packed one after another into a slot."""

    def __init__(self, slot: _Slot) -> None:
        """Inputs: slot (free). Output: none. Side effects: none.
        Exceptions: none."""
        self._slot = slot
        self._used = 0
        self._closed = False

    def close(self) -> None:
        """End the copier's step: later on_device calls raise (tensors
        already returned stay valid under the lifetime rule).
        Inputs: none. Output: none. Side effects: the closed flag.
        Exceptions: none."""
        self._closed = True

    def on_device(self, array: np.ndarray) -> torch.Tensor:
        """See TaskCopier: array copied into the slot's host block at the
        next aligned offset, that range copied to the device block
        (non-blocking, current stream), the device range as array's dtype
        and shape.

        Example:
            >>> copier.on_device(order.rows).shape
            torch.Size([256, 4])
        """
        # Validate: an open step, a stageable dtype, room left in the slot
        if self._closed:
            raise ValueError("a task copier is used after its step ended")
        dtype = _torch_dtype_of(array)
        offset = _aligned(self._used)
        size = array.nbytes
        _require_room(offset, size, int(self._slot.host.shape[0]))

        # Host block: a contiguous copy; device block: its range
        host_view = _typed_view(self._slot.host_bytes, offset, array)
        np.copyto(host_view, array)
        device_range = self._slot.device[offset : offset + size]
        device_range.copy_(self._slot.host[offset : offset + size], non_blocking=True)
        self._used = offset + size
        return device_range.view(dtype).view(array.shape)


def task_slot_bytes(max_cards: int) -> int:
    """A slot's size for one step's task arrays at B_max = max_cards:
    every dojo's arrays are a few per card (rows, weights, units, label
    rows, intruders; 8 bytes each at most), so 128 bytes per card is
    ample, alignment padding included.

    Inputs: max_cards (> 0). Output: int bytes. Side effects: none.
    Exceptions: ValueError for max_cards <= 0.

    Example:
        >>> task_slot_bytes(1024)
        131072
    """
    if max_cards <= 0:
        raise ValueError(f"max_cards must be > 0, got {max_cards}")
    return max_cards * _TASK_ARRAY_BYTES_PER_CARD


def task_staging_for(device: torch.device, max_cards: int, slots: int) -> TaskStaging:
    """PinnedTaskStager on a CUDA device, DirectTaskCopier otherwise.

    Inputs: device, max_cards (B_max), slots (the trainer's: its device
        step sets plus one).
    Output: TaskStaging. Side effects: allocates the stager's slots on
        CUDA. Exceptions: ValueError for max_cards <= 0 or slots < 2 (on
        every device).

    Example:
        >>> staging = task_staging_for(device, limits.max_cards, SIDE_COPY_SETS + 1)
    """
    slot_bytes = task_slot_bytes(max_cards)
    _require_slots(slots)
    if device.type == "cuda":
        return PinnedTaskStager(device, slot_bytes, slots)
    return DirectTaskCopier(device)


def _require_slots(slots: int) -> None:
    """Refuse fewer than two slots (the ring would wait every step).

    Private helper - callers are PinnedTaskStager and task_staging_for.
    Inputs: slots. Output: none. Side effects: none.
    Exceptions: ValueError for slots < 2.
    """
    if slots < _MIN_SLOTS:
        raise ValueError(f"slots must be >= {_MIN_SLOTS}, got {slots}")


def _aligned(offset: int) -> int:
    """offset rounded up to SLOT_ALIGNMENT.

    Private helper - callers are _SlotCopier.on_device and PinnedTaskStager.
    Inputs: offset (>= 0). Output: int. Side effects: none.
    Exceptions: none.
    """
    return -(-offset // SLOT_ALIGNMENT) * SLOT_ALIGNMENT


def _require_room(offset: int, size: int, capacity: int) -> None:
    """Refuse an array past the slot's end.

    Private helper - single caller is _SlotCopier.on_device.
    Inputs: offset, size (bytes), capacity (the slot's bytes).
    Output: none. Side effects: none.
    Exceptions: ValueError naming the bytes needed and the slot's size.
    """
    if offset + size > capacity:
        raise ValueError(
            f"a step's task arrays need {offset + size} bytes, past the task "
            f"slot's {capacity} (task_slot_bytes)"
        )


def _torch_dtype_of(array: np.ndarray) -> torch.dtype:
    """array's dtype in TASK_DTYPES, as torch's.

    Private helper - callers are the copiers' on_device.
    Inputs: array. Output: torch.dtype. Side effects: none.
    Exceptions: TypeError for a dtype outside TASK_DTYPES.
    """
    result = TASK_DTYPES.get(array.dtype)
    if result is None:
        names = ", ".join(str(dtype) for dtype in TASK_DTYPES)
        raise TypeError(
            f"a task array of dtype {array.dtype} is not staged ({names} are)"
        )
    return result


def _typed_view(host_bytes: np.ndarray, offset: int, like: np.ndarray) -> np.ndarray:
    """host_bytes[offset : offset + like.nbytes] as like's dtype and shape
    (like's dtype already checked against TASK_DTYPES).

    Private helper - single caller is _SlotCopier.on_device.
    Inputs: host_bytes (uint8), offset (aligned), like.
    Output: np.ndarray sharing host_bytes' memory. Side effects: none.
    Exceptions: none.
    """
    return (
        host_bytes[offset : offset + like.nbytes].view(like.dtype).reshape(like.shape)
    )
