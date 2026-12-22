"""Small host-to-device copies, built on the CPU, copied non-blocking.

torch.tensor(values, device=cuda) and tensor.to(cuda) are blocking
copies: the host waits for every kernel already queued. Copying with
non_blocking=True avoids that wait only from pinned, contiguous memory:
on this machine's ROCm build a copy from pageable or non-contiguous
memory still waits for the GPU (measured, experiments/
2026-12-21_step_path_profile), so these helpers suit setup and scoring,
not the training step, whose task data goes through
src/utils/task_staging.py. A pageable source may be freed or written at
once; a pinned source must stay unwritten until the copy has run.
"""

from typing import Sequence

import numpy as np
import torch


def host_tensor(
    values: Sequence[float | int | bool], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """A small tensor of host values on device, copied non-blocking
    (from pageable memory, so it waits for the GPU on ROCm: not for the
    training step).

    Inputs: values (host numbers), dtype, device.
    Output: (len(values),) tensor of dtype on device.
    Side effects: one non-blocking host-to-device copy. Exceptions: none.

    Example:
        >>> host_tensor([2, 0, 1], torch.long, torch.device("cpu"))
        tensor([2, 0, 1])
    """
    return to_device(torch.tensor(list(values), dtype=dtype), device)


def to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """tensor (built on the CPU) on device, copied non-blocking.

    The copy waits for the device (a host sync) when tensor is pageable or
    non-contiguous and device is a GPU, as on ROCm Windows: a planned
    step's task data goes through src/utils/task_staging.py instead.

    Inputs: tensor, device.
    Output: the same values on device (tensor itself if already there).
    Side effects: one non-blocking host-to-device copy. Exceptions: none.

    Example:
        >>> to_device(torch.ones(2), torch.device("cpu"))
        tensor([1., 1.])
    """
    return tensor.to(device, non_blocking=True)


def pinned_host_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    """array as a host tensor, pinned when device is a GPU (so a later
    copy to it can be non-blocking): what a resident table keeps on the
    host for life.

    from_numpy warns on a read-only array (the tensor could write it),
    so such an array is copied. A writeable one is shared when nothing
    is pinned (a CPU device): the tensor aliases it, so neither side may
    be written afterwards.

    Inputs: array, device (where the table's DEVICE tier is).
    Output: CPU tensor (pinned when device is a GPU).
    Side effects: copies the array when pinning, when read-only or when
        not contiguous. Exceptions: none.

    Example:
        >>> pinned_host_tensor(np.arange(3), torch.device("cpu"))
        tensor([0, 1, 2])
    """
    owned = array if array.flags.writeable else array.copy()
    tensor = torch.from_numpy(np.ascontiguousarray(owned))
    return tensor.pin_memory() if device.type == "cuda" else tensor
