"""Small host-to-device copies that do not stall the host.

torch.tensor(values, device=cuda) and tensor.to(cuda) are blocking
copies: the host waits for every kernel already queued before it can
queue the next one. In a training step that is bound by kernel launches,
each one costs a full pipeline drain. Building on the CPU and copying with
non_blocking=True stages pageable memory without that wait: the copy
reads the source into a staging buffer before to_device returns, so the
source may be freed or written at once. Not so for pinned memory: a
pinned source must stay unwritten until the copy has run.
"""

from typing import Sequence

import numpy as np
import torch


def host_tensor(
    values: Sequence[float | int | bool], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """A small tensor of host values on device, without a device sync.

    Inputs: values (host numbers), dtype, device.
    Output: (len(values),) tensor of dtype on device.
    Side effects: one non-blocking host-to-device copy. Exceptions: none.

    Example:
        >>> host_tensor([2, 0, 1], torch.long, torch.device("cpu"))
        tensor([2, 0, 1])
    """
    return to_device(torch.tensor(list(values), dtype=dtype), device)


def to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """tensor (built on the CPU) on device, without a device sync.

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
