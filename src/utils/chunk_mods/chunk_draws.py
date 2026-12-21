"""The value draws the vector edits share, all from the caller's generator
on the caller's device (never a device read)."""

import torch


def uniform_between(
    shape: tuple[int, ...],
    low: float,
    high: float,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Draws uniform in [low, high).

    Inputs: shape, low <= high, generator (on device's type), device.
    Output: float32 shape on device.
    Side effects: advances generator. Exceptions: none.

    Example:
        >>> uniform_between((1024, 24), 0.25, 0.75, generator, device)
    """
    unit = torch.rand(shape, generator=generator, device=device)
    return low + (high - low) * unit
