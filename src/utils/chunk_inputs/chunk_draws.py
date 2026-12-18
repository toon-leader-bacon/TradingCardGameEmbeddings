"""The random draws the chunk mods share, all from the caller's generator
on the caller's device (never a device read)."""

import torch


def counts_per_card(
    cards: int, low: int, high: int, generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    """A count per card, uniform over the integers [low, high].

    Inputs: cards, low <= high, generator (on device's type), device.
    Output: int64 [cards] on device.
    Side effects: advances generator. Exceptions: none.

    Example:
        >>> counts_per_card(1024, 1, 2, generator, torch.device("cuda"))
    """
    return torch.randint(low, high + 1, (cards,), generator=generator, device=device)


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
