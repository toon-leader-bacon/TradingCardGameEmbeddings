"""A run config's `device:` key -> torch.device, and the startup check
that the device can be used."""

import torch

from src.training.common.config_parsing.config_section import ConfigSection

_DEVICE_KEY = "device"


def parse_device(section: ConfigSection) -> torch.device:
    """torch.device(section["device"]), so a malformed string fails at
    parse time.

    Inputs: section (the config's top level; "device" is required, e.g.
        "cuda", "cuda:0", "cpu").
    Output: torch.device.
    Side effects: marks the key read (availability is require_device's
        check).
    Exceptions: ValueError for a missing key or a string torch rejects.

    Example:
        >>> parse_device(ConfigSection({"device": "cpu"}, "config"))
        device(type='cpu')
    """
    text = section.required(_DEVICE_KEY, str)
    try:
        return torch.device(text)
    except RuntimeError as error:
        raise ValueError(
            f"{section.location_of(_DEVICE_KEY)} {text!r}: {error}"
        ) from error


def require_device(device: torch.device) -> None:
    """Fail before loading anything if device cannot be used.

    Inputs: device. Output: none. Side effects: none.
    Exceptions: RuntimeError if device is a CUDA device and
        torch.cuda.is_available() is False (e.g. the CPU-only venv).

    Example:
        >>> require_device(torch.device("cpu"))
    """
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"device {device} requested but torch {torch.__version__} sees no "
            "GPU; use the ROCm venv or set device: cpu"
        )
