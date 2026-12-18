"""A training run's directory, shared by both trainers' scripts: the
device check before anything loads, refusing a used directory, and
creating it with the config as run."""

from pathlib import Path

import torch
import yaml

from src.training.config_parsing.config_document import ConfigDocument

# The config copy a run directory holds
CONFIG_COPY_NAME = "run_config.yaml"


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


def require_new_run_directory(run_directory: Path) -> None:
    """Refuse to reuse a run directory, so a run never mixes its CSVs or
    checkpoints with another's.

    Inputs: run_directory. Output: none. Side effects: none.
    Exceptions: ValueError if run_directory already exists.

    Example:
        >>> require_new_run_directory(Path("data/runs/new_run"))
    """
    if run_directory.exists():
        raise ValueError(
            f"run directory {run_directory} already exists; set the config's "
            "run directory to a new path (a --set override will do)"
        )


def create_run_directory(run_directory: Path, document: ConfigDocument) -> None:
    """Create run_directory and write document into it as run_config.yaml.

    Inputs: run_directory, document (the config as run). Output: none.
    Side effects: creates directories and one file.
    Exceptions: OSError from the filesystem (FileExistsError if it exists).

    Example:
        >>> create_run_directory(Path("data/runs/a"), document)
    """
    run_directory.mkdir(parents=True)
    with (run_directory / CONFIG_COPY_NAME).open("w", encoding="utf-8") as copy_file:
        yaml.safe_dump(document, copy_file, sort_keys=False)
