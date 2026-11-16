"""The startup check every training script makes of its run directory."""

from pathlib import Path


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
            f"run directory {run_directory} already exists; pick a new "
            "run_directory (e.g. --set run_directory=data/runs/<name>)"
        )
