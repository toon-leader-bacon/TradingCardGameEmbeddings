"""Checkpoint directory handling shared by the object and resident
checkpointers: round directory names and keeping one best per phase.
Writing a directory whole is src/utils/directory_swap.py."""

import re
import shutil
from pathlib import Path

from src.training.recording.reports import RoundReport

# Characters a phase name keeps in a directory name; others become "_"
_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")


def round_directory(run_directory: Path, report: RoundReport) -> Path:
    """run_directory/<phase>_round<NNNN>, the phase name made filename-safe.

    Inputs: run_directory, report. Output: Path. Side effects: none.
    Exceptions: none.

    Example:
        >>> round_directory(Path("runs/a"), report).name
        'frozen_round0003'
    """
    phase = _UNSAFE.sub("_", report.phase)
    return run_directory / f"{phase}_round{report.round_index:04d}"


class PhaseBests:
    """Each phase's current best checkpoint directory; a new best deletes
    the phase's previous one."""

    def __init__(self) -> None:
        """Inputs: none. Output: none (constructor). Side effects: none.
        Exceptions: none.

        Example:
            >>> bests = PhaseBests()
        """
        self._by_phase: dict[str, Path] = {}

    def replace(self, phase: str, directory: Path) -> None:
        """Make directory (already complete) phase's best, deleting the
        previous best when it is another directory.

        Inputs: phase, directory. Output: none.
        Side effects: removes the previous best directory.
        Exceptions: none (a failed removal is ignored).

        Example:
            >>> bests.replace(report.phase, directory)
        """
        previous = self._by_phase.get(phase)
        if previous is not None and previous != directory:
            shutil.rmtree(previous, ignore_errors=True)
        self._by_phase[phase] = directory
