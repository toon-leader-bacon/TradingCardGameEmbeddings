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
    return run_directory / f"{phase_stem(report.phase)}_round{report.round_index:04d}"


def phase_stem(phase: str) -> str:
    """phase made filename-safe, as its round directories start.

    Inputs: phase. Output: str. Side effects: none. Exceptions: none.

    Example:
        >>> phase_stem("frozen heads")
        'frozen_heads'
    """
    return _UNSAFE.sub("_", phase)


class PhaseBests:
    """Each phase's current best checkpoint directory; a new best deletes
    the phase's previous one at once (replace) or on release() (supersede,
    the resident run's: after latest/ names the new one)."""

    def __init__(self) -> None:
        """Inputs: none. Output: none (constructor). Side effects: none.
        Exceptions: none.

        Example:
            >>> bests = PhaseBests()
        """
        self._by_phase: dict[str, Path] = {}
        self._superseded: list[Path] = []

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

    def supersede(self, phase: str, directory: Path) -> None:
        """Make directory (already complete) phase's best, keeping the
        previous one on disk until release(): a resident run deletes it
        only once latest/ records the new best, so a crash between the two
        never leaves latest/ naming a deleted best.

        Inputs: phase, directory. Output: none. Side effects: none on disk.
        Exceptions: none.

        Example:
            >>> bests.supersede(report.phase, directory)
        """
        previous = self._by_phase.get(phase)
        if previous is not None and previous != directory:
            self._superseded.append(previous)
        self._by_phase[phase] = directory

    def release(self) -> None:
        """Delete the bests supersede() replaced.

        Inputs: none. Output: none. Side effects: removes directories.
        Exceptions: none (a failed removal is ignored).

        Example:
            >>> bests.release()
        """
        for directory in self._superseded:
            shutil.rmtree(directory, ignore_errors=True)
        self._superseded.clear()

    def adopt(self, phase: str, directory: Path) -> None:
        """Record directory (already on disk) as phase's best, deleting
        nothing: a resumed run's saved best, so its next best deletes it.

        Inputs: phase, directory. Output: none. Side effects: none on disk.
        Exceptions: none.

        Example:
            >>> bests.adopt("resident", Path("runs/a/resident_round0004"))
        """
        self._by_phase[phase] = directory
