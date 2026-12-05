"""Checkpoint directory handling shared by the object and resident
checkpointers: round directory names, writing a directory whole (staged,
then swapped in), and keeping one best per phase."""

import re
import shutil
from pathlib import Path
from typing import Callable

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


def replace_directory(directory: Path, write: Callable[[Path], None]) -> None:
    """Write directory whole: write fills a staging directory beside it,
    which then replaces directory, so a crash mid-write never leaves a
    half-written directory under the final name.

    Inputs: directory, write (fills the directory it is given).
    Output: none.
    Side effects: creates, removes and renames directories. A failure in
        write leaves directory as it was; a failure in the final swap
        (old directory removed, rename fails) loses it.
    Exceptions: whatever write raises; OSError.

    Example:
        >>> replace_directory(run / "latest", lambda staging: save(state, staging))
    """
    staging = directory.with_name(directory.name + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        write(staging)
        shutil.rmtree(directory, ignore_errors=True)
        staging.rename(directory)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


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
