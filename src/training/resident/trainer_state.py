"""What a resident run saves at each round's end so it can resume there
(plans/resume.md): the trainer's own bookkeeping (TrainerState, a
Memento) beside latest/'s weights and optimizer states (LatestState).

Warm resume: everything a later round's decisions read is restored; the
data streams are not. A resumed phase re-enters its saved window under
the next window number, so every TRAIN cursor starts a fresh pass
(cursors are seeded per window), and the generators (the vector edits',
dropout's) restart from the run's seed as built. Step seeds and the
learning-rate schedule follow the restored step count.
"""

import enum
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

from src.training.diet.saturation_tracker import DojoTrackState
from src.training.recording.checkpoint_directories import phase_stem
from src.training.recording.reports import CheckpointRecord
from src.training.resident._phase_faults import FaultState
from src.training.resident.checkpoint_selection import SelectionEntry
from src.training.resident.stage_manager import StagedPhase

# state.pt's key for the TrainerState
TRAINER_KEY = "trainer"
# A round directory's name after its phase stem
_ROUND = re.compile(r"_round(\d{4,})")


class PhaseBest(NamedTuple):
    """A phase's best checkpoint and the entry it was selected by.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    record: CheckpointRecord
    entry: SelectionEntry


class RoundEnd(enum.Enum):
    """How the saved round ended: its phase goes on, its phase ended (a
    resume opens the next phase), or the run stopped (no resume)."""

    CONTINUES = "continues"
    PHASE_ENDED = "phase_ended"
    RUN_STOPPED = "run_stopped"


@dataclass(frozen=True)
class SavedPhase:
    """A phase that goes on after the saved round: its steps so far (the
    schedule, the step seeds), its tracker's bookkeeping (the last
    statuses are its statuses), its faults, its open StageManager phase
    and its best so far."""

    step_attempts: int
    tracks: Mapping[str, DojoTrackState]
    faults: FaultState
    stage: StagedPhase
    best: PhaseBest | None


@dataclass(frozen=True)
class TrainerState:
    """The trainer at one round's end, after its head resets and window
    decision (latest/ is saved last).

    phase_index, round_index: the round saved. end: how it ended.
    window_number: the last window's run-wide number. elapsed_seconds:
    wall time since the run started (round reports' elapsed_seconds
    continue from it). schedule_rng: the trainer's random.Random state.
    earlier_best: the best of the last phase that saved one, this one
    included once it ended (the run's result when no later phase saves
    one). phase: the phase going on (present exactly when end is
    CONTINUES).
    """

    phase_index: int
    round_index: int
    end: RoundEnd
    window_number: int
    elapsed_seconds: float
    schedule_rng: tuple[Any, ...]
    earlier_best: CheckpointRecord | None
    phase: SavedPhase | None

    def __post_init__(self) -> None:
        """Exceptions: ValueError when phase is present for an ended round
        or absent for a round whose phase goes on."""
        if (self.phase is not None) != (self.end is RoundEnd.CONTINUES):
            raise ValueError(
                f"a {self.end.value} round saves phase state only to continue"
            )


class LatestState(NamedTuple):
    """A run's latest/ as loaded for a resume (on the CPU): its directory,
    the model's state_dict (encoder.pt), the trainer's state, the encoder
    optimizer's state_dict (None: the phase froze the encoder) and the
    engine's head state (StepEngine.head_state's entries)."""

    directory: Path
    model: Mapping[str, Any]
    trainer: TrainerState
    encoder_optimizer: Mapping[str, Any] | None
    head_state: Mapping[str, Any]


def resume_position(trainer: TrainerState) -> tuple[int, int]:
    """Where a resumed run starts: (phase index, first round).

    Inputs: trainer. Output: (phase_index, round_index + 1), or
        (phase_index + 1, 0) when the saved round ended its phase.
    Side effects: none. Exceptions: ValueError when the run stopped with
        every dojo quarantined (a run that gave up on step failures saved
        no latest/ on that round, so it resumes from its last good one).

    Example:
        >>> resume_position(state)   # round 4 of phase 0 saved
        (0, 5)
    """
    if trainer.end is RoundEnd.RUN_STOPPED:
        raise ValueError("the saved run stopped early (every dojo quarantined)")
    if trainer.end is RoundEnd.PHASE_ENDED:
        return trainer.phase_index + 1, 0
    return trainer.phase_index, trainer.round_index + 1


def unkept_bests(
    run_directory: Path, phases: Sequence[str], trainer: TrainerState
) -> list[Path]:
    """The best directories (`<phase>_roundNNNN/`) a resume deletes: of the
    saved phase, every one but the best trainer names (a crash after a
    best's save leaves a newer one, whose round is trained again, or an
    older one not yet released); of later phases, all. Earlier phases'
    bests stay (one each, final).

    Inputs: run_directory, phases (the plan's names, in order), trainer.
    Output: the directories, sorted. Side effects: none (reads the
        directory). Exceptions: none.

    Example:
        >>> unkept_bests(run_dir, ["resident"], state)
        [WindowsPath('runs/a/resident_round0005')]
    """
    kept = _named_best(trainer)
    result: list[Path] = []
    for index, phase in enumerate(phases):
        if index < trainer.phase_index:
            continue
        stem = phase_stem(phase)
        for directory in run_directory.glob(f"{stem}_round*"):
            if _ROUND.fullmatch(directory.name[len(stem) :]) is None:
                continue
            # By name: a moved run directory keeps its named best
            if directory.is_dir() and (kept is None or directory.name != kept.name):
                result.append(directory)
    return sorted(result)


def _named_best(trainer: TrainerState) -> Path | None:
    """The saved phase's best directory, as trainer names it.

    Private helper - single consumer is unkept_bests.
    Inputs: trainer. Output: Path or None (the phase saved none).
    Side effects: none. Exceptions: none.
    """
    if trainer.phase is not None:
        best = trainer.phase.best
        return None if best is None else best.record.path
    # An ended phase's best is the run's earlier best, when it saved one
    record = trainer.earlier_best
    return None if record is None else record.path
