"""Resident checkpoints: the Checkpointer protocol's save / save_latest,
typed on the resident parts.

Each checkpoint is written by save_chunked_model through
replace_directory (a crash never leaves a half-written one). Retention as
the object trainer: `<phase>_round<NNNN>/` holds the phase's best round
(a new best deletes the previous one);
`latest/` also holds state.pt (the encoder optimizer's state, every dojo
head's weights and every head optimizer's state). No resume in v1. Every
checkpoint records the games trained so far: the games of the diet dojos
of every phase up to and including the round's, less the held-out games
(a dojo may read one, but it has no TRAIN rows to train on).
"""

from pathlib import Path
from typing import Any, Mapping, Protocol

import torch

from src.dojos.resident.resident_dojo import ResidentDojo
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.schema.game_id import GameId
from src.training.plan import TrainingPlan
from src.training.recording.checkpoint_directories import PhaseBests, round_directory
from src.utils.directory_swap import replace_directory
from src.training.recording.reports import CheckpointRecord, RoundReport
from src.training.resident.chunked_checkpoint import ENCODER_FILE, save_chunked_model
from src.training.resident.chunked_model_spec import ChunkedModelSpec
from src.training.resident.head_optimizers import HeadOptimizers

STATE_FILE = "state.pt"
LATEST_DIRECTORY = "latest"


class ResidentCheckpointer(Protocol):
    """Where the resident trainer's checkpoints go."""

    def save(
        self,
        model: ChunkedCardModel,
        heads: HeadOptimizers,
        dojos: Mapping[str, ResidentDojo[Any, Any]],
        optimizer: torch.optim.Optimizer | None,
        plan: TrainingPlan,
        report: RoundReport,
    ) -> CheckpointRecord:
        """Save report's round as a phase best.

        Inputs: the run's parts (optimizer None when the phase trains no
            encoder), plan, report.
        Output: CheckpointRecord. Side effects: writes files.
        Exceptions: OSError.
        """
        ...

    def save_latest(
        self,
        model: ChunkedCardModel,
        heads: HeadOptimizers,
        dojos: Mapping[str, ResidentDojo[Any, Any]],
        optimizer: torch.optim.Optimizer | None,
        plan: TrainingPlan,
        report: RoundReport,
    ) -> CheckpointRecord:
        """Save report's round as latest/, with state.pt.

        Inputs: as save. Output: CheckpointRecord. Side effects: writes
            files. Exceptions: OSError.
        """
        ...


class DirectoryResidentCheckpointer:
    """Writes checkpoints under a run directory, with the run's model
    spec (so the saved spec is the one the model was built from)."""

    def __init__(
        self,
        run_directory: Path,
        spec: ChunkedModelSpec,
        dojo_games: Mapping[str, frozenset[GameId]],
    ) -> None:
        """Inputs: run_directory (exists), spec (the config's model:),
            dojo_games (each dojo's games, every diet dojo included).
        Output: none (constructor). Side effects: none. Exceptions: none.

        Example:
            >>> DirectoryResidentCheckpointer(run.run_directory, config.model, dojo_games)
        """
        self._run_directory = run_directory
        self._spec = spec
        self._dojo_games = dict(dojo_games)
        self._bests = PhaseBests()

    def save(
        self,
        model: ChunkedCardModel,
        heads: HeadOptimizers,
        dojos: Mapping[str, ResidentDojo[Any, Any]],
        optimizer: torch.optim.Optimizer | None,
        plan: TrainingPlan,
        report: RoundReport,
    ) -> CheckpointRecord:
        """report's round into `<phase>_round<NNNN>/` (the model only), then
        the phase's previous best deleted.

        Inputs, exceptions: as ResidentCheckpointer.save (on OSError the
            previous best is kept).
        Side effects: writes the directory; deletes the phase's previous
            best once the new one is complete.
        Output: CheckpointRecord(directory, directory/encoder.pt, report).

        Example:
            >>> record = checkpointer.save(model, heads, dojos, optimizer, plan, report)
        """
        directory = round_directory(self._run_directory, report)
        self._write(directory, model, plan, report.phase, state=None)
        self._bests.replace(report.phase, directory)
        return _record_of(directory, report)

    def save_latest(
        self,
        model: ChunkedCardModel,
        heads: HeadOptimizers,
        dojos: Mapping[str, ResidentDojo[Any, Any]],
        optimizer: torch.optim.Optimizer | None,
        plan: TrainingPlan,
        report: RoundReport,
    ) -> CheckpointRecord:
        """report's round into `latest/`, with state.pt.

        Inputs, side effects, exceptions: as ResidentCheckpointer.save.
        Output: CheckpointRecord(latest, latest/encoder.pt, report).

        Example:
            >>> checkpointer.save_latest(model, heads, dojos, optimizer, plan, report)
        """
        directory = self._run_directory / LATEST_DIRECTORY
        state = _training_state(heads, dojos, optimizer)
        self._write(directory, model, plan, report.phase, state)
        return _record_of(directory, report)

    def _write(
        self,
        directory: Path,
        model: ChunkedCardModel,
        plan: TrainingPlan,
        phase: str,
        state: dict[str, Any] | None,
    ) -> None:
        """Write the checkpoint through replace_directory.

        Private helper - consumers are save and save_latest.
        Inputs: directory, model, plan (its holdout and phases), phase (the
            round's), state (state.pt's contents, or None). Output: none.
        Side effects: replaces directory. Exceptions: OSError (the staging
            directory is removed; directory is left as it was unless the
            final swap fails).
        """

        trained = _trained_games(plan, phase, self._dojo_games)

        def write(staging: Path) -> None:
            save_chunked_model(staging, model, self._spec, plan.holdout, trained)
            if state is not None:
                torch.save(state, staging / STATE_FILE)

        replace_directory(directory, write)


def _trained_games(
    plan: TrainingPlan, phase: str, dojo_games: Mapping[str, frozenset[GameId]]
) -> frozenset[GameId]:
    """The games of the diet dojos of plan's phases up to and including
    phase, less plan.holdout's held-out games (never trained on).

    Private helper - single caller is DirectoryResidentCheckpointer._write.
    Inputs: plan, phase (one of its phases), dojo_games.
    Output: frozenset. Side effects: none.
    Exceptions: KeyError for a diet dojo dojo_games lacks; ValueError for
        a phase the plan lacks.
    """
    names = [p.name for p in plan.phases]
    if phase not in names:
        raise ValueError(f"phase {phase!r} is not in the plan")
    phases = plan.phases[: names.index(phase) + 1]
    read = {game for p in phases for name in p.dojo_names for game in dojo_games[name]}
    return frozenset(read - plan.holdout.held_out_games)


def _training_state(
    heads: HeadOptimizers,
    dojos: Mapping[str, ResidentDojo[Any, Any]],
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, Any]:
    """state.pt's contents: {"encoder_optimizer": state_dict or None,
    "heads": {dojo: head state_dict}, "head_optimizers":
    heads.state_dict()}, after a device synchronize (benched state may
    still be copying).

    Private helper - single caller is save_latest.
    Inputs: heads, dojos, optimizer. Output: dict.
    Side effects: synchronizes the device. Exceptions: none.
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    head_states: dict[str, Any] = {}
    for name, dojo in dojos.items():
        head = dojo.head()
        if head is not None:
            head_states[name] = head.state_dict()
    return {
        "encoder_optimizer": None if optimizer is None else optimizer.state_dict(),
        "heads": head_states,
        "head_optimizers": heads.state_dict(),
    }


def _record_of(directory: Path, report: RoundReport) -> CheckpointRecord:
    """CheckpointRecord(directory, its encoder file, report).

    Private helper - consumers are save and save_latest.
    Inputs: directory, report. Output: CheckpointRecord.
    Side effects: none. Exceptions: none.
    """
    return CheckpointRecord(directory, directory / ENCODER_FILE, report)
