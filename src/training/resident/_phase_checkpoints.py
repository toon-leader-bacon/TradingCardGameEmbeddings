"""PhaseCheckpoints: ResidentTrainer's per-round saves (private to it).

After each round: on a swept round, the round is saved as its phase's
best when the run's CheckpointSelection prefers it (listeners told of the
save), before the round's head resets; latest/ is saved last, with the
trainer's state, under the round's report. Failures are logged, never
raised: a failed save leaves the phase's best unchanged.
"""

import logging
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import torch

from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.plan import TrainingPlan
from src.training.recording.reports import CheckpointRecord, RoundReport
from src.training.recording.run_listener import RunListener
from src.training.resident.checkpoint_selection import (
    CheckpointSelection,
    SelectionEntry,
)
from src.training.resident.resident_checkpointer import ResidentCheckpointer
from src.training.resident.trainer_state import PhaseBest, TrainerState

logger = logging.getLogger(__name__)


class RoundReports(NamedTuple):
    """The round's report (resident losses), the sweep's (same phase,
    round and step; None: no sweep) and the round scores (empty unless
    swept with round scorers)."""

    resident: RoundReport
    sweep: RoundReport | None
    scores: Mapping[str, float]


class SavedParts(NamedTuple):
    """What every checkpoint holds besides the optimizer: the model, and
    for latest/ the engine's head state (head_state: StepEngine.head_state,
    read at each save)."""

    model: ChunkedCardModel
    head_state: Callable[[], Mapping[str, Any]]


class PhaseCheckpoints:
    """A run's best and latest saves, round by round (module docstring)."""

    def __init__(
        self,
        checkpointer: ResidentCheckpointer | None,
        saved: SavedParts,
        plan: TrainingPlan,
        selection: CheckpointSelection,
        listeners: Sequence[RunListener],
    ) -> None:
        """Inputs: checkpointer (None: never save), saved (the parts every
            checkpoint holds), plan (saved with each checkpoint),
            selection (judges swept rounds), listeners (told of each best).
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> checkpoints = PhaseCheckpoints(ckpt, saved, plan, selection, [])
        """
        self._checkpointer = checkpointer
        self._saved = saved
        self._plan = plan
        self._selection = selection
        self._listeners = listeners

    @property
    def enabled(self) -> bool:
        """Whether rounds are saved at all. Inputs: none. Output: bool.
        Side effects: none. Exceptions: none."""
        return self._checkpointer is not None

    def best_of(
        self,
        reports: RoundReports,
        best: PhaseBest | None,
        optimizer: torch.optim.Optimizer | None,
        dojo_names: tuple[str, ...],
    ) -> PhaseBest | None:
        """On a swept round, save it as the phase best when the selection
        prefers it (SelectionEntry of the sweep report and the round
        scores against best's; the best is stored under the sweep report,
        so sweeps are compared with sweeps), notifying listeners. Called
        before the round's head resets, so a best holds the heads its
        round scored. A failure is logged; best is returned unchanged then.

        Inputs: reports (the round's), best (the phase's so far),
            optimizer (the encoder's; None when the phase freezes it),
            dojo_names (the phase's).
        Output: the phase's best so far (None without a checkpointer).
        Side effects: writes a checkpoint; notifies listeners; logs.
        Exceptions: none.

        Example:
            >>> best = checkpoints.best_of(reports, best, encoder, names)
        """
        checkpointer = self._checkpointer
        if checkpointer is None:
            return None

        # A new best only on a sweep: every dojo scored at the same weights
        sweep = reports.sweep
        if sweep is not None:
            entry = SelectionEntry(sweep, reports.scores)
            incumbent = None if best is None else best.entry
            if self._selection.is_new_best(entry, incumbent, dojo_names):
                record = self._saved_best(checkpointer, optimizer, sweep)
                best = best if record is None else PhaseBest(record, entry)
                _log_new_best(self._selection, entry, record)
        return best

    def save_latest(
        self,
        report: RoundReport,
        optimizer: torch.optim.Optimizer | None,
        trainer: TrainerState,
    ) -> None:
        """Save latest/ under report with the trainer's state (called last
        at a round's end, after its head resets and window decision, so a
        resume starts the next round with nothing to replay). A failure is
        logged.

        Inputs: report (the round's resident report), optimizer (the
            encoder's or None), trainer. Output: none.
        Side effects: writes latest/; logs. Exceptions: none.

        Example:
            >>> checkpoints.save_latest(report, encoder, trainer_state)
        """
        checkpointer = self._checkpointer
        if checkpointer is None:
            return
        saved = self._saved
        try:
            checkpointer.save_latest(
                saved.model, saved.head_state(), optimizer, self._plan, report, trainer
            )
        except Exception:
            logger.error("latest checkpoint save failed", exc_info=True)

    def _saved_best(
        self,
        checkpointer: ResidentCheckpointer,
        optimizer: torch.optim.Optimizer | None,
        report: RoundReport,
    ) -> CheckpointRecord | None:
        """Save report's round as its phase's best and tell the listeners.

        Private helper - single caller is best_of.
        Inputs: checkpointer, optimizer (as best_of), report.
        Output: the record, or None when the save failed (logged).
        Side effects: writes a checkpoint; notifies listeners.
        Exceptions: none.
        """
        try:
            record = checkpointer.save(self._saved.model, optimizer, self._plan, report)
        except Exception:
            logger.error("checkpoint save failed", exc_info=True)
            return None
        for listener in self._listeners:
            try:
                listener.on_checkpoint(record)
            except Exception:
                logger.warning("listener failed in on_checkpoint", exc_info=True)
        return record


def _log_new_best(
    selection: CheckpointSelection,
    entry: SelectionEntry,
    record: CheckpointRecord | None,
) -> None:
    """Log a saved best with the selection that chose it and its value.

    Private helper - single caller is PhaseCheckpoints.best_of.
    Inputs: selection, entry (the chosen round's), record (None: the save
        failed, nothing logged). Output: none. Side effects: one log line.
    Exceptions: none.
    """
    if record is None:
        return
    scalar = selection.scalar
    score = None if scalar is None else entry.scores.get(scalar)
    value = "" if score is None else f" = {score:.4f}"
    logger.info(
        "new best %s (round %d) by %s%s",
        record.path,
        entry.report.round_index,
        selection.name,
        value,
    )
