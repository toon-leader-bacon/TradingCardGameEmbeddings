"""Observer hooks on a training run. The rounds CSV format itself is
../../common/recording/rounds_csv.py's; CsvRunListener turns each
RoundReport into its rows."""

import logging
from pathlib import Path
from typing import Callable, Protocol

from src.training.common.recording.csv_table import append_csv_rows
from src.training.common.recording.rounds_csv import (
    DojoStatus,
    RoundRow,
    append_round_rows,
)
from src.training.object_training.recording.reports import (
    CheckpointRecord,
    RoundReport,
)

logger = logging.getLogger(__name__)


_CHECKPOINTS_HEADER = ("phase", "round_index", "step", "path", "encoder_path")


class RunListener(Protocol):
    def on_round_end(self, report: RoundReport) -> None:
        """Called after each round's evaluation. Side effects: listener-defined
        (must not mutate the model). Exceptions: the Trainer logs and skips
        them, so a listener bug cannot stop a run."""
        ...

    def on_checkpoint(self, record: CheckpointRecord) -> None:
        """Called after a checkpoint is written. Same contract as on_round_end."""
        ...


class LoggingRunListener:
    """Logs each round's per-dojo TEST losses (raw and normalized) and each
    checkpoint path."""

    def on_round_end(self, report: RoundReport) -> None:
        """Log per-dojo losses, e.g. "color_mask=1.2345 (0.62x baseline)";
        held-out dojos follow in their own "untrained heads" group, since
        their loss is a never-trained head's.
        Input: RoundReport. Output: None. Side effects: emits log lines.
        Exceptions: none."""
        losses = _format_losses(report, lambda name: name not in report.held_out)
        untrained = _format_losses(report, lambda name: name in report.held_out)
        if untrained:
            losses += f" | untrained heads (held out): {untrained}"
        saturated = sorted(
            name
            for name, status in report.statuses.items()
            if status is DojoStatus.SATURATED
        )
        logger.info(
            "[%s] round %d (step %d) test loss: %s | saturated: %s | quarantined: %s",
            report.phase,
            report.round_index,
            report.step,
            losses,
            saturated,
            sorted(report.quarantined),
        )

    def on_checkpoint(self, record: CheckpointRecord) -> None:
        """Log the checkpoint path. Input: CheckpointRecord. Output: None.
        Side effects: emits a log line. Exceptions: none."""
        logger.info("checkpoint written: %s", record.path)


def _format_losses(report: RoundReport, include: Callable[[str], bool]) -> str:
    """Private helper - single consumer is LoggingRunListener.

    Inputs: report; include (dojo name -> whether to list it).
    Output: "name=loss (Nx baseline), ..." for the included dojos, in
        per_dojo_test_loss order; "" if none.
    Side effects: none. Exceptions: none.
    """
    return ", ".join(
        f"{name}={split_loss.loss:.4f} ({split_loss.normalized:.2f}x baseline)"
        for name, split_loss in report.per_dojo_test_loss.items()
        if include(name)
    )


class CsvRunListener:
    """Appends every round's per-dojo TEST losses, and every checkpoint, to
    two CSV files that can be tailed or loaded with pandas during an
    overnight run.

    `rounds_path` gets one row per (round, dojo): a RoundRow.
    Long (one row per dojo) rather than wide (one column per dojo), since a
    phase's dojo set can differ from the next phase's. `checkpoints_path`
    (default: rounds_path with "_checkpoints" appended to its stem) gets
    one row per checkpoint, columns _CHECKPOINTS_HEADER. Each file starts
    with a header row on first write and is appended to thereafter, so a
    run can resume writing into an existing log without truncating it.

    Constructing a listener has no side effect: parent directories are
    created on first write.
    """

    def __init__(self, rounds_path: Path, checkpoints_path: Path | None = None) -> None:
        self._rounds_path = rounds_path
        self._checkpoints_path = checkpoints_path or rounds_path.with_name(
            rounds_path.stem + "_checkpoints" + rounds_path.suffix
        )

    def on_round_end(self, report: RoundReport) -> None:
        """Append one CSV row per dojo scored this round.

        Input: RoundReport. Output: None.
        Side effects: appends to rounds_path, creating it (and its parent
            directories, with a header) on first call.
        Exceptions: OSError on write failure; ValueError if rounds_path
            exists with a different header (e.g. written before
            elapsed_seconds existed). The Trainer logs and skips both, same
            as any other listener call.
        """
        append_round_rows(self._rounds_path, _round_rows_of(report))

    def on_checkpoint(self, record: CheckpointRecord) -> None:
        """Append one CSV row for this checkpoint.

        Input: CheckpointRecord. Output: None.
        Side effects: appends to checkpoints_path, creating it (and its
            parent directories, with a header) on first call.
        Exceptions: same as on_round_end.
        """
        report = record.report
        row = [
            report.phase,
            report.round_index,
            report.step,
            record.path,
            record.encoder_path,
        ]
        append_csv_rows(self._checkpoints_path, _CHECKPOINTS_HEADER, [row])


def _round_rows_of(report: RoundReport) -> list[RoundRow]:
    """One RoundRow per dojo scored in report, in per_dojo_test_loss order;
    status None for a dojo the report has no status for."""
    return [
        RoundRow(
            phase=report.phase,
            round_index=report.round_index,
            step=report.step,
            elapsed_seconds=report.elapsed_seconds,
            dojo=name,
            test_loss=split_loss.loss,
            normalized_test_loss=split_loss.normalized,
            status=report.statuses.get(name),
            quarantined=name in report.quarantined,
        )
        for name, split_loss in report.per_dojo_test_loss.items()
    ]
