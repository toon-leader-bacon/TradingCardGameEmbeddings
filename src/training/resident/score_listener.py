"""RoundScoresCsvListener: every swept round's round scores, long form,
appended to a CSV (a run's scores.csv beside rounds.csv), one row per
(round, scalar), so selection metrics can be plotted against the dojo
losses after a run."""

import csv
from pathlib import Path

from src.training.recording.reports import CheckpointRecord, RoundReport
from src.training.resident.resident_records import ResidentRoundRecord

# scores.csv's columns
SCORES_HEADER = ("phase", "round_index", "scalar", "value")


class RoundScoresCsvListener:
    """Satisfies ResidentRunListener: writes record.scores; the object
    path's round and checkpoint calls do nothing here."""

    def __init__(self, path: Path) -> None:
        """Inputs: path (the CSV; created with SCORES_HEADER on the first
            round with scores, appended to after).
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> RoundScoresCsvListener(run_directory / "scores.csv")
        """
        self._path = path

    def on_round_end(self, report: RoundReport) -> None:
        """See RunListener: nothing (rounds.csv has the losses).
        Inputs: report. Output: none. Side effects: none.
        Exceptions: none."""

    def on_checkpoint(self, record: CheckpointRecord) -> None:
        """See RunListener: nothing. Inputs: record. Output: none.
        Side effects: none. Exceptions: none."""

    def on_resident_round(self, record: ResidentRoundRecord) -> None:
        """Append one row per scalar of a round with scores, by name.

        Inputs: record. Output: none.
        Side effects: appends to the CSV (its parent directories and
            header made on first write).
        Exceptions: OSError (the trainer logs and continues).

        Example:
            >>> listener.on_resident_round(record)   # scores.csv grows
        """
        if not record.scores:
            return
        is_new = not self._path.exists()
        if is_new:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if is_new:
                writer.writerow(SCORES_HEADER)
            for name in sorted(record.scores):
                value = record.scores[name]
                writer.writerow(
                    (record.phase, record.round_index, name, f"{value:.6f}")
                )
