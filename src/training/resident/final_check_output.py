"""The final check's output directory (final_check.py's module docstring
gives the files): settings.json fixed on first use, per_deck.csv then
scores.csv appended to per entry, scores.csv being the commit.
"""

import csv
import io
import logging
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from src.training.resident.final_check_config import FinalCheckpoint
from src.training.resident.final_check_scores import CheckpointScores

_logger = logging.getLogger(__name__)

SETTINGS_FILE = "settings.json"
SCORES_FILE = "scores.csv"
SCORES_HEADER = ("checkpoint", "directory", "kind", "scalar", "value", "lo95", "hi95")
PER_DECK_FILE = "per_deck.csv"
PER_DECK_HEADER = ("checkpoint", "game", "view", "deck_uuid", "auc")


class FinalCheckOutput:
    """The output directory: settings.json fixed on first use, per_deck.csv
    then scores.csv appended to per entry."""

    def __init__(self, directory: Path, settings: str) -> None:
        """Inputs: directory, settings (final_settings_json's).
        Output: none.
        Side effects: creates directory and writes settings.json when
            absent.
        Exceptions: ValueError when settings.json holds other settings.

        Example:
            >>> output = FinalCheckOutput(root / "final", settings)
        """
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / SETTINGS_FILE
        if path.exists():
            if path.read_text(encoding="utf-8") != settings:
                raise ValueError(
                    f"{path} holds other settings (games, decks, labels, holdout or "
                    "re-ingested snapshots); score into a new name"
                )
        else:
            path.write_text(settings, encoding="utf-8")
        self._directory = directory

    @property
    def directory(self) -> Path:
        """The directory. Inputs: none. Output: Path. Side effects: none.
        Exceptions: none."""
        return self._directory

    def pending(
        self, checkpoints: tuple[FinalCheckpoint, ...]
    ) -> tuple[FinalCheckpoint, ...]:
        """The entries scores.csv lacks, in order; the scored ones are
        logged as skipped.

        Inputs: checkpoints. Output: tuple.
        Side effects: reads scores.csv; logs.
        Exceptions: ValueError for a scores.csv with another header, or a
            scored label recorded with another directory or kind.

        Example:
            >>> output.pending(config.checkpoints)
            (FinalCheckpoint(label='base_s1', directory=..., kind=...),)
        """
        scored = self._scored_entries()
        result: list[FinalCheckpoint] = []
        for checkpoint in checkpoints:
            recorded = scored.get(checkpoint.label)
            if recorded is None:
                result.append(checkpoint)
                continue
            wanted = (checkpoint.directory.as_posix(), checkpoint.kind.name)
            if recorded != wanted:
                raise ValueError(
                    f"label {checkpoint.label!r} was scored as {recorded[1]} of "
                    f"{recorded[0]}, not {wanted[1]} of {wanted[0]}; give the entry a "
                    "new label"
                )
            _logger.info("%s already scored on TEST; skipped", checkpoint.label)
        return tuple(result)

    def append(
        self,
        checkpoint: FinalCheckpoint,
        scores: CheckpointScores,
        intervals: Mapping[str, tuple[float, float]],
    ) -> None:
        """Append checkpoint's per-deck AUCs to per_deck.csv, then one row
        per scalar (sorted by name, with its interval where intervals has
        one) to scores.csv; each file's header first when it is new, each
        file in one write.

        Inputs: checkpoint, scores, intervals (CheckpointScores.intervals').
        Output: none.
        Side effects: appends to both files. Exceptions: OSError.

        Example:
            >>> output.append(checkpoint, scores, scores.intervals(1000, 0))
        """
        directory = checkpoint.directory.as_posix()

        # The per-deck AUCs first: scores.csv is the commit
        deck_rows = [
            (
                checkpoint.label,
                host.game.value,
                view.value,
                str(deck_uuid),
                "" if np.isnan(auc) else f"{auc:.6f}",
            )
            for host in scores.games
            for view, values in host.per_deck.items()
            for deck_uuid, auc in zip(host.deck_uuids, values.tolist())
        ]
        _append_rows(self._directory / PER_DECK_FILE, PER_DECK_HEADER, deck_rows)

        # One row per scalar, a deck AUC with its interval
        scalars = scores.scalars()
        score_rows: list[tuple[str, ...]] = []
        for name in sorted(scalars):
            interval = intervals.get(name)
            lower, upper = (
                ("", "")
                if interval is None
                else (f"{interval[0]:.6f}", f"{interval[1]:.6f}")
            )
            score_rows.append(
                (
                    checkpoint.label,
                    directory,
                    checkpoint.kind.name,
                    name,
                    f"{scalars[name]:.6f}",
                    lower,
                    upper,
                )
            )
        _append_rows(self._directory / SCORES_FILE, SCORES_HEADER, score_rows)

    def _scored_entries(self) -> dict[str, tuple[str, str]]:
        """Each label scores.csv holds -> (its directory, its kind); empty
        without the file.

        Private helper - single caller is pending.
        Inputs: none. Output: dict. Side effects: reads scores.csv.
        Exceptions: ValueError for another header or a label with two
            directories or kinds.
        """
        path = self._directory / SCORES_FILE
        result: dict[str, tuple[str, str]] = {}
        if not path.exists():
            return result
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))
        if not rows or tuple(rows[0]) != SCORES_HEADER:
            raise ValueError(
                f"{path} does not start with {list(SCORES_HEADER)}: score into a new "
                "name"
            )
        for label, directory, kind, *_ in rows[1:]:
            if result.setdefault(label, (directory, kind)) != (directory, kind):
                raise ValueError(
                    f"{path}: label {label!r} has two directories or kinds"
                )
        return result


def _append_rows(
    path: Path, header: tuple[str, ...], rows: Sequence[tuple[str, ...]]
) -> None:
    """Append rows to the CSV at path, header first when it is new, in one
    write.

    Private helper - consumers are FinalCheckOutput.append's two files.
    Inputs: path, header, rows. Output: none.
    Side effects: creates or appends to path. Exceptions: OSError.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    if not path.exists():
        writer.writerow(header)
    writer.writerows(rows)
    with path.open("a", encoding="utf-8", newline="") as file:
        file.write(buffer.getvalue())
