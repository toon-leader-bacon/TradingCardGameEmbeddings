"""What a resident round produced, and the files it is recorded in.

A RoundRecord holds host floats only (read from the device once, at the
round's end). RoundRecorder writes it: one rounds.csv row per source (the
object trainer's format, so existing readers work), one round_totals.csv
row, and the `latest/` (and optionally `round<NNNN>/`) checkpoint in the
shared encoder-file format plus a resident manifest.json. A scored run
(RoundRecord.scores set) also gets scores.csv rows and a `best/`
checkpoint: the round with the highest selection value so far.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from src.encoder_model.card_encoder_model import CardEncoderModel
from src.evaluation.device_scoring.game_scores import MEAN_PREFIX
from src.schema.holdout import HoldoutSpec
from src.training.common.model_spec import ModelSpec
from src.training.common.recording.csv_table import append_csv_rows
from src.training.common.recording.encoder_files import (
    MANIFEST_FILE,
    EncoderFiles,
    staged_directory,
    write_encoder_files,
)
from src.training.resident_training.round_scorer import RoundScores
from src.training.common.recording.rounds_csv import (
    DojoStatus,
    RoundRow,
    append_round_rows,
)

ROUNDS_FILE = "rounds.csv"
ROUND_TOTALS_FILE = "round_totals.csv"
SAMPLES_FILE = "samples.csv"
SCORES_FILE = "scores.csv"
LATEST_DIRECTORY = "latest"
BEST_DIRECTORY = "best"
# scores.csv's game for the macro means over games
MEAN_GAME = "mean"
# rounds.csv's phase for every resident row, and its dojo name prefix
RESIDENT_PHASE = "resident"
_DOJO_PREFIX = "resident."
_ROUND_TOTALS_HEADER = (
    "round_index",
    "steps",
    "seconds",
    "learning_rate",
    "normalized_train_loss",
    "clipped_steps",
)
_SCORES_HEADER = ("round_index", "steps", "game", "scalar", "value")


@dataclass(frozen=True)
class SourceLoss:
    """Means over a round's train steps of one source, or over its fixed
    TEST batches: the loss and the matching constant-logit (InfoNCE) or
    uniform-student (KL) baseline."""

    loss: float
    baseline: float

    @property
    def normalized(self) -> float | None:
        """loss / baseline; None for a zero baseline. Inputs: none.
        Output: float or None. Side effects: none. Exceptions: none."""
        if self.baseline == 0:
            return None
        return self.loss / self.baseline


@dataclass(frozen=True)
class RoundRecord:
    """One finished round.

    round_index: 0-based. steps: optimizer steps so far (all rounds).
    seconds: the round's wall time. learning_rate: at the round's last
    step. train_loss_by_source / test_loss_by_source: by BatchSource.name
    (a source not drawn this round is absent from the train map).
    normalized_train_loss: mean over the round's steps of loss / baseline.
    clipped_steps: steps whose gradient norm exceeded max_grad_norm (0
    without clipping).
    scores: the round's RoundScorer result; None for an unscored run.
    """

    round_index: int
    steps: int
    seconds: float
    learning_rate: float
    train_loss_by_source: Mapping[str, SourceLoss]
    normalized_train_loss: float
    test_loss_by_source: Mapping[str, SourceLoss]
    clipped_steps: int
    scores: RoundScores | None = None

    def round_rows(self, elapsed_seconds: float) -> list[RoundRow]:
        """This round as rounds.csv rows: one per TEST source, phase
        RESIDENT_PHASE, dojo "resident.<source>", status ACTIVE, never
        quarantined.

        Inputs: elapsed_seconds (since the run started).
        Output: list[RoundRow], in test_loss_by_source's order.
        Side effects: none. Exceptions: none.

        Example:
            >>> record.round_rows(812.0)[0].dojo
            'resident.mtg.decks'
        """
        return [
            RoundRow(
                phase=RESIDENT_PHASE,
                round_index=self.round_index,
                step=self.steps,
                elapsed_seconds=elapsed_seconds,
                dojo=_DOJO_PREFIX + name,
                test_loss=value.loss,
                normalized_test_loss=value.normalized,
                status=DojoStatus.ACTIVE,
                quarantined=False,
            )
            for name, value in self.test_loss_by_source.items()
        ]


class RoundRecorder:
    """Writes each RoundRecord into the run directory. Construction touches
    no file (the trainer's constructor may build one under --check).

    Holds the best selection value written to best/ so far: the resident
    trainer never resumes a run, so it never needs restoring."""

    def __init__(
        self,
        run_directory: Path,
        spec: ModelSpec,
        holdout: HoldoutSpec,
        keep_round_encoders: bool,
    ) -> None:
        """Inputs: run_directory (created by the script before train()),
            spec (the run's, its stats_path the run directory's copy),
            holdout, keep_round_encoders.
        Output: none. Side effects: none. Exceptions: none."""
        self._run_directory = run_directory
        self._spec = spec
        self._holdout = holdout
        self._keep_round_encoders = keep_round_encoders
        self._best_value: float | None = None

    def record(
        self, record: RoundRecord, model: CardEncoderModel, elapsed_seconds: float
    ) -> None:
        """Append the CSV rows and write the round's checkpoints.

        Inputs: record, model (its state_dict is the encoder),
            elapsed_seconds.
        Output: none.
        Side effects: appends to rounds.csv and round_totals.csv; replaces
            latest/; writes round<NNNN>/ with keep_round_encoders (each
            through staged_directory + write_encoder_files + manifest.json);
            with record.scores, appends to scores.csv and replaces best/
            when the selection value beats every earlier round's.
        Exceptions: OSError; ValueError from write_encoder_files.

        Example:
            >>> recorder.record(record, model, 812.0)
        """
        run_directory = self._run_directory

        # The CSVs: one row per source, one round total
        _append_round_rows(run_directory, record, elapsed_seconds)
        _append_round_total(run_directory, record)

        # latest/ every round; round<NNNN>/ when kept
        self._write_checkpoint(run_directory / LATEST_DIRECTORY, record, model)
        if self._keep_round_encoders:
            name = round_directory_name(record.round_index)
            self._write_checkpoint(run_directory / name, record, model)

        # A scored round: its scores, and best/ when it is the best so far
        if record.scores is not None:
            _append_scores(run_directory, record, record.scores)
            if self._is_new_best(record.scores):
                self._write_checkpoint(run_directory / BEST_DIRECTORY, record, model)

    def _is_new_best(self, scores: RoundScores) -> bool:
        """Private helper - single consumer is record. Whether scores'
        selection value beats every earlier round's (a round without one
        never does); remembers it when it does.

        Inputs: scores. Output: bool. Side effects: may update the best
        value. Exceptions: none.
        """
        value = scores.selection_value
        if value is None or (
            self._best_value is not None and value <= self._best_value
        ):
            return False
        self._best_value = value
        return True

    def _write_checkpoint(
        self, directory: Path, record: RoundRecord, model: CardEncoderModel
    ) -> None:
        """Private helper - single consumer is record. staged_directory,
        write_encoder_files (model.state_dict(), the spec, the holdout),
        and manifest.json (the record, as JSON).

        Inputs: directory (final), record, model. Output: none.
        Side effects: replaces directory atomically. Exceptions: OSError.
        """
        files = EncoderFiles(
            model.state_dict(), self._spec, self._holdout, self._run_directory
        )
        with staged_directory(directory) as staging:
            write_encoder_files(staging, files)
            (staging / MANIFEST_FILE).write_text(_manifest_json(record))


def round_directory_name(round_index: int) -> str:
    """ "round<NNNN>" for a kept round's checkpoint.

    Inputs: round_index. Output: str. Side effects: none.
    Exceptions: none.

    Example:
        >>> round_directory_name(7)
        'round0007'
    """
    return f"round{round_index:04d}"


def _append_round_rows(
    run_directory: Path, record: RoundRecord, elapsed_seconds: float
) -> None:
    """Private helper - single consumer is RoundRecorder.record.
    record.round_rows appended to run_directory's rounds.csv
    (append_round_rows; the header is written on first use).

    Inputs: run_directory, record, elapsed_seconds. Output: none.
    Side effects: appends to the file. Exceptions: OSError.

    Example:
        >>> _append_round_rows(run_directory, record, 812.0)
    """
    append_round_rows(run_directory / ROUNDS_FILE, record.round_rows(elapsed_seconds))


def _append_round_total(run_directory: Path, record: RoundRecord) -> None:
    """Private helper - single consumer is RoundRecorder.record. One
    round_totals.csv row: round, steps, seconds, learning rate,
    normalized train loss, clipped steps (append_csv_rows).

    Inputs: run_directory, record. Output: none.
    Side effects: appends to the file. Exceptions: OSError.

    Example:
        >>> _append_round_total(run_directory, record)
    """
    row = (
        record.round_index,
        record.steps,
        record.seconds,
        record.learning_rate,
        record.normalized_train_loss,
        record.clipped_steps,
    )
    append_csv_rows(run_directory / ROUND_TOTALS_FILE, _ROUND_TOTALS_HEADER, [row])


def _append_scores(
    run_directory: Path, record: RoundRecord, scores: RoundScores
) -> None:
    """Private helper - single consumer is RoundRecorder.record. One
    scores.csv row per (game, scalar), then one per macro mean under game
    MEAN_GAME (the "mean." prefix dropped).

    Inputs: run_directory, record, scores. Output: none.
    Side effects: appends to the file. Exceptions: OSError.
    """
    rows: list[tuple[object, ...]] = [
        (record.round_index, record.steps, game.value, scalar, value)
        for game, scalars in scores.by_game.items()
        for scalar, value in scalars.items()
    ]
    rows += [
        (
            record.round_index,
            record.steps,
            MEAN_GAME,
            name.removeprefix(MEAN_PREFIX),
            value,
        )
        for name, value in scores.means.items()
    ]
    append_csv_rows(run_directory / SCORES_FILE, _SCORES_HEADER, rows)


def _manifest_json(record: RoundRecord) -> str:
    """Private helper - single consumer is RoundRecorder._write_checkpoint.
    The record as the checkpoint's manifest.json text.

    Inputs: record. Output: str (JSON, sorted keys).
    Side effects: none. Exceptions: none.

    Example:
        >>> json.loads(_manifest_json(record))["round_index"]
        7
    """
    document = {
        "phase": RESIDENT_PHASE,
        "round_index": record.round_index,
        "steps": record.steps,
        "seconds": record.seconds,
        "learning_rate": record.learning_rate,
        "normalized_train_loss": record.normalized_train_loss,
        "clipped_steps": record.clipped_steps,
        "train_loss_by_source": _losses_json(record.train_loss_by_source),
        "test_loss_by_source": _losses_json(record.test_loss_by_source),
    }
    if record.scores is not None:
        document["scores"] = _scores_json(record.scores)
    return json.dumps(document, indent=2, sort_keys=True)


def _scores_json(scores: RoundScores) -> dict[str, object]:
    """Private helper - single consumer is _manifest_json. The round's
    scores: per game, the macro means, the selection and its value.

    Inputs: scores. Output: JSON-ready dict. Side effects: none.
    Exceptions: none.
    """
    return {
        "by_game": {
            game.value: dict(scalars) for game, scalars in scores.by_game.items()
        },
        "means": dict(scores.means),
        "selection": scores.selection.name,
        "selection_value": scores.selection_value,
    }


def _losses_json(losses: Mapping[str, SourceLoss]) -> dict[str, dict[str, object]]:
    """Private helper - single consumer is _manifest_json. Each source's
    loss, baseline and normalized loss.

    Inputs: losses. Output: name -> JSON-ready dict.
    Side effects: none. Exceptions: none.
    """
    return {
        name: {
            "loss": value.loss,
            "baseline": value.baseline,
            "normalized": value.normalized,
        }
        for name, value in losses.items()
    }
