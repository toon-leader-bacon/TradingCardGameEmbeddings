"""Persisting an object-trainer run: a weights snapshot plus the
encoder-only files (../../common/recording/encoder_files.py, which also
reads them back) and this trainer's manifest."""

import json
import re
import shutil
from pathlib import Path
from typing import Protocol, Sequence

import torch

from src.dojos.dojo import Dojo
from src.training.common.model_spec import ModelSpec
from src.training.common.recording.encoder_files import (
    ENCODER_FILE,
    MANIFEST_FILE,
    EncoderFiles,
    staged_directory,
    write_encoder_files,
)
from src.training.object_training.plan import TrainingPlan
from src.training.object_training.recording.reports import CheckpointRecord, RoundReport
from src.training.object_training.trainable_encoder import TrainableEncoder

_STATE_FILE = "state.pt"
_LATEST_DIRECTORY = "latest"


class Checkpointer(Protocol):
    def save(
        self,
        model: TrainableEncoder,
        dojos: Sequence[Dojo],
        optimizer: torch.optim.Optimizer,
        plan: TrainingPlan,
        report: RoundReport,
    ) -> CheckpointRecord:
        """Write a checkpoint.

        Inputs: model, dojos, optimizer, plan, report.
        Output: CheckpointRecord. Side effects: writes files.
        Exceptions: OSError on write failure (Trainer catches, logs and
            carries on). Implementations write to a temp directory and
            rename, so a crash never leaves a half-written checkpoint.
        """
        ...

    def save_latest(
        self,
        model: TrainableEncoder,
        dojos: Sequence[Dojo],
        optimizer: torch.optim.Optimizer,
        plan: TrainingPlan,
        report: RoundReport,
    ) -> CheckpointRecord:
        """Write the most recent round's weights, replacing the previous
        latest checkpoint.

        Inputs, output, exceptions: as save.
        Side effects: replaces the latest checkpoint only; bests are never
            touched.
        """
        ...


class DirectoryCheckpointer:
    """Writes checkpoint subdirectories under a run directory, keeping only
    the best checkpoint of each phase (`<phase>_round<NNNN>/`; a new best
    deletes the phase's previous one) and the latest round (`latest/`,
    replaced every round). Each checkpoint holds the full model, so without
    pruning a run would grow by about 1.2 GB (ModernBERT-base) or more
    (optimizer state when the encoder trains) per round.
    The checkpoints CSV still lists every best ever written; only the last
    per phase is on disk.

    Each holds `state.pt` (a weights snapshot: model + optimizer + dojo
    heads, keyed by dojo name; NOT yet resumable mid-run since tracker/rng/
    phase position are not saved), the encoder files (`encoder.pt` from
    encoder_only_state_dict(), the seam for Hugging Face export;
    `model_spec.yaml`, the architecture; `holdout.json`, plan.holdout, so
    evaluation can label cards by the tiers the run trained with; see
    write_encoder_files), plus the plan/report manifest.

    With keep_round_encoders, save_latest also writes the round's
    encoder-only files and manifest (no `state.pt`) to `round<NNNN>/`,
    never pruned: for evaluating a run at every round.

    Inputs (constructor): run_directory (Path), spec (the run's ModelSpec,
        its stats_path already the run directory's copy:
        with_run_whitening_stats), keep_round_encoders (bool, default
        False).
    """

    def __init__(
        self, run_directory: Path, spec: ModelSpec, keep_round_encoders: bool = False
    ) -> None:
        self._run_directory = run_directory
        self._spec = spec
        self._keep_round_encoders = keep_round_encoders
        # Phase name -> the directory of its current best checkpoint
        self._best_by_phase: dict[str, Path] = {}

    def save(
        self,
        model: TrainableEncoder,
        dojos: Sequence[Dojo],
        optimizer: torch.optim.Optimizer,
        plan: TrainingPlan,
        report: RoundReport,
    ) -> CheckpointRecord:
        """Write a new best checkpoint for report's phase and delete that
        phase's previous best.

        Inputs: model, dojos (their trainable_parameters are saved),
            optimizer, plan, report.
        Output: CheckpointRecord with both paths.
        Side effects: creates files under run_directory; deletes the
            phase's previous best directory once the new one is complete.
        Exceptions: OSError on write failure (the previous best is kept).

        Example:
            >>> DirectoryCheckpointer(Path("runs/a"), spec).save(m, ds, opt, plan, rep)
        """
        directory = self._directory_for(report)
        result = self._write_checkpoint(
            directory, model, dojos, optimizer, plan, report
        )

        # Only once the new best is complete: drop the phase's previous one
        previous = self._best_by_phase.get(report.phase)
        if previous is not None and previous != directory:
            shutil.rmtree(previous, ignore_errors=True)
        self._best_by_phase[report.phase] = directory
        return result

    def save_latest(
        self,
        model: TrainableEncoder,
        dojos: Sequence[Dojo],
        optimizer: torch.optim.Optimizer,
        plan: TrainingPlan,
        report: RoundReport,
    ) -> CheckpointRecord:
        """Write run_directory/latest/, replacing the previous latest.

        Inputs, output, exceptions: as save.
        Side effects: replaces run_directory/latest/; with
            keep_round_encoders, also writes run_directory/round<NNNN>/.

        Example:
            >>> checkpointer.save_latest(m, ds, opt, plan, rep).path.parent.name
            'latest'
        """
        directory = self._run_directory / _LATEST_DIRECTORY
        record = self._write_checkpoint(
            directory, model, dojos, optimizer, plan, report
        )
        if self._keep_round_encoders:
            self._write_round_encoder(model, plan, report)
        return record

    def _write_round_encoder(
        self, model: TrainableEncoder, plan: TrainingPlan, report: RoundReport
    ) -> None:
        """Write round<NNNN>/ (encoder files, manifest) via a staging
        directory, as _write_checkpoint does.
        Inputs: model, plan, report. Output: none.
        Side effects: replaces run_directory/round<NNNN>/.
        Exceptions: OSError on write failure."""
        directory = self._run_directory / f"round{report.round_index:04d}"
        with staged_directory(directory) as staging:
            self._write_encoder_files(staging, model, plan)
            self._write_manifest(staging, plan, report)

    def _write_checkpoint(
        self,
        directory: Path,
        model: TrainableEncoder,
        dojos: Sequence[Dojo],
        optimizer: torch.optim.Optimizer,
        plan: TrainingPlan,
        report: RoundReport,
    ) -> CheckpointRecord:
        """Write every checkpoint file into directory, replacing it whole.

        Inputs: directory, then as save. Output: CheckpointRecord.
        Side effects: replaces directory. Exceptions: OSError on write
            failure. A failure while writing files leaves directory as it
            was; a failure in the final swap (old directory deleted, rename
            fails) loses it - for latest/ that means no latest checkpoint
            until the next round.
        """
        # A crash mid-write never leaves a half-written checkpoint
        with staged_directory(directory) as staging:
            self._write_state(staging, model, dojos, optimizer)
            self._write_encoder_files(staging, model, plan)
            self._write_manifest(staging, plan, report)
        return CheckpointRecord(
            directory / _STATE_FILE, directory / ENCODER_FILE, report
        )

    def _directory_for(self, report: RoundReport) -> Path:
        """run_directory/<phase>_round<NNNN>, phase name made filename-safe."""
        phase = re.sub(r"[^A-Za-z0-9_.-]", "_", report.phase)
        return self._run_directory / f"{phase}_round{report.round_index:04d}"

    def _write_state(
        self,
        directory: Path,
        model: TrainableEncoder,
        dojos: Sequence[Dojo],
        optimizer: torch.optim.Optimizer,
    ) -> None:
        """model + optimizer state and each dojo's head weights (positional
        lists keyed by dojo name)."""
        heads = {
            dojo.name: [p.detach().cpu() for p in dojo.trainable_parameters()]
            for dojo in dojos
        }
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "dojo_heads": heads,
        }
        torch.save(state, directory / _STATE_FILE)

    def _write_encoder_files(
        self, directory: Path, model: TrainableEncoder, plan: TrainingPlan
    ) -> None:
        """encoder.pt, model_spec.yaml and holdout.json: the published
        artifact (see write_encoder_files)."""
        files = EncoderFiles(
            weights=model.encoder_only_state_dict(),
            spec=self._spec,
            holdout=plan.holdout,
            run_directory=self._run_directory,
        )
        write_encoder_files(directory, files)

    def _write_manifest(
        self, directory: Path, plan: TrainingPlan, report: RoundReport
    ) -> None:
        """manifest.json: the report (each dojo's TEST loss, baseline and
        normalized loss) plus repr(plan), for reproducibility."""
        manifest = {
            "phase": report.phase,
            "round_index": report.round_index,
            "step": report.step,
            "elapsed_seconds": report.elapsed_seconds,
            "per_dojo_test_loss": {
                name: {
                    "loss": split_loss.loss,
                    "baseline_loss": split_loss.baseline_loss,
                    "normalized": split_loss.normalized,
                }
                for name, split_loss in report.per_dojo_test_loss.items()
            },
            "statuses": {n: s.value for n, s in report.statuses.items()},
            "quarantined": sorted(report.quarantined),
            "plan": repr(plan),
        }
        (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2))
