"""The log lines that close a training run, for either trainer."""

import logging
from pathlib import Path

from src.training.recording.reports import TrainingResult

_logger = logging.getLogger(__name__)


def log_run_summary(result: TrainingResult, rounds_csv: Path, run_log: Path) -> None:
    """Log why the run ended, its final per-dojo VALIDATION loss, and where
    the best checkpoint, the rounds CSV and the log are.

    Inputs: result, rounds_csv, run_log. Output: none.
    Side effects: logs. Exceptions: none.

    Example:
        >>> log_run_summary(trainer.run(), run / "rounds.csv", run / "run.log")
    """
    _logger.info("stopped early: %s", result.stopped_early_reason or "no")
    if result.final_report is not None:
        _logger.info("final round %d VALIDATION loss:", result.final_report.round_index)
        losses = result.final_report.per_dojo_validation_loss
        for name, split_loss in sorted(losses.items()):
            _logger.info(
                "  %s: %.4g (%.3fx baseline)",
                name,
                split_loss.loss,
                split_loss.normalized,
            )
    if result.best_checkpoint is not None:
        _logger.info("best checkpoint: %s", result.best_checkpoint.path)
    _logger.info("rounds: %s", rounds_csv)
    _logger.info("log: %s", run_log)
