"""Tests for the closing log lines of a run."""

import logging
from pathlib import Path

import pytest

from src.training.recording.reports import (
    CheckpointRecord,
    RoundReport,
    SplitLoss,
    TrainingResult,
)
from src.training.recording.run_summary import log_run_summary


def test_the_summary_names_the_losses_and_files(
    caplog: pytest.LogCaptureFixture,
) -> None:
    report = RoundReport("p", 2, 30, 1.0, {"d": SplitLoss(0.2, 0.4)}, {}, frozenset())
    best = CheckpointRecord(
        Path("run/p_round0002"), Path("run/p_round0002/e.pt"), report
    )
    caplog.set_level(logging.INFO)

    log_run_summary(
        TrainingResult(report, best, "too many failures"),
        Path("run/rounds.csv"),
        Path("run/run.log"),
    )

    text = caplog.text
    assert "stopped early: too many failures" in text
    assert "d: 0.2 (0.500x baseline)" in text
    assert "p_round0002" in text and "rounds.csv" in text and "run.log" in text
