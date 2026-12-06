"""Tests for the checkpoint directory helpers both checkpointers share."""

from pathlib import Path

from src.training.recording.checkpoint_directories import PhaseBests, round_directory
from src.training.recording.reports import RoundReport


def _report(phase: str, round_index: int) -> RoundReport:
    return RoundReport(phase, round_index, 0, 0.0, {}, {}, frozenset())


def test_a_round_directory_names_the_phase_safely(tmp_path: Path) -> None:
    assert (
        round_directory(tmp_path, _report("warm up/1", 3)).name == "warm_up_1_round0003"
    )


def test_a_new_best_deletes_the_phase_previous_one(tmp_path: Path) -> None:
    first, second, other = tmp_path / "a1", tmp_path / "a2", tmp_path / "b1"
    for directory in (first, second, other):
        directory.mkdir()
    bests = PhaseBests()

    bests.replace("a", first)
    bests.replace("b", other)
    bests.replace("a", second)
    bests.replace("a", second)

    assert not first.exists()
    assert second.exists() and other.exists()
