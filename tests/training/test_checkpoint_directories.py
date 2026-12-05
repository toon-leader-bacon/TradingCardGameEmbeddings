"""Tests for the checkpoint directory helpers both checkpointers share."""

from pathlib import Path

import pytest

from src.training.recording.checkpoint_directories import (
    PhaseBests,
    replace_directory,
    round_directory,
)
from src.training.recording.reports import RoundReport


def _report(phase: str, round_index: int) -> RoundReport:
    return RoundReport(phase, round_index, 0, 0.0, {}, {}, frozenset())


def test_a_round_directory_names_the_phase_safely(tmp_path: Path) -> None:
    assert (
        round_directory(tmp_path, _report("warm up/1", 3)).name == "warm_up_1_round0003"
    )


class TestReplaceDirectory:
    def test_the_new_contents_replace_the_old(self, tmp_path: Path) -> None:
        target = tmp_path / "latest"
        target.mkdir()
        (target / "old.txt").write_text("old")

        replace_directory(
            target, lambda staging: (staging / "new.txt").write_text("new")
        )

        assert sorted(p.name for p in target.iterdir()) == ["new.txt"]
        assert not (tmp_path / "latest.tmp").exists()

    def test_a_failed_write_keeps_the_old_directory(self, tmp_path: Path) -> None:
        target = tmp_path / "latest"
        target.mkdir()
        (target / "old.txt").write_text("old")

        def failing(staging: Path) -> None:
            (staging / "half.txt").write_text("half")
            raise OSError("disk full")

        with pytest.raises(OSError, match="disk full"):
            replace_directory(target, failing)

        assert sorted(p.name for p in target.iterdir()) == ["old.txt"]
        assert not (tmp_path / "latest.tmp").exists()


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
