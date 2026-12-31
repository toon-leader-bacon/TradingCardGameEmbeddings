"""Tests for trainer_state.py (where a resume starts, which bests are
stale), the TrainerState invariant, and trimming a round CSV."""

import random
from pathlib import Path

import pytest

from src.training.recording.reports import CheckpointRecord, RoundReport
from src.training.recording.run_listener import trim_round_rows
from src.training.resident.trainer_state import (
    RoundEnd,
    TrainerState,
    resume_position,
    unkept_bests,
)

_RNG = random.Random(0).getstate()


def _report() -> RoundReport:
    return RoundReport("main", 3, 0, 0.0, {}, {}, frozenset())


def _state(phase_index: int, round_index: int, end: RoundEnd) -> TrainerState:
    return TrainerState(phase_index, round_index, end, 0, 0.0, _RNG, None, None)


def test_a_resume_starts_after_the_saved_round_or_at_the_next_phase() -> None:
    assert resume_position(_state(1, 4, RoundEnd.PHASE_ENDED)) == (2, 0)
    with pytest.raises(ValueError, match="stopped early"):
        resume_position(_state(0, 4, RoundEnd.RUN_STOPPED))


def test_phase_state_is_kept_exactly_when_the_phase_goes_on() -> None:
    with pytest.raises(ValueError, match="only to continue"):
        _state(0, 4, RoundEnd.CONTINUES)


def test_a_resume_keeps_earlier_phases_and_the_named_best(tmp_path: Path) -> None:
    for name in (
        "warm_round0001",
        "main_round0002",
        "main_round0003",
        "main_round0005",
        "main_rounds",
    ):
        (tmp_path / name).mkdir()
    named = CheckpointRecord(tmp_path / "main_round0003", tmp_path, _report())
    state = TrainerState(1, 4, RoundEnd.PHASE_ENDED, 0, 0.0, _RNG, named, None)

    unkept = unkept_bests(tmp_path, ["warm", "main"], state)

    assert [path.name for path in unkept] == ["main_round0002", "main_round0005"]


def test_round_rows_past_the_saved_round_are_dropped(tmp_path: Path) -> None:
    path = tmp_path / "rounds.csv"
    path.write_text(
        "phase,round_index,value\nwarm,0,a\nwarm,1,b\nwarm,2,c\nmain,0,d\n", newline=""
    )

    assert trim_round_rows(path, ["warm", "main"], "warm", 1) == 2
    assert path.read_text().splitlines() == [
        "phase,round_index,value",
        "warm,0,a",
        "warm,1,b",
    ]
    assert trim_round_rows(tmp_path / "absent.csv", ["warm"], "warm", 0) == 0


def test_a_csv_without_round_columns_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="phase, round_index"):
        trim_round_rows(path, ["warm"], "warm", 0)
