"""Tests for RoundScoresCsvListener: swept rounds' scores, long form."""

import csv
from pathlib import Path

from src.training.resident.resident_records import (
    ResidentRoundRecord,
    ResidentRunListener,
)
from src.training.resident.score_listener import SCORES_HEADER, RoundScoresCsvListener


def _record(round_index: int, scores: dict[str, float]) -> ResidentRoundRecord:
    return ResidentRoundRecord("p", round_index, (), None, {}, 0, scores)


def test_rounds_with_scores_append_one_row_per_scalar(tmp_path: Path) -> None:
    path = tmp_path / "run" / "scores.csv"
    listener = RoundScoresCsvListener(path)

    listener.on_resident_round(_record(0, {}))
    assert not path.exists()
    listener.on_resident_round(_record(1, {"mean.effective_rank": 9.5, "a.x": 0.25}))
    listener.on_resident_round(_record(2, {"a.x": 0.5}))

    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))
    assert tuple(rows[0]) == SCORES_HEADER
    assert rows[1:] == [
        ["p", "1", "a.x", "0.250000"],
        ["p", "1", "mean.effective_rank", "9.500000"],
        ["p", "2", "a.x", "0.500000"],
    ]


def test_the_trainer_finds_it_as_a_resident_listener(tmp_path: Path) -> None:
    assert isinstance(RoundScoresCsvListener(tmp_path / "s.csv"), ResidentRunListener)
