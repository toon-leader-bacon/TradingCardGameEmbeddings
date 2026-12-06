"""RunTeachers: refusals before anything loads, and one load per
(name, game)."""

from typing import Any

import pytest

from src.schema.game_id import GameId
from src.schema.splits import Split
from src.teacher.neighbour_rules import TopKNeighbours
from src.teacher.teacher_settings import PpmiSvdOptions, TeacherSettings, TeacherViews
from src.training.resident import run_teachers
from src.training.resident.run_teachers import RunTeachers
from tests.dojos.tensor_tables.deck_table_fakes import HOLDOUT


def _views() -> TeacherViews:
    settings = TeacherSettings((GameId.MTG,), PpmiSvdOptions(8), TopKNeighbours(4))
    return TeacherViews({Split.TRAIN: settings, Split.VALIDATION: settings})


def test_unknown_names_and_games_are_refused() -> None:
    teachers = RunTeachers(None, HOLDOUT, {"ppmi": _views()})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not in the config's teachers"):
        teachers.teachers_of("ghost", GameId.MTG)
    with pytest.raises(ValueError, match="no gundam teacher"):
        teachers.teachers_of("ppmi", GameId.GUNDAM)


def test_each_teacher_loads_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[GameId] = []

    def fake_teachers_for(game: GameId, *args: Any) -> dict[Any, Any]:
        calls.append(game)
        return {}

    monkeypatch.setattr(run_teachers, "teachers_for", fake_teachers_for)
    teachers = RunTeachers(None, HOLDOUT, {"ppmi": _views()})  # type: ignore[arg-type]
    teachers.teachers_of("ppmi", GameId.MTG)
    teachers.teachers_of("ppmi", GameId.MTG)
    assert calls == [GameId.MTG]
