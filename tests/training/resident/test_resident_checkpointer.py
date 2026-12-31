"""Tests for DirectoryResidentCheckpointer: one best per phase on disk,
latest/ with state.pt, and a checkpoint that loads back."""

import dataclasses
import random
from pathlib import Path

import pytest
import torch

from src.schema.game_id import GameId
from src.training.plan import TrainingPlan
from src.training.recording.reports import RoundReport
from src.training.resident.chunked_checkpoint import (
    load_chunked_checkpoint,
    load_trained_games,
)
from src.training.resident.resident_checkpointer import (
    LATEST_DIRECTORY,
    STATE_FILE,
    DirectoryResidentCheckpointer,
)
from src.training.resident.trainer_state import TRAINER_KEY, RoundEnd, TrainerState
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.model_fakes import model_spec
from tests.training.resident.resident_fakes import (
    HOLDOUT,
    chunked_model,
    phase,
    run_tables,
)

_PLAN = TrainingPlan((phase("a"), phase("b", name="q")), HOLDOUT, frozenset(), 4, 0)
_DOJO_GAMES = {
    "a": frozenset({GameId.MTG}),
    "b": frozenset({GameId.HEARTHSTONE}),
}


_TRAINER = TrainerState(
    0, 0, RoundEnd.PHASE_ENDED, 3, 12.5, random.Random(0).getstate(), None, None
)


def _report(round_index: int, phase_name: str = "p") -> RoundReport:
    return RoundReport(phase_name, round_index, 0, 0.0, {}, {}, frozenset())


class _Parts:
    def __init__(self, tmp_path: Path) -> None:
        self.model = chunked_model(run_tables(tmp_path / "data"))
        self.run = tmp_path / "run"
        self.run.mkdir()
        self.checkpointer = DirectoryResidentCheckpointer(
            self.run, model_spec(), _DOJO_GAMES
        )


def test_a_new_best_replaces_the_phase_previous_one(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    args = (parts.model, None, _PLAN)

    first = parts.checkpointer.save(*args, _report(0))
    other = parts.checkpointer.save(*args, _report(0, "q"))
    second = parts.checkpointer.save(*args, _report(1))
    parts.checkpointer.save_latest(parts.model, {}, None, _PLAN, _report(1), _TRAINER)

    assert not first.path.exists()
    assert second.path.name == "p_round0001" and other.path.exists()
    assert second.encoder_path.exists()
    assert not (second.path / STATE_FILE).exists()


def test_latest_holds_the_training_state(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    optimizer = torch.optim.AdamW(parts.model.parameters())

    head_state = {"heads": {"a": {"w": torch.ones(2)}}, "head_optimizers": {}}

    record = parts.checkpointer.save_latest(
        parts.model, head_state, optimizer, _PLAN, _report(0), _TRAINER
    )

    assert record.path == parts.run / LATEST_DIRECTORY
    state = torch.load(record.path / STATE_FILE, weights_only=False)
    assert set(state) == {"encoder_optimizer", "heads", "head_optimizers", TRAINER_KEY}
    assert state[TRAINER_KEY] == _TRAINER
    assert torch.equal(state["heads"]["a"]["w"], torch.ones(2))
    assert state["encoder_optimizer"] is not None


def test_a_head_state_may_not_name_the_encoder_optimizer(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    with pytest.raises(ValueError, match="encoder optimizer"):
        parts.checkpointer.save_latest(
            parts.model, {"encoder_optimizer": {}}, None, _PLAN, _report(0), _TRAINER
        )


def test_latest_loads_back_for_a_resume(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    assert parts.checkpointer.load_latest() is None
    head_state = {"heads": {"a": {"w": torch.ones(2)}}, "head_optimizers": {}}
    parts.checkpointer.save_latest(
        parts.model, head_state, None, _PLAN, _report(0), _TRAINER
    )

    latest = parts.checkpointer.load_latest()

    assert latest is not None
    assert latest.trainer == _TRAINER and latest.encoder_optimizer is None
    assert set(latest.head_state) == {"heads", "head_optimizers"}
    assert set(latest.model) == set(parts.model.state_dict())


def test_a_latest_saved_before_resume_existed_is_refused(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    parts.checkpointer.save_latest(parts.model, {}, None, _PLAN, _report(0), _TRAINER)
    state_path = parts.run / LATEST_DIRECTORY / STATE_FILE
    state = torch.load(state_path, weights_only=False)
    del state[TRAINER_KEY]
    torch.save(state, state_path)

    with pytest.raises(ValueError, match="no trainer state"):
        parts.checkpointer.load_latest()


def test_an_adopted_best_is_replaced_by_the_next(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    old = parts.checkpointer.save(parts.model, None, _PLAN, _report(0))
    resumed = DirectoryResidentCheckpointer(parts.run, model_spec(), _DOJO_GAMES)
    resumed.adopt_best("p", old)

    resumed.save(parts.model, None, _PLAN, _report(1))
    resumed.save_latest(parts.model, {}, None, _PLAN, _report(1), _TRAINER)

    assert not old.path.exists()


def test_a_replaced_best_stays_until_latest_names_the_new_one(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    first = parts.checkpointer.save(parts.model, None, _PLAN, _report(0))
    second = parts.checkpointer.save(parts.model, None, _PLAN, _report(1))

    # A crash here leaves latest/ (round 0's) naming a best still on disk
    assert first.path.exists() and second.path.exists()
    parts.checkpointer.save_latest(parts.model, {}, None, _PLAN, _report(1), _TRAINER)
    assert not first.path.exists() and second.path.exists()


def test_a_saved_model_loads_back(
    tmp_path: Path, fake_text_encoders: list[str]
) -> None:
    parts = _Parts(tmp_path)
    parts.model.eval()

    record = parts.checkpointer.save(parts.model, None, _PLAN, _report(0))
    loaded = load_chunked_checkpoint(record.path, CPU)

    expected = dict(parts.model.state_dict())
    assert all(torch.equal(loaded.state_dict()[k], v) for k, v in expected.items())


def test_a_checkpoint_records_the_games_trained_so_far(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    args = (parts.model, None, _PLAN)

    first = parts.checkpointer.save(*args, _report(0, "p"))
    second = parts.checkpointer.save(*args, _report(0, "q"))

    assert load_trained_games(first.path) == {GameId.MTG}
    assert load_trained_games(second.path) == {GameId.MTG, GameId.HEARTHSTONE}


def test_held_out_games_are_never_recorded_as_trained(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    holdout = dataclasses.replace(
        HOLDOUT, held_out_games=frozenset({GameId.HEARTHSTONE})
    )
    plan = dataclasses.replace(_PLAN, holdout=holdout)

    record = parts.checkpointer.save(parts.model, None, plan, _report(0, "q"))

    assert load_trained_games(record.path) == {GameId.MTG}
