"""Tests for DirectoryResidentCheckpointer: one best per phase on disk,
latest/ with state.pt, and a checkpoint that loads back."""

import dataclasses
from pathlib import Path

import torch

from src.schema.game_id import GameId
from src.training.plan import TrainingPlan
from src.training.recording.reports import RoundReport
from src.training.resident.chunked_checkpoint import (
    load_chunked_checkpoint,
    load_trained_games,
)
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.resident_checkpointer import (
    LATEST_DIRECTORY,
    STATE_FILE,
    DirectoryResidentCheckpointer,
)
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.model_fakes import model_spec
from tests.training.resident.resident_fakes import (
    HOLDOUT,
    FakeDojo,
    chunked_model,
    phase,
    run_tables,
    typed,
)

_PLAN = TrainingPlan((phase("a"), phase("b", name="q")), HOLDOUT, frozenset(), 4, 0)
_DOJO_GAMES = {
    "a": frozenset({GameId.MTG}),
    "b": frozenset({GameId.HEARTHSTONE}),
}


def _report(round_index: int, phase_name: str = "p") -> RoundReport:
    return RoundReport(phase_name, round_index, 0, 0.0, {}, {}, frozenset())


class _Parts:
    def __init__(self, tmp_path: Path) -> None:
        self.model = chunked_model(run_tables(tmp_path / "data"))
        self.dojos = {
            "a": FakeDojo("a", self.model.output_dim),
            "b": FakeDojo("b", 4, headless=True),
        }
        self.heads = HeadOptimizers()
        for name, dojo in self.dojos.items():
            self.heads.register(name, dojo.head())
        self.run = tmp_path / "run"
        self.run.mkdir()
        self.checkpointer = DirectoryResidentCheckpointer(
            self.run, model_spec(), _DOJO_GAMES
        )


def test_a_new_best_replaces_the_phase_previous_one(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    args = (parts.model, parts.heads, typed(parts.dojos), None, _PLAN)

    first = parts.checkpointer.save(*args, _report(0))
    other = parts.checkpointer.save(*args, _report(0, "q"))
    second = parts.checkpointer.save(*args, _report(1))

    assert not first.path.exists()
    assert second.path.name == "p_round0001" and other.path.exists()
    assert second.encoder_path.exists()
    assert not (second.path / STATE_FILE).exists()


def test_latest_holds_the_training_state(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    optimizer = torch.optim.AdamW(parts.model.parameters())

    record = parts.checkpointer.save_latest(
        parts.model, parts.heads, typed(parts.dojos), optimizer, _PLAN, _report(0)
    )

    assert record.path == parts.run / LATEST_DIRECTORY
    state = torch.load(record.path / STATE_FILE)
    assert set(state["heads"]) == {"a"}
    assert set(state["head_optimizers"]) == {"a"}
    assert state["encoder_optimizer"] is not None


def test_a_saved_model_loads_back(
    tmp_path: Path, fake_text_encoders: list[str]
) -> None:
    parts = _Parts(tmp_path)
    parts.model.eval()

    record = parts.checkpointer.save(
        parts.model, parts.heads, typed(parts.dojos), None, _PLAN, _report(0)
    )
    loaded = load_chunked_checkpoint(record.path, CPU)

    expected = dict(parts.model.state_dict())
    assert all(torch.equal(loaded.state_dict()[k], v) for k, v in expected.items())


def test_a_checkpoint_records_the_games_trained_so_far(tmp_path: Path) -> None:
    parts = _Parts(tmp_path)
    args = (parts.model, parts.heads, typed(parts.dojos), None, _PLAN)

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

    record = parts.checkpointer.save(
        parts.model, parts.heads, typed(parts.dojos), None, plan, _report(0, "q")
    )

    assert load_trained_games(record.path) == {GameId.MTG}
