"""Tests for the offline final check: its config, its refusals, its output
directory, and one checkpoint scored on TEST over its own X."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.final_check_parsing import (
    DEFAULT_FINAL_EMBED_ROWS,
    parse_final_check,
)
from src.training.resident.chunked_checkpoint import (
    HOLDOUT_FILE,
    TRAINED_GAMES_FILE,
    save_chunked_model,
)
from src.training.resident.final_check import (
    SCORES_FILE,
    SCORES_HEADER,
    FinalCheckConfig,
    FinalCheckOutput,
    FinalCheckpoint,
    final_settings_json,
    require_final_games,
    require_trained_games,
    score_checkpoint,
    shared_holdout,
)
from src.training.resident.game_scoring import scoring_set_of
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.model_fakes import model_spec
from tests.training.resident.resident_fakes import chunked_model, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import two_games

# Gundam held out at TEST, Gwent at VALIDATION
HOLDOUT = HoldoutSpec(
    3,
    (8, 1, 1),
    frozenset({GameId.GUNDAM, GameId.GWENT}),
    (8, 1, 1),
    frozenset({GameId.GWENT}),
)
DECKS = EvaluationDeckSpec(count=8, seed=0, min_cards=2)


def _config(**changes: Any) -> FinalCheckConfig:
    fields: dict[str, Any] = {
        "name": "final",
        "device": CPU,
        "feature_cache": None,
        "checkpoints": (FinalCheckpoint("a", Path("runs/a")),),
        "games": (GameId.MTG, GameId.GUNDAM),
        "decks": DECKS,
        "labels": (),
        "embed_rows": 64,
    }
    fields.update(changes)
    return FinalCheckConfig(**fields)


def _checkpoint_files(
    directory: Path, holdout: HoldoutSpec, trained: frozenset[GameId]
) -> FinalCheckpoint:
    """A checkpoint directory holding only its holdout and trained games."""
    directory.mkdir(parents=True)
    (directory / HOLDOUT_FILE).write_text(holdout.to_json())
    (directory / TRAINED_GAMES_FILE).write_text(
        json.dumps(sorted(g.value for g in trained))
    )
    return FinalCheckpoint(directory.name, directory)


class TestConfig:
    @pytest.mark.parametrize(
        ("changes", "match"),
        [
            ({"name": "a/b"}, "plain directory name"),
            ({"name": ".."}, "plain directory name"),
            ({"checkpoints": ()}, "needs a checkpoint"),
            ({"games": ()}, "needs a game"),
            (
                {
                    "checkpoints": (
                        FinalCheckpoint("a", Path("x")),
                        FinalCheckpoint("a", Path("y")),
                    )
                },
                "labels repeat",
            ),
            ({"games": (GameId.MTG, GameId.MTG)}, "games repeat"),
            ({"embed_rows": 0}, "embed_rows"),
        ],
    )
    def test_bad_configs_are_refused(self, changes: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            _config(**changes)

    def test_the_yaml_parses(self) -> None:
        raw = {
            "name": "final",
            "device": "cpu",
            "checkpoints": [{"label": "a", "directory": "runs/a/best"}],
            "games": ["mtg", "gundam"],
            "decks": {"count": 100},
            "labels": [
                {"game": "gundam", "grouping": "color", "parquets": ["x.parquet"]}
            ],
        }

        config = parse_final_check(ConfigSection(raw, "final_check"))

        assert config.checkpoints == (FinalCheckpoint("a", Path("runs/a/best")),)
        assert config.games == (GameId.MTG, GameId.GUNDAM)
        assert config.decks.count == 100
        assert config.labels[0].grouping == "color"
        assert config.embed_rows == DEFAULT_FINAL_EMBED_ROWS
        assert config.feature_cache is None

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"colour": 1}, "colour"),
            (
                {"labels": [{"game": "mtg", "grouping": "g", "parquets": ["x"]}]},
                "not a scored game",
            ),
            ({"checkpoints": [{"label": "a"}]}, "directory"),
        ],
    )
    def test_bad_yaml_is_refused(self, change: dict[str, Any], match: str) -> None:
        raw: dict[str, Any] = {
            "name": "final",
            "device": "cpu",
            "checkpoints": [{"label": "a", "directory": "d"}],
            "games": ["gundam"],
        }
        raw.update(change)
        with pytest.raises(ValueError, match=match):
            parse_final_check(ConfigSection(raw, "final_check"))


class TestRefusals:
    def test_a_validation_tier_game_has_no_test_split(self) -> None:
        require_final_games((GameId.MTG, GameId.GUNDAM), HOLDOUT)
        with pytest.raises(ValueError, match="gwent"):
            require_final_games((GameId.MTG, GameId.GWENT), HOLDOUT)

    def test_a_game_neither_trained_nor_held_out_is_refused(
        self, tmp_path: Path
    ) -> None:
        checkpoint = _checkpoint_files(tmp_path / "a", HOLDOUT, frozenset({GameId.MTG}))

        require_trained_games(checkpoint, (GameId.MTG, GameId.GUNDAM), HOLDOUT)
        with pytest.raises(ValueError, match="hearthstone"):
            require_trained_games(checkpoint, (GameId.HEARTHSTONE,), HOLDOUT)

    def test_checkpoints_must_share_a_holdout(self, tmp_path: Path) -> None:
        trained = frozenset({GameId.MTG})
        first = _checkpoint_files(tmp_path / "a", HOLDOUT, trained)
        same = _checkpoint_files(tmp_path / "b", HOLDOUT, trained)
        other = _checkpoint_files(tmp_path / "c", HoldoutSpec.no_holdout(), trained)

        assert shared_holdout((first, same)) == HOLDOUT
        with pytest.raises(ValueError, match="'c' was trained under another"):
            shared_holdout((first, same, other))


class TestOutput:
    def test_settings_sort_games_and_record_the_snapshots(self) -> None:
        stamps = {GameId.MTG: {"cards": "m"}, GameId.GUNDAM: {"cards": "g"}}
        reordered = _config(games=(GameId.GUNDAM, GameId.MTG))

        settings = final_settings_json(_config(), HOLDOUT, stamps)

        document = json.loads(settings)
        assert document["games"] == ["gundam", "mtg"]
        assert document["snapshots"]["mtg"] == {"cards": "m"}
        assert final_settings_json(reordered, HOLDOUT, stamps) == settings

    def test_other_settings_are_refused(self, tmp_path: Path) -> None:
        FinalCheckOutput(tmp_path / "final", "{}")
        FinalCheckOutput(tmp_path / "final", "{}")
        with pytest.raises(ValueError, match="other settings"):
            FinalCheckOutput(tmp_path / "final", '{"games": []}')

    def test_scored_checkpoints_are_skipped_once_written(self, tmp_path: Path) -> None:
        output = FinalCheckOutput(tmp_path / "final", "{}")
        a = FinalCheckpoint("a", Path("runs/a"))
        b = FinalCheckpoint("b", Path("runs/b"))

        assert output.pending((a, b)) == (a, b)
        output.append(a, {"mtg.x": 0.5, "mean.x": 0.25})
        output.append(b, {"mean.x": 0.75})

        assert output.pending((a, b)) == ()
        with (tmp_path / "final" / SCORES_FILE).open(newline="") as file:
            rows = list(csv.reader(file))
        assert tuple(rows[0]) == SCORES_HEADER
        assert rows[1:] == [
            ["a", "runs/a", "mean.x", "0.250000"],
            ["a", "runs/a", "mtg.x", "0.500000"],
            ["b", "runs/b", "mean.x", "0.750000"],
        ]

    def test_a_label_reused_for_another_directory_is_refused(
        self, tmp_path: Path
    ) -> None:
        output = FinalCheckOutput(tmp_path / "final", "{}")
        output.append(FinalCheckpoint("a", Path("runs/a")), {"mean.x": 0.5})

        with pytest.raises(ValueError, match="new label"):
            output.pending((FinalCheckpoint("a", Path("runs/other")),))


class _Shelf:
    """The card snapshots of two_games."""

    def __init__(self, files: dict[GameId, Any]) -> None:
        self._files = files

    def card_snapshot(self, game: GameId) -> Any:
        return self._files[game].card_snapshot


def test_a_checkpoint_is_scored_over_its_own_x(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_text_encoders: list[str]
) -> None:
    # A model trained on MTG alone: Gundam's keys are not in its registry
    files = two_games(tmp_path / "data")
    mtg_x = ChunkTables.build(
        {GameId.MTG: files[GameId.MTG].chunk_snapshot}, frozen_encoder(), CPU
    )
    model = chunked_model(mtg_x)
    directory = tmp_path / "checkpoint"
    save_chunked_model(directory, model, model_spec(), HOLDOUT, frozenset({GameId.MTG}))
    monkeypatch.setattr(
        ChunkSnapshot,
        "default_directory",
        staticmethod(lambda game, kind: tmp_path / "data" / game.value / kind.value),
    )
    config = _config(checkpoints=(FinalCheckpoint("a", directory),))
    sets = [
        scoring_set_of(files[game].card_snapshot, HOLDOUT, None, (), DECKS, Split.TEST)
        for game in config.games
    ]

    shelf: Any = _Shelf(files)  # a two-game shelf
    scalars = score_checkpoint(config.checkpoints[0], sets, config, shelf)

    games = {name.split(".")[0] for name in scalars}
    assert games == {"mtg", "gundam", "mean"}
    assert all(torch.isfinite(torch.tensor(value)) for value in scalars.values())
