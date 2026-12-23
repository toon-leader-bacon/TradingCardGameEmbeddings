"""Tests for the offline final check: its config, its refusals, its output
directory, and one checkpoint scored on TEST over its own X."""

import csv
import json
import logging
import math
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pytest
import torch

from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.encoder_model.chunked.card_groups import CardGroups
from src.evaluation.device_scoring.deck_auc import DeckAucView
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
from src.training.model_spec import DiskTierSpec, FeatureCacheSpec
from src.training.resident.final_check import (
    final_settings_json,
    require_final_games,
    require_trained_games,
    run_final_check,
    score_checkpoint,
    shared_holdout,
)
from src.training.resident.final_check_config import (
    FinalCheckConfig,
    FinalCheckpoint,
)
from src.training.resident.final_check_output import (
    PER_DECK_FILE,
    PER_DECK_HEADER,
    SCORES_FILE,
    SCORES_HEADER,
    FinalCheckOutput,
)
from src.training.resident.final_check_scores import CheckpointScores, HostGameScores
from src.training.resident.final_encoders import (
    FrozenMeanControl,
    FrozenMeanEmbedder,
    UntrainedControl,
)
from src.training.resident.game_scoring import scoring_set_of
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.model_fakes import model_spec
from tests.training.resident.resident_fakes import chunked_model, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import two_games
from tests.encoder_model.chunked.chunk_batch_fakes import packed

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
            ({"decks": EvaluationDeckSpec(count=8, seed=-1)}, "decks.seed"),
            ({"bootstrap_draws": 0}, "bootstrap_draws"),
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
        assert config.bootstrap_draws == 1000

    def test_controls_parse(self) -> None:
        raw = {
            "name": "final",
            "device": "cpu",
            "bootstrap_draws": 50,
            "checkpoints": [
                {"label": "a", "directory": "d"},
                {"label": "u", "directory": "d", "control": "untrained", "seed": 3},
                {"label": "f", "directory": "d", "control": "frozen_mean"},
            ],
            "games": ["gundam"],
        }

        config = parse_final_check(ConfigSection(raw, "final_check"))

        kinds = [checkpoint.kind for checkpoint in config.checkpoints]
        assert [kind.name for kind in kinds] == [
            "trained",
            "untrained_seed3",
            "frozen_mean",
        ]
        assert kinds[1] == UntrainedControl(3) and kinds[2] == FrozenMeanControl()
        assert config.bootstrap_draws == 50

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"colour": 1}, "colour"),
            (
                {"labels": [{"game": "mtg", "grouping": "g", "parquets": ["x"]}]},
                "not a scored game",
            ),
            ({"checkpoints": [{"label": "a"}]}, "directory"),
            (
                {"checkpoints": [{"label": "a", "directory": "d", "control": "x"}]},
                "not a control",
            ),
            (
                {"checkpoints": [{"label": "a", "directory": "d", "seed": 1}]},
                "seed",
            ),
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
        b = FinalCheckpoint("b", Path("runs/a"), FrozenMeanControl())

        assert output.pending((a, b)) == (a, b)
        output.append(a, _scores(GameId.MTG, {"x": 0.5}), {})
        output.append(b, _scores(GameId.MTG, {"x": 0.75}), {})

        assert output.pending((a, b)) == ()
        assert _csv(tmp_path / "final" / SCORES_FILE) == [
            list(SCORES_HEADER),
            ["a", "runs/a", "trained", "mean.x", "0.500000", "", ""],
            ["a", "runs/a", "trained", "mtg.x", "0.500000", "", ""],
            ["b", "runs/a", "frozen_mean", "mean.x", "0.750000", "", ""],
            ["b", "runs/a", "frozen_mean", "mtg.x", "0.750000", "", ""],
        ]

    @pytest.mark.parametrize(
        "reused",
        [
            FinalCheckpoint("a", Path("runs/other")),
            FinalCheckpoint("a", Path("runs/a"), UntrainedControl(0)),
        ],
    )
    def test_a_label_reused_for_another_entry_is_refused(
        self, tmp_path: Path, reused: FinalCheckpoint
    ) -> None:
        output = FinalCheckOutput(tmp_path / "final", "{}")
        output.append(FinalCheckpoint("a", Path("runs/a")), _scores(GameId.MTG), {})

        with pytest.raises(ValueError, match="new label"):
            output.pending((reused,))

    def test_an_older_scores_file_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "final").mkdir()
        (tmp_path / "final" / SCORES_FILE).write_text(
            "checkpoint,directory,scalar,value\n"
        )
        output = FinalCheckOutput(tmp_path / "final", "{}")

        with pytest.raises(ValueError, match="new name"):
            output.pending((FinalCheckpoint("a", Path("runs/a")),))

    def test_deck_aucs_carry_intervals_and_per_deck_rows(self, tmp_path: Path) -> None:
        output = FinalCheckOutput(tmp_path / "final", "{}")
        scores = _scores(
            GameId.MTG,
            {"deck_auc.all": 0.7, "effective_rank": 3.0},
            [0.6, 0.8, math.nan],
        )
        intervals = scores.intervals(200, seed=0)

        output.append(FinalCheckpoint("a", Path("runs/a")), scores, intervals)

        rows = _csv(tmp_path / "final" / SCORES_FILE)
        by_name = {row[3]: row for row in rows[1:]}
        lower, upper = (float(v) for v in by_name["mtg.deck_auc.all"][5:])
        assert 0.6 <= lower <= upper <= 0.8
        assert by_name["mtg.effective_rank"][5:] == ["", ""]
        assert by_name["mean.deck_auc.all"][5:] == ["", ""]
        decks = _csv(tmp_path / "final" / PER_DECK_FILE)
        assert decks[0] == list(PER_DECK_HEADER)
        assert [row[4] for row in decks[1:]] == ["0.600000", "0.800000", ""]
        assert {row[2] for row in decks[1:]} == {"all"}


class TestIntervals:
    def test_a_game_s_interval_ignores_the_other_games(self) -> None:
        mtg = _host(GameId.MTG, {"deck_auc.all": 0.7}, [0.5, 0.7, 0.9, 0.6])
        gundam = _host(GameId.GUNDAM, {"deck_auc.all": 0.6}, [0.4, 0.8])

        alone = CheckpointScores((mtg,)).intervals(300, seed=4)
        both = CheckpointScores((gundam, mtg)).intervals(300, seed=4)

        assert both["mtg.deck_auc.all"] == alone["mtg.deck_auc.all"]
        assert set(both) == {"mtg.deck_auc.all", "gundam.deck_auc.all"}

    def test_a_view_with_no_finite_deck_has_no_interval(self) -> None:
        host = _host(GameId.MTG, {"deck_auc.all": 0.7}, [math.nan, math.nan])
        assert host.deck_auc_intervals(100, np.random.default_rng(0)) == {}


class TestFrozenMean:
    def test_chunk_vectors_average_by_their_weights(self) -> None:
        vectors = torch.tensor(
            [[[1.0, 0.0], [3.0, 2.0], [9.0, 9.0]], [[5.0, 5.0], [7.0, 7.0], [0.0, 0.0]]]
        )
        weights = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        batch = packed(vectors, weights, torch.zeros((2, 3), dtype=torch.int32))

        embedded = FrozenMeanEmbedder()(batch, CardGroups.singletons(2, CPU))

        assert torch.equal(embedded, torch.tensor([[2.0, 1.0], [0.0, 0.0]]))


def _host(
    game: GameId, scalars: dict[str, float], all_view: list[float] | None = None
) -> HostGameScores:
    """One game's host scores; all_view: the ALL view's per-deck AUCs."""
    if all_view is None:
        return HostGameScores(game, scalars, {}, ())
    uuids = tuple(UUID(int=index + 1) for index in range(len(all_view)))
    return HostGameScores(game, scalars, {DeckAucView.ALL: np.array(all_view)}, uuids)


def _scores(
    game: GameId,
    scalars: dict[str, float] | None = None,
    all_view: list[float] | None = None,
) -> CheckpointScores:
    return CheckpointScores((_host(game, scalars or {"x": 0.5}, all_view),))


def _csv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.reader(file))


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
    scalars = score_checkpoint(config.checkpoints[0], sets, config, shelf).scalars()

    games = {name.split(".")[0] for name in scalars}
    assert games == {"mtg", "gundam", "mean"}
    assert all(torch.isfinite(torch.tensor(value)) for value in scalars.values())

    # Each control over the same X: its own numbers, every game scored
    # (the fake checkpoint is itself seed 0's untrained model)
    for kind in (UntrainedControl(7), FrozenMeanControl()):
        control = FinalCheckpoint(kind.name, directory, kind)
        own = score_checkpoint(control, sets, config, shelf).scalars()
        assert set(own) == set(scalars)
        assert own != scalars


def test_two_entries_without_a_disk_tier_warn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    trained = frozenset({GameId.MTG})
    first = _checkpoint_files(tmp_path / "a", HOLDOUT, trained)
    control = FinalCheckpoint("f", first.directory, FrozenMeanControl())
    monkeypatch.setattr(
        "src.training.resident.final_check.final_games_of",
        lambda config, holdout, shelf: {},
    )
    monkeypatch.setattr(
        "src.training.resident.final_check.score_checkpoint",
        lambda checkpoint, sets, config, shelf: _scores(GameId.MTG),
    )
    disk = FeatureCacheSpec(
        vram=None, disk=DiskTierSpec(tmp_path / "cache.sqlite", capacity_mib=1)
    )
    shelf: Any = None

    for name, cache, warned in (("x", None, True), ("y", disk, False)):
        caplog.clear()
        config = _config(name=name, checkpoints=(first, control), feature_cache=cache)
        with caplog.at_level(logging.WARNING):
            run_final_check(config, shelf, tmp_path / "out")
        assert ("disk tier" in caplog.text) is warned
