import copy
import logging
import re
from pathlib import Path
from typing import Any

import pytest
import torch

from src.data_refinement.deck_box.deck_box import DeckBox
from src.schema.game_id import GameId
from src.training.common.config_parsing.config_document import ConfigDocument
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.common.learning_rate_schedule import LearningRateSchedule
from src.training.resident_training.positive_kinds.decks import DeckPositives
from src.training.resident_training.positive_kinds.teacher_neighbours import (
    LossKind,
    NeighbourPositives,
)
from src.training.resident_training.resident_config import (
    log_train_teacher_deck_splits,
    parse_resident_config,
)
from src.training.resident_training.sampling import SamplerSpec


def _document() -> ConfigDocument:
    """A valid two-source MTG config; tests edit a fresh copy."""
    return {
        "run_directory": "data/runs/resident_test",
        "device": "cpu",
        "seed": 3,
        "precision": "fp16",
        "holdout": {"seed": 0, "tier_ratios": [8, 1, 1]},
        "model": {
            "embedding_head": "linear_projection",
            "checkpoint": "ckpt",
            "card_embedding_size": 32,
        },
        "teacher": {
            "games": ["mtg"],
            "method": {"kind": "ppmi_svd", "dim": 16},
            "neighbours": {"kind": "top_k", "k": 8},
        },
        "sources": [
            {"game": "mtg", "positives": "teacher_neighbours", "weight": 80},
            {"game": "mtg", "positives": "decks", "weight": 20},
        ],
        "sampler": {"groups_per_batch": 8, "cards_per_group": 2},
        "loss": {"temperature": 0.07},
        "optimizer": {"head_lr": 3.0e-4, "weight_decay": 0.01, "max_grad_norm": None},
        "schedule": {
            "steps_per_round": 100,
            "max_rounds": 4,
            "warmup_steps": 10,
            "decay": "cosine",
            "min_lr_fraction": 0.1,
        },
        "test": {"batches_per_source": 2},
        "recording": {"log_every": 50, "keep_round_encoders": False},
    }


def _with(path: list[Any], value: Any) -> ConfigDocument:
    """_document() with the value at path replaced (or added)."""
    result = copy.deepcopy(_document())
    parent: Any = result
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    return result


def _without(key: str) -> ConfigDocument:
    """_document() without a top-level key."""
    result = copy.deepcopy(_document())
    del result[key]
    return result


class TestParseResidentConfig:
    def test_parses_every_section(self) -> None:
        config = parse_resident_config(_document())

        assert config.run_directory == Path("data/runs/resident_test")
        assert config.device == torch.device("cpu")
        assert (config.seed, config.precision) == (3, "fp16")
        assert [source.name for source in config.sources] == [
            "mtg.teacher_neighbours",
            "mtg.decks",
        ]
        assert config.sampler == SamplerSpec(8, 2)
        assert config.loss.temperature == pytest.approx(0.07)
        assert config.optimizer.max_grad_norm is None
        assert config.schedule == LearningRateSchedule(10, "cosine", 0.1)
        assert config.rounds.total_steps == 400
        assert config.rounds.test_batches_per_source == 2
        assert config.recording.log_every == 50
        assert config.inputs.count == 1

    def test_sources_share_their_kind_settings_and_the_teacher(self) -> None:
        config = parse_resident_config(_document())
        neighbours, decks = config.sources

        assert isinstance(neighbours.positives, NeighbourPositives)
        assert neighbours.positives.loss is LossKind.INFO_NCE
        assert neighbours.positives.weighted_neighbours is False
        assert neighbours.positives.name == "teacher_neighbours"
        assert isinstance(decks.positives, DeckPositives)
        assert config.teacher is neighbours.positives.teacher
        assert config.games == (GameId.MTG,)

    def test_deck_box_defaults_and_games_override(self) -> None:
        default = parse_resident_config(_document())
        written = parse_resident_config(
            _with(["games"], {"mtg": {"deck_box_path": "elsewhere/mtg.db"}})
        )

        assert default.sources[1].deck_box_path == DeckBox.default_output_path(
            GameId.MTG
        )
        assert written.sources[1].deck_box_path == Path("elsewhere/mtg.db")

    def test_positives_settings_reach_the_sources(self) -> None:
        config = parse_resident_config(
            _with(
                ["positives"],
                {
                    "decks": {},
                    "teacher_neighbours": {
                        "loss": "teacher_kl",
                        "weighted_neighbours": True,
                    },
                },
            )
        )
        positives = config.sources[0].positives

        assert isinstance(positives, NeighbourPositives)
        assert positives.loss is LossKind.TEACHER_KL
        assert positives.weighted_neighbours is True

    def test_max_grad_norm_may_be_set_or_absent(self) -> None:
        set_norm = parse_resident_config(_with(["optimizer", "max_grad_norm"], 1.0))
        document = _document()
        del document["optimizer"]["max_grad_norm"]

        assert set_norm.optimizer.max_grad_norm == 1.0
        assert parse_resident_config(document).optimizer.max_grad_norm is None

    def test_decks_only_config_needs_no_teacher(self) -> None:
        document = _without("teacher")
        document["sources"] = [{"game": "mtg", "positives": "decks", "weight": 1}]

        config = parse_resident_config(document)

        assert config.teacher is None
        assert [source.name for source in config.sources] == ["mtg.decks"]

    def test_inputs_block_sets_the_variants(self) -> None:
        config = parse_resident_config(
            _with(
                ["inputs"],
                {
                    "recipes": [
                        {"name": "canonical", "weight": 1, "steps": []},
                        {
                            "name": "low",
                            "weight": 1,
                            "steps": [{"mask_random_keys": 1}],
                        },
                    ]
                },
            )
        )

        assert config.inputs.count == 2


class TestParseResidentConfigRefusals:
    @pytest.mark.parametrize(
        ("document", "message"),
        [
            (_with(["sources"], []), "must name a source"),
            (
                _with(
                    ["sources"],
                    [
                        {"game": "mtg", "positives": "decks", "weight": 1},
                        {"game": "mtg", "positives": "decks", "weight": 2},
                    ],
                ),
                "mtg.decks is listed twice",
            ),
            (_with(["sources", 1, "positives"], "pairs"), "config.sources.1.positives"),
            (_with(["sources", 1, "weight"], -1), "weight must be finite and >= 0"),
            (
                _with(
                    ["sources"],
                    [
                        {"game": "mtg", "positives": "teacher_neighbours", "weight": 0},
                        {"game": "mtg", "positives": "decks", "weight": 0},
                    ],
                ),
                "every weight is 0",
            ),
            (_with(["sources", 0, "typo"], 1), "config.sources.0.typo"),
            (
                _with(["games"], {"yugioh": {"deck_box_path": "x.db"}}),
                "config.games ['yugioh']: no source uses them",
            ),
            (
                _with(
                    ["sources"],
                    [{"game": "mtg", "positives": "teacher_neighbours", "weight": 1}],
                )
                | {"positives": {"decks": {}}},
                "config.positives ['decks']: no source uses them",
            ),
            (
                _with(
                    ["sources"], [{"game": "mtg", "positives": "decks", "weight": 1}]
                ),
                "config.teacher: no source reads it",
            ),
            (
                _with(["positives"], {"pairs": {}}),
                "config.positives is 'pairs'",
            ),
            (
                _with(["positives"], {"teacher_neighbours": {"loss": "mse"}}),
                "config.positives.teacher_neighbours.loss",
            ),
            (
                _with(["positives"], {"decks": {"staples": 1}}),
                "config.positives.decks.staples",
            ),
            (
                _with(
                    ["sources"],
                    [
                        {"game": "mtg", "positives": "decks", "weight": 1},
                        {
                            "game": "yugioh",
                            "positives": "teacher_neighbours",
                            "weight": 1,
                        },
                    ],
                ),
                "teacher.games lacks yugioh",
            ),
            (_with(["model", "group_attention"], {}), "group_attention must be absent"),
            (
                _with(["model", "pooling"], {"kind": "attention"}),
                "pooling must be mean",
            ),
            (
                _with(["model", "trainable_text_layers"], 1),
                "trainable_text_layers must be 0",
            ),
            (_with(["precision"], "fp8"), "config.precision is 'fp8'"),
            (_with(["loss", "temperature"], 0), "temperature must be finite and > 0"),
            (_with(["optimizer", "head_lr"], 0), "head_lr must be finite and > 0"),
            (_with(["optimizer", "max_grad_norm"], 0), "max_grad_norm must be null"),
            (_with(["schedule", "max_rounds"], 0), "max_rounds must be >= 1"),
            (
                _with(["test", "batches_per_source"], 0),
                "config.test.batches_per_source",
            ),
            (_with(["sources", 1, "weight"], float("inf")), "weight must be finite"),
            (_with(["seed"], -1), "config.seed must be >= 0"),
            (_with(["recording", "log_every"], 0), "log_every must be >= 1"),
            (_with(["schedule", "typo"], 1), "config.schedule.typo"),
            (_with(["typo"], 1), "config.typo"),
        ],
    )
    def test_refuses(self, document: ConfigDocument, message: str) -> None:
        with pytest.raises(ValueError, match=_escaped(message)):
            parse_resident_config(document)

    def test_refuses_teacher_neighbours_without_a_teacher(self) -> None:
        document = _without("teacher")

        with pytest.raises(ValueError, match="needs a teacher: section"):
            parse_resident_config(document)

    def test_a_source_named_kind_is_refused_at_its_positives_location(
        self,
    ) -> None:
        # Not written under positives:, so parsed from its defaults there
        document = _without("teacher")

        with pytest.raises(
            ValueError,
            match=re.escape(
                "config.positives.teacher_neighbours needs a teacher: section"
            ),
        ):
            parse_resident_config(document)

    def test_refuses_neighbour_settings_without_a_teacher(self) -> None:
        document = _without("teacher")
        document["sources"] = [{"game": "mtg", "positives": "decks", "weight": 1}]
        document["positives"] = {"teacher_neighbours": {}}

        with pytest.raises(ValueError, match="needs a teacher: section"):
            parse_resident_config(document)

    def test_refuses_a_held_out_game(self) -> None:
        document = _with(
            ["holdout"],
            {"seed": 0, "tier_ratios": [8, 1, 1], "held_out_games": ["yugioh"]},
        )
        document["sources"].append(
            {"game": "yugioh", "positives": "decks", "weight": 1}
        )

        with pytest.raises(ValueError, match="yugioh is held out"):
            parse_resident_config(document)

    def test_refuses_a_held_out_teacher_game(self) -> None:
        document = _with(
            ["holdout"],
            {"seed": 0, "tier_ratios": [8, 1, 1], "held_out_games": ["yugioh"]},
        )
        document["teacher"]["games"] = ["mtg", "yugioh"]

        with pytest.raises(
            ValueError, match=_escaped("config.teacher.games ['yugioh']")
        ):
            parse_resident_config(document)

    def test_refuses_views_keeping_cards_their_split_cannot_see(self) -> None:
        views = {
            "train": {"deck_splits": ["train"], "card_tiers": ["train", "test"]},
            "test": {"deck_splits": ["train", "test"], "card_tiers": ["train", "test"]},
        }

        with pytest.raises(ValueError, match="config.teacher: teacher views keep"):
            parse_resident_config(_with(["teacher", "views"], views))


def _escaped(message: str) -> str:
    """message as a literal regex."""
    return re.escape(message)


class TestLogTrainTeacherDeckSplits:
    def test_warns_when_the_train_teacher_counts_test_decks(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        views = {
            "train": {"deck_splits": ["train", "test"], "card_tiers": ["train"]},
            "test": {"deck_splits": ["train", "test"], "card_tiers": ["train", "test"]},
        }
        config = parse_resident_config(_with(["teacher", "views"], views))

        with caplog.at_level(logging.WARNING):
            log_train_teacher_deck_splits(config)

        assert [record.levelno for record in caplog.records] == [logging.WARNING]
        assert "counts test decks" in caplog.text

    def test_default_views_log_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        config = parse_resident_config(_document())

        with caplog.at_level(logging.DEBUG):
            log_train_teacher_deck_splits(config)

        assert caplog.records == []

    def test_no_teacher_logs_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        document = _without("teacher")
        document["sources"] = [{"game": "mtg", "positives": "decks", "weight": 1}]

        with caplog.at_level(logging.DEBUG):
            log_train_teacher_deck_splits(parse_resident_config(document))

        assert caplog.records == []


class TestConfigSectionOptionalOrNone:
    def test_absent_and_null_read_as_none_and_count_as_read(self) -> None:
        section = ConfigSection({"m": None}, "optimizer")

        assert section.optional_or_none("m", float) is None
        assert section.optional_or_none("absent", float) is None
        section.reject_unread_keys()

    def test_a_value_is_type_checked(self) -> None:
        section = ConfigSection({"m": "x"}, "optimizer")

        with pytest.raises(ValueError, match="optimizer.m must be a number"):
            section.optional_or_none("m", float)
