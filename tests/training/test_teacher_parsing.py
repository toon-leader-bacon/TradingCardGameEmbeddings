from pathlib import Path
from typing import Any

import pytest

from src.schema.game_id import GameId
from src.schema.holdout import CardTier
from src.schema.splits import Split
from src.teacher.neighbour_rules import CosineThresholdNeighbours, TopKNeighbours
from src.teacher.teacher_settings import (
    DEFAULT_TEACHER_DIRECTORY,
    CooccurrenceOptions,
    CopyCountRule,
    DeckSizeRule,
    PpmiSvdOptions,
)
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.teacher_parsing import parse_teacher


def _section(**overrides: Any) -> ConfigSection:
    raw: dict[str, Any] = {
        "games": ["mtg", "flesh_and_blood"],
        "method": {"kind": "ppmi_svd", "dim": 128},
        "neighbours": {"kind": "top_k", "k": 32},
    }
    raw.update(overrides)
    return ConfigSection(raw, "teacher")


class TestParseTeacher:
    def test_minimal_section_takes_the_defaults(self) -> None:
        views = parse_teacher(_section())

        assert views.games == (GameId.MTG, GameId.FLESH_AND_BLOOD)
        assert set(views.by_split) == {Split.TRAIN, Split.VALIDATION}
        train = views.by_split[Split.TRAIN]
        assert train.method == PpmiSvdOptions(dim=128)
        assert train.neighbours == TopKNeighbours(32)
        assert train.deck_splits == frozenset({Split.TRAIN})
        assert train.card_tiers == frozenset({CardTier.TRAIN})
        assert train.cooccurrence == CooccurrenceOptions()
        assert train.min_deck_count == 5
        assert train.directory == DEFAULT_TEACHER_DIRECTORY

    def test_default_validation_view_sees_train_and_validation(self) -> None:
        validation = parse_teacher(_section()).by_split[Split.VALIDATION]

        assert validation.deck_splits == frozenset({Split.TRAIN, Split.VALIDATION})
        assert validation.card_tiers == frozenset({CardTier.TRAIN, CardTier.VALIDATION})
        assert validation.method == PpmiSvdOptions(dim=128)

    def test_every_option(self) -> None:
        views = parse_teacher(
            _section(
                cooccurrence={
                    "copy_count_rule": "log_copies",
                    "deck_size_rule": "inverse_size",
                },
                method={"kind": "ppmi_svd", "dim": 64, "context_smoothing": 1.0},
                neighbours={
                    "kind": "cosine_threshold",
                    "min_cosine": 0.4,
                    "max_neighbours": 64,
                },
                min_deck_count=2,
                directory="elsewhere",
                views={
                    "train": {
                        "deck_splits": ["train", "validation"],
                        "card_tiers": ["train"],
                    },
                    "validation": {
                        "deck_splits": ["validation"],
                        "card_tiers": ["validation"],
                    },
                    "test": {
                        "deck_splits": ["test"],
                        "card_tiers": ["test"],
                    },
                },
            )
        )

        assert set(views.by_split) == set(Split)
        train = views.by_split[Split.TRAIN]
        assert train.deck_splits == frozenset({Split.TRAIN, Split.VALIDATION})
        assert train.card_tiers == frozenset({CardTier.TRAIN})
        assert views.by_split[Split.VALIDATION].card_tiers == frozenset(
            {CardTier.VALIDATION}
        )
        for settings in views.by_split.values():
            assert settings.cooccurrence == CooccurrenceOptions(
                CopyCountRule.LOG_COPIES, DeckSizeRule.INVERSE_SIZE
            )
            assert settings.method == PpmiSvdOptions(dim=64, context_smoothing=1.0)
            assert settings.neighbours == CosineThresholdNeighbours(0.4, 64)
            assert settings.min_deck_count == 2
            assert settings.directory == Path("elsewhere")

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"method": {"kind": "word2vec", "dim": 8}}, "word2vec"),
            ({"neighbours": {"kind": "top_k"}}, "k"),
            (
                {"neighbours": {"kind": "top_k", "k": 3, "min_cosine": 0.1}},
                "min_cosine",
            ),
            ({"games": ["not_a_game"]}, "not_a_game"),
            ({"cooccurrence": {"copy_count_rule": "squared"}}, "squared"),
            ({"typo": 1}, "typo"),
            ({"games": []}, "empty"),
            # The old top-level scope keys now live in views
            ({"card_tiers": ["train"]}, "card_tiers"),
            (
                {
                    "views": {
                        "train": {"deck_splits": ["train"], "card_tiers": ["train"]}
                    }
                },
                "validation",
            ),
            (
                {
                    "views": {
                        "train": {"deck_splits": ["train"], "card_tiers": ["middle"]},
                        "validation": {
                            "deck_splits": ["train"],
                            "card_tiers": ["train"],
                        },
                    }
                },
                "middle",
            ),
            (
                {
                    "views": {
                        "train": {"deck_splits": ["train"], "card_tiers": ["train"]},
                        "later": {"deck_splits": ["train"], "card_tiers": ["train"]},
                    }
                },
                "later",
            ),
            (
                {
                    "views": {
                        "train": {"deck_splits": ["train"], "card_tiers": ["train"]},
                        "validation": {"deck_splits": ["train"]},
                    }
                },
                "card_tiers",
            ),
            (
                {
                    "views": {
                        "train": {
                            "deck_splits": ["train"],
                            "card_tiers": ["train"],
                            "dim": 3,
                        },
                        "validation": {
                            "deck_splits": ["train"],
                            "card_tiers": ["train"],
                        },
                    }
                },
                "dim",
            ),
            (
                {"views": {"train": {"deck_splits": [], "card_tiers": ["train"]}}},
                "empty",
            ),
        ],
    )
    def test_rejects_bad_sections(self, overrides: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            parse_teacher(_section(**overrides))
