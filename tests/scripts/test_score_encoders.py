"""scripts/score_encoders.py over the in-memory resident run: config
parsing, encoder loading and its refusals, roles and splits from the
holdout, one game scored, and the CSVs."""

import csv
import dataclasses
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import yaml

from scripts import score_encoders
from scripts.score_encoders import (
    CheckpointEncoder,
    FrozenMeanEncoder,
    GameAssignment,
    GameRole,
    LoadedEncoder,
    UntrainedEncoder,
    game_assignments,
    holdout_of,
    parse_scoring_run_config,
    require_same_settings,
    role_of,
    score_encoder,
    scored_games,
    scored_keys,
    write_encoder_scores,
)
from src.schema.game_id import GameId
from src.schema.holdout import HeldOutGames, HoldoutSpec
from src.schema.splits import Split
from src.training.common.card_shelf import CardShelf
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.resident_training.resident_config import parse_resident_config
from tests.training.resident_runs import (
    FakeShelf,
    model_of,
    patch_run,
    run_document,
)


def _document(tmp_path: Path, **changes: Any) -> dict:
    result = {
        "name": "unit",
        "holdout_from": str(tmp_path / "run" / "latest"),
        "device": "cpu",
        "precision": "fp32",
        "encoders": [
            {"label": "frozen", "frozen_mean": True},
            {"label": "start", "untrained": str(tmp_path / "resident.yaml")},
        ],
        "games": ["mtg"],
        "decks_per_game": 20,
        "min_cards": 2,
        "seed": 0,
        "bootstrap_draws": 50,
    }
    result.update(changes)
    return result


def _parse(tmp_path: Path, **changes: Any) -> score_encoders.ScoringRunConfig:
    return parse_scoring_run_config(
        ConfigSection(_document(tmp_path, **changes), "config")
    )


class TestParseScoringRunConfig:
    def test_a_valid_document(self, tmp_path: Path) -> None:
        config = _parse(tmp_path)
        assert config.games == (GameId.MTG,)
        assert isinstance(config.encoders[0].source, FrozenMeanEncoder)
        assert isinstance(config.encoders[1].source, UntrainedEncoder)
        assert config.decks.count == 20

    def test_a_checkpoint_encoder(self, tmp_path: Path) -> None:
        encoders = [{"label": "a", "checkpoint": str(tmp_path / "best")}]
        source = _parse(tmp_path, encoders=encoders).encoders[0].source
        assert source == CheckpointEncoder(tmp_path / "best")

    def test_an_encoder_needs_exactly_one_source(self, tmp_path: Path) -> None:
        encoders = [{"label": "a", "frozen_mean": True, "checkpoint": "x"}]
        with pytest.raises(ValueError):
            _parse(tmp_path, encoders=encoders)

    def test_labels_are_unique(self, tmp_path: Path) -> None:
        encoders = [{"label": "a", "frozen_mean": True}] * 2
        with pytest.raises(ValueError, match="a"):
            _parse(tmp_path, encoders=encoders)

    def test_a_repeated_game_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="mtg"):
            _parse(tmp_path, games=["mtg", "mtg"])

    def test_a_label_for_an_unlisted_game_is_refused(self, tmp_path: Path) -> None:
        labels = [{"game": "gwent", "grouping": "f", "parquets": [str(tmp_path)]}]
        with pytest.raises(ValueError, match="gwent"):
            _parse(tmp_path, labels=labels)

    def test_an_unknown_key_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            _parse(tmp_path, views=["all"])


class TestScoring:
    def _loaded(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        patch_run(monkeypatch)
        resident = parse_resident_config(run_document(tmp_path / "run"))
        model = model_of(resident)
        config = _parse(tmp_path)
        fake = FakeShelf()
        # Every third deck VALIDATION, so the VALIDATION scoring set has decks
        fake.deck_splits = [
            Split.VALIDATION if deck % 3 == 0 else Split.TRAIN
            for deck in range(len(fake.deck_splits))
        ]
        shelf = cast(CardShelf, fake)
        needed = {GameId.MTG: GameAssignment(GameRole.TRAINED, Split.VALIDATION)}
        games = scored_games(config, resident.holdout, model, shelf, needed)
        head = model.card_pipeline.embedding_head
        encoders = [LoadedEncoder("frozen", None), LoadedEncoder("start", head)]
        return config, games, encoders

    def test_each_encoder_scores_each_game(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _, games, encoders = self._loaded(monkeypatch, tmp_path)
        frozen = score_encoder(encoders[0], games)[GameId.MTG].host_scalars()
        trained = score_encoder(encoders[1], games)[GameId.MTG].host_scalars()
        assert "deck_auc.all" in frozen and "deck_auc.all" in trained
        assert frozen["deck_auc.all"] != trained["deck_auc.all"]

    def test_the_scoring_set_is_the_assignments_split(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _, games, _ = self._loaded(monkeypatch, tmp_path)
        scored = games[GameId.MTG]
        assert scored.assignment.split == Split.VALIDATION
        # VALIDATION's population is every visible card, more than TEST's tier
        rows = scored.inputs.rows
        population = int(scored.scoring_set.population.sum())
        assert population == int(rows.visible[Split.VALIDATION].sum())
        assert population > int(rows.anchored[Split.TEST].sum())

    def test_writes_rows_and_skips_scored_labels(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        config, games, encoders = self._loaded(monkeypatch, tmp_path)
        out = tmp_path / "evaluation"
        for encoder in encoders:
            scores = score_encoder(encoder, games)
            write_encoder_scores(out, encoder.label, scores, games, config)
        with (out / "scores.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        assert {row["encoder"] for row in rows} == {"frozen", "start"}
        assert {"mtg", "mean"} <= {row["game"] for row in rows}
        assert {row["split"] for row in rows} == {"validation"}
        assert {row["role"] for row in rows} == {"trained"}
        auc = next(
            r for r in rows if r["scalar"] == "deck_auc.all" and r["game"] == "mtg"
        )
        assert float(auc["lo95"]) <= float(auc["value"]) <= float(auc["hi95"])
        with (out / "per_deck.csv").open() as handle:
            assert {row["split"] for row in csv.DictReader(handle)} == {"validation"}
        assert scored_keys(out) == frozenset(
            {("frozen", "mtg", "validation"), ("start", "mtg", "validation")}
        )

    def test_each_role_and_split_gets_its_own_means(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        config, games, encoders = self._loaded(monkeypatch, tmp_path)
        held_out = GameAssignment(GameRole.HELD_OUT_TEST, Split.TEST)
        mixed = {
            GameId.MTG: games[GameId.MTG],
            GameId.GUNDAM: dataclasses.replace(games[GameId.MTG], assignment=held_out),
        }
        scores = score_encoder(encoders[1], mixed)
        out = tmp_path / "evaluation"
        write_encoder_scores(out, "start", scores, mixed, config)
        with (out / "scores.csv").open() as handle:
            means = {
                (row["role"], row["split"])
                for row in csv.DictReader(handle)
                if row["game"] == "mean"
            }
        assert means == {("trained", "validation"), ("held_out_test", "test")}

    def test_no_file_means_nothing_scored(self, tmp_path: Path) -> None:
        assert scored_keys(tmp_path) == frozenset()

    def test_a_scores_file_without_splits_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "scores.csv").write_text("encoder,role,game,scalar,value\n")
        with pytest.raises(ValueError, match="split"):
            scored_keys(tmp_path)


class TestSettings:
    def test_the_first_run_records_and_a_same_run_passes(self, tmp_path: Path) -> None:
        require_same_settings(tmp_path, "settings-a")
        require_same_settings(tmp_path, "settings-a")
        assert (tmp_path / "settings.json").read_text() == "settings-a"

    def test_other_settings_are_refused(self, tmp_path: Path) -> None:
        require_same_settings(tmp_path, "settings-a")
        with pytest.raises(ValueError, match="other settings"):
            require_same_settings(tmp_path, "settings-b")


class TestLoadEncoders:
    def test_differing_fingerprints_are_refused(self) -> None:
        with pytest.raises(ValueError, match="b"):
            score_encoders._require_same_fingerprint(
                [("a", cast(Any, "fingerprint-a")), ("b", cast(Any, "fingerprint-b"))]
            )

    def test_equal_fingerprints_pass(self) -> None:
        score_encoders._require_same_fingerprint(
            [("a", cast(Any, "same")), ("b", cast(Any, "same"))]
        )


class TestRolesAndSplits:
    _HOLDOUT = HoldoutSpec(
        seed=0,
        tier_ratios=(8, 1, 1),
        held_out_games=HeldOutGames.of_tiers(
            test={GameId.GUNDAM}, validation={GameId.GWENT}
        ),
    )
    _GAMES = (GameId.MTG, GameId.GUNDAM, GameId.GWENT)

    def test_roles_come_from_the_holdout(self) -> None:
        assert role_of(GameId.MTG, self._HOLDOUT) == GameRole.TRAINED
        assert role_of(GameId.GUNDAM, self._HOLDOUT) == GameRole.HELD_OUT_TEST
        assert role_of(GameId.GWENT, self._HOLDOUT) == GameRole.HELD_OUT_VALIDATION

    def test_without_final_everything_scored_is_test(self) -> None:
        assignments = game_assignments(self._GAMES, self._HOLDOUT, final=False)
        assert list(assignments) == [GameId.MTG, GameId.GUNDAM]
        assert {a.split for a in assignments.values()} == {Split.TEST}

    def test_with_final_trained_and_validation_tier_move_to_validation(self) -> None:
        assignments = game_assignments(self._GAMES, self._HOLDOUT, final=True)
        splits = {game: a.split for game, a in assignments.items()}
        assert splits == {
            GameId.MTG: Split.VALIDATION,
            GameId.GUNDAM: Split.TEST,
            GameId.GWENT: Split.VALIDATION,
        }

    @pytest.mark.parametrize(
        "role, split",
        [
            (GameRole.HELD_OUT_TEST, Split.VALIDATION),
            (GameRole.HELD_OUT_VALIDATION, Split.TEST),
            (GameRole.TRAINED, Split.TRAIN),
        ],
    )
    def test_a_split_the_role_never_takes_is_refused(
        self, role: GameRole, split: Split
    ) -> None:
        with pytest.raises(ValueError, match=role.value):
            GameAssignment(role, split)


class TestHoldoutOf:
    def test_a_checkpoint_directorys_holdout(self, tmp_path: Path) -> None:
        spec = HoldoutSpec(3, (8, 1, 1), HeldOutGames.of_tiers(test={GameId.GUNDAM}))
        (tmp_path / "holdout.json").write_text(spec.to_json())
        assert holdout_of(tmp_path) == spec

    def test_a_resident_configs_holdout(self, tmp_path: Path) -> None:
        document = run_document(tmp_path / "run")
        document["holdout"]["held_out_games"] = {"test": ["gundam"]}
        path = tmp_path / "resident.yaml"
        path.write_text(yaml.safe_dump(document))
        held_out = holdout_of(path).held_out_games
        assert held_out == HeldOutGames.of_tiers(test={GameId.GUNDAM})

    def test_settings_record_the_holdouts_content(self, tmp_path: Path) -> None:
        config = _parse(tmp_path)
        fingerprint = cast(Any, type("F", (), {"digest": lambda self: "d"})())
        plain = config.settings_json(fingerprint, HoldoutSpec.no_holdout())
        held = config.settings_json(
            fingerprint,
            HoldoutSpec(0, (1, 0, 0), HeldOutGames.of_tiers(test={GameId.GUNDAM})),
        )
        assert plain != held


class TestBootstrapIsPerGame:
    def test_an_interval_does_not_depend_on_the_other_games(self) -> None:
        values = {score_encoders.DeckAucView.ALL: np.array([0.6, 0.7, 0.8, 0.9])}
        alone = score_encoders._deck_interval(
            "deck_auc.all", values, 200, score_encoders._game_generator(0, GameId.MTG)
        )
        rng = score_encoders._game_generator(0, GameId.MTG)
        again = score_encoders._deck_interval("deck_auc.all", values, 200, rng)
        assert alone == again
