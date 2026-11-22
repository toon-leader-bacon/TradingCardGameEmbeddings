"""The resident trainer's per-round scoring: the game -> scoring set
translation, canonical embeddings, RoundScorer, the `evaluation:` block,
and the scores.csv / best/ a scored run writes."""

import csv
import dataclasses
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.common.card_shelf import CardShelf
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.resident_training.assembly import (
    assemble_inputs,
    assemble_scoring_sets,
    assemble_structures,
    round_scorer_of,
    sources_on,
)
from src.training.resident_training.card_rows import card_rows_of
from src.training.resident_training.game_scoring import (
    LabelSource,
    canonical_embeddings,
    row_space_key_of,
    scoring_set_of,
)
from src.training.resident_training.positive_groups import deck_member_mask
from src.training.resident_training.resident_config import parse_resident_config
from src.training.resident_training.resident_trainer import ResidentTrainer
from src.training.resident_training.round_records import LATEST_DIRECTORY
from src.training.resident_training.round_scorer import RoundScorer
from src.training.resident_training.scoring_spec import parse_scoring_spec
from scripts.run_resident_training import create_run_directory
from tests.training.resident_runs import (
    FakeShelf,
    patch_run,
    run_context,
    run_document,
)

_SPEC = EvaluationDeckSpec(count=50, seed=0, min_cards=2)
_EVALUATION = {
    "decks_per_game": 50,
    "min_cards": 2,
    "seed": 0,
    "selection": "mean.deck_auc.all",
}


def _shelf_and_rows():
    shelf = FakeShelf()
    config = parse_resident_config(run_document(Path("unused")))
    return shelf, card_rows_of(shelf.snapshot, config.holdout)


def _deck_lists(scoring_set) -> list[list[int]]:
    decks = scoring_set.decks
    offsets, members = decks.offsets.tolist(), decks.members.tolist()
    return [members[offsets[g] : offsets[g + 1]] for g in range(decks.deck_count)]


class TestScoringSetOf:
    def test_test_split_uses_test_decks_and_test_tier_population(self) -> None:
        shelf, rows = _shelf_and_rows()
        scoring = scoring_set_of(
            rows, cast(CardShelf, shelf), Split.TEST, Path("box"), (), _SPEC
        )
        visible = rows.visible[Split.TEST]
        test_decks = [
            [row for row in deck if visible[row]]
            for deck, split in zip(shelf.decks_as_lists(), shelf.deck_splits)
            if split == Split.TEST
        ]
        assert sorted(map(sorted, _deck_lists(scoring))) == sorted(
            sorted(deck) for deck in test_decks if len(deck) >= 2
        )
        assert torch.equal(
            scoring.population, torch.from_numpy(rows.anchored[Split.TEST])
        )
        assert torch.equal(scoring.rows.negative_pool, torch.from_numpy(visible))
        assert scoring.rows.key == row_space_key_of(rows)

    def test_played_rows_are_the_train_decks_cards(self) -> None:
        shelf, rows = _shelf_and_rows()
        scoring = scoring_set_of(
            rows, cast(CardShelf, shelf), Split.TEST, Path("box"), (), _SPEC
        )
        expected = np.zeros(rows.count, dtype=bool)
        for deck, split in zip(shelf.decks_as_lists(), shelf.deck_splits):
            if split == Split.TRAIN:
                expected[deck] = True
        assert np.array_equal(scoring.rows.played.numpy(), expected)

    def test_validation_population_is_every_visible_row(self) -> None:
        shelf, rows = _shelf_and_rows()
        scoring = scoring_set_of(
            rows, cast(CardShelf, shelf), Split.VALIDATION, None, (), _SPEC
        )
        assert scoring.decks is None
        assert torch.equal(
            scoring.population, torch.from_numpy(rows.visible[Split.VALIDATION])
        )

    def test_train_is_never_scored(self) -> None:
        shelf, rows = _shelf_and_rows()
        with pytest.raises(ValueError, match="train"):
            scoring_set_of(rows, cast(CardShelf, shelf), Split.TRAIN, None, (), _SPEC)

    def test_a_split_index_of_another_holdout_is_refused(self) -> None:
        shelf, rows = _shelf_and_rows()
        other = dataclasses.replace(rows.holdout, seed=rows.holdout.seed + 1)
        real_index = shelf.deck_split_index
        shelf.deck_split_index = lambda snapshot, holdout: real_index(snapshot, other)
        with pytest.raises(ValueError, match="holdout"):
            scoring_set_of(
                rows, cast(CardShelf, shelf), Split.TEST, Path("box"), (), _SPEC
            )

    def test_labels_come_from_parquets(self, tmp_path: Path) -> None:
        shelf, rows = _shelf_and_rows()
        path = tmp_path / "class.parquet"
        labelled = rows.card_uuids[1:7]
        pq.write_table(
            pa.table(
                {
                    "nocab_uuid": [str(uuid) for uuid in labelled],
                    "label": ["b", "a", "b", "a", "c", "b"],
                }
            ),
            path,
        )
        source = LabelSource(GameId.MTG, "class", (path,))
        scoring = scoring_set_of(
            rows, cast(CardShelf, shelf), Split.VALIDATION, None, (source,), _SPEC
        )
        column = scoring.labels[0]
        assert column.names == ("a", "b", "c")
        assert column.codes[1:7].tolist() == [1, 0, 1, 0, 2, 1]
        assert (column.codes[7:] == -1).all() and column.codes[0] == -1


class TestDeckMemberMask:
    def test_marks_every_card_of_the_given_decks(self) -> None:
        shelf = FakeShelf()
        played = deck_member_mask(
            shelf.decks, np.array([0, 2]), shelf.snapshot.card_count
        )
        expected = set(shelf.decks_as_lists()[0]) | set(shelf.decks_as_lists()[2])
        assert set(np.flatnonzero(played).tolist()) == expected


class TestCanonicalEmbeddings:
    def _inputs(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        patch_run(monkeypatch)
        context = run_context(run_document(tmp_path / "run"))
        inputs = assemble_inputs(context, assemble_structures(context))
        return context, inputs[GameId.MTG]

    def test_is_the_head_over_the_test_slot(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        context, inputs = self._inputs(monkeypatch, tmp_path)
        head = context.model.card_pipeline.embedding_head
        head.train()
        result = canonical_embeddings(head, inputs)
        head.eval()
        with torch.no_grad():
            expected = head(inputs.features[:, 0].float())
        assert torch.allclose(result, expected)

    def test_restores_the_heads_mode(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        context, inputs = self._inputs(monkeypatch, tmp_path)
        head = context.model.card_pipeline.embedding_head
        head.train()
        canonical_embeddings(head, inputs)
        assert head.training

    def test_no_head_is_the_frozen_slot(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _, inputs = self._inputs(monkeypatch, tmp_path)
        assert torch.equal(
            canonical_embeddings(None, inputs), inputs.features[:, 0].float()
        )


class TestParseScoringSpec:
    def _parse(self, held_out: dict[GameId, Path] | None = None, **changes: Any):
        held_out = held_out or {}
        document = {**_EVALUATION, **changes}
        return parse_scoring_spec(
            ConfigSection(document, "evaluation"), [GameId.MTG], held_out
        )

    def test_a_valid_block(self) -> None:
        spec = self._parse()
        assert spec.decks == _SPEC and spec.selection.name == "mean.deck_auc.all"

    @pytest.mark.parametrize(
        "selection",
        [
            "mean.deck_auc.everything",
            "deck_auc.all",
            "lorcana.deck_auc.all",
            "mean.label.class.nearest_centroid",
            "mean.mean_cosine",
        ],
    )
    def test_an_unknown_selection_is_refused(self, selection: str) -> None:
        with pytest.raises(ValueError, match="selection"):
            self._parse(selection=selection)

    def test_majority_baselines_are_not_selectable(self, tmp_path: Path) -> None:
        labels = [{"game": "mtg", "grouping": "class", "parquets": [str(tmp_path)]}]
        with pytest.raises(ValueError, match="selection"):
            self._parse(labels=labels, selection="mtg.label.class.majority")

    def test_a_label_grouping_makes_its_names_valid(self, tmp_path: Path) -> None:
        labels = [{"game": "mtg", "grouping": "class", "parquets": [str(tmp_path)]}]
        spec = self._parse(labels=labels, selection="mtg.label.class.nearest_centroid")
        assert spec.labels[0].grouping == "class"

    def test_a_label_for_an_untrained_game_is_refused(self, tmp_path: Path) -> None:
        labels = [{"game": "gwent", "grouping": "class", "parquets": [str(tmp_path)]}]
        with pytest.raises(ValueError, match="gwent"):
            self._parse(labels=labels)

    def test_an_unknown_key_is_refused(self) -> None:
        with pytest.raises(ValueError):
            self._parse(views=["all"])


class TestRoundScorer:
    def _parts(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        patch_run(monkeypatch)
        context = run_context(run_document(tmp_path / "run", evaluation=_EVALUATION))
        structures = assemble_structures(context)
        return (
            context,
            assemble_scoring_sets(context, structures),
            assemble_inputs(context, structures),
        )

    def test_scores_every_game_and_the_selection(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        context, sets, inputs = self._parts(monkeypatch, tmp_path)
        scorer = round_scorer_of(sets, inputs, context.config.scoring)
        scores = scorer.score(context.model.card_pipeline.embedding_head)
        assert set(scores.by_game) == {GameId.MTG}
        assert scores.selection_value == pytest.approx(
            scores.means["mean.deck_auc.all"]
        )
        assert "effective_rank" in scores.by_game[GameId.MTG]

    def test_a_set_of_another_row_space_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        context, sets, inputs = self._parts(monkeypatch, tmp_path)
        scoring = sets[GameId.MTG]
        key = scoring.rows.key
        other_holdout = dataclasses.replace(key.holdout, seed=key.holdout.seed + 1)
        other_key = dataclasses.replace(key, holdout=other_holdout)
        moved = dataclasses.replace(
            scoring, rows=dataclasses.replace(scoring.rows, key=other_key)
        )
        with pytest.raises(ValueError, match="holdout"):
            RoundScorer({GameId.MTG: moved}, inputs, context.config.scoring)

    def test_a_game_without_x_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        context, sets, _ = self._parts(monkeypatch, tmp_path)
        with pytest.raises(ValueError, match="no X"):
            RoundScorer(sets, {}, context.config.scoring)


class TestScoredRun:
    def _trained(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        patch_run(monkeypatch)
        document = run_document(tmp_path / "run", evaluation=_EVALUATION)
        context = run_context(document)
        structures = assemble_structures(context)
        sets = assemble_scoring_sets(context, structures)
        inputs = assemble_inputs(context, structures)
        sources = sources_on(context, structures, inputs)
        scorer = round_scorer_of(sets, inputs, context.config.scoring)
        trainer = ResidentTrainer(context.config, sources, context.model, scorer)
        create_run_directory(context.config, context.config.model, document)
        return context, trainer.train()

    def test_writes_scores_csv_and_best(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        context, records = self._trained(monkeypatch, tmp_path)
        run_directory = context.config.run_directory
        with (run_directory / "scores.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        assert {row["round_index"] for row in rows} == {"0", "1"}
        assert {"mtg", "mean"} <= {row["game"] for row in rows}
        assert (run_directory / "best" / "encoder.pt").exists()
        assert (run_directory / LATEST_DIRECTORY / "encoder.pt").exists()
        assert all(record.scores is not None for record in records)

    def test_best_holds_the_best_rounds_scores(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        context, records = self._trained(monkeypatch, tmp_path)
        values = [record.scores.selection_value for record in records]
        best_round = int(np.argmax(values))
        manifest = json.loads(
            (context.config.run_directory / "best" / "manifest.json").read_text()
        )
        assert manifest["round_index"] == best_round
        assert manifest["scores"]["selection_value"] == pytest.approx(
            values[best_round]
        )

    def test_a_scorer_without_a_scoring_block_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        scored = run_context(run_document(tmp_path / "a", evaluation=_EVALUATION))
        structures = assemble_structures(scored)
        inputs = assemble_inputs(scored, structures)
        scorer = round_scorer_of(
            assemble_scoring_sets(scored, structures), inputs, scored.config.scoring
        )
        plain = run_context(run_document(tmp_path / "b"))
        plain_structures = assemble_structures(plain)
        plain_inputs = assemble_inputs(plain, plain_structures)
        sources = sources_on(plain, plain_structures, plain_inputs)
        with pytest.raises(ValueError, match="evaluation"):
            ResidentTrainer(plain.config, sources, plain.model, scorer)


class TestScoringConfigRefusals:
    def test_a_scoring_block_needs_the_canonical_recipe_first(self) -> None:
        document = run_document(
            Path("unused"),
            evaluation=_EVALUATION,
            inputs={
                "recipes": [
                    {"name": "low", "weight": 1, "steps": [{"mask_random_keys": 1}]},
                    {"name": "canonical", "weight": 1, "steps": []},
                ]
            },
        )
        with pytest.raises(ValueError, match="canonical"):
            parse_resident_config(document)

    def test_a_scoring_block_without_a_scorer_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        context = run_context(run_document(tmp_path / "run", evaluation=_EVALUATION))
        structures = assemble_structures(context)
        inputs = assemble_inputs(context, structures)
        sources = sources_on(context, structures, inputs)
        with pytest.raises(ValueError, match="evaluation"):
            ResidentTrainer(context.config, sources, context.model, None)


_GUNDAM_HOLDOUT = {
    "seed": 0,
    "tier_ratios": [2, 1, 1],
    "deck_split_ratios": [8, 1, 1],
    "held_out_games": {"test": ["gundam"], "validation": ["gwent"]},
}


class TestParseScoringSpecHeldOut:
    def _parse(self, **changes: Any):
        document = {**_EVALUATION, **changes}
        return parse_scoring_spec(
            ConfigSection(document, "evaluation"),
            [GameId.MTG],
            {GameId.GUNDAM: Path("gundam.db")},
        )

    def test_the_held_out_game_is_scored_and_selectable(self) -> None:
        spec = self._parse(selection="gundam.deck_auc.all")
        assert spec.scored_held_out_games == (GameId.GUNDAM,)
        assert spec.selection.game == GameId.GUNDAM

    @pytest.mark.parametrize(
        "selection", ["gundam.deck_auc.train_tier", "gundam.deck_auc.played"]
    )
    def test_views_it_never_has_are_not_selectable(self, selection: str) -> None:
        with pytest.raises(ValueError, match="selection"):
            self._parse(selection=selection)

    def test_a_trained_game_keeps_every_view(self) -> None:
        assert self._parse(selection="mtg.deck_auc.played").selection.game == GameId.MTG

    def test_a_label_for_the_held_out_game_is_accepted(self, tmp_path: Path) -> None:
        labels = [{"game": "gundam", "grouping": "color", "parquets": [str(tmp_path)]}]
        assert self._parse(labels=labels).labels[0].game == GameId.GUNDAM

    def test_a_held_out_only_grouping_has_no_mean(self, tmp_path: Path) -> None:
        labels = [{"game": "gundam", "grouping": "color", "parquets": [str(tmp_path)]}]
        with pytest.raises(ValueError, match="selection"):
            self._parse(labels=labels, selection="mean.label.color.nearest_centroid")
        spec = self._parse(
            labels=labels, selection="gundam.label.color.nearest_centroid"
        )
        assert spec.selection.game == GameId.GUNDAM

    def test_a_label_for_an_unscored_game_is_refused(self, tmp_path: Path) -> None:
        labels = [{"game": "gwent", "grouping": "faction", "parquets": [str(tmp_path)]}]
        with pytest.raises(ValueError, match="gwent"):
            self._parse(labels=labels)


class TestHeldOutConfig:
    def test_a_test_tier_game_is_scored_with_an_evaluation_block(self) -> None:
        config = parse_resident_config(
            run_document(
                Path("unused"), holdout=_GUNDAM_HOLDOUT, evaluation=_EVALUATION
            )
        )
        assert config.scoring is not None
        assert config.scoring.scored_held_out_games == (GameId.GUNDAM,)

    def test_its_games_entry_sets_its_deck_box(self) -> None:
        config = parse_resident_config(
            run_document(
                Path("unused"),
                holdout=_GUNDAM_HOLDOUT,
                evaluation=_EVALUATION,
                games={"gundam": {"deck_box_path": "elsewhere/gundam.db"}},
            )
        )
        assert config.scoring is not None
        boxes = config.scoring.scored_held_out_deck_boxes
        assert boxes[GameId.GUNDAM] == Path("elsewhere/gundam.db")

    def test_its_games_entry_without_evaluation_is_refused(self) -> None:
        document = run_document(
            Path("unused"),
            holdout=_GUNDAM_HOLDOUT,
            games={"gundam": {"deck_box_path": "elsewhere/gundam.db"}},
        )
        with pytest.raises(ValueError, match="evaluation"):
            parse_resident_config(document)

    def test_a_source_on_a_test_tier_game_is_refused(self) -> None:
        sources = [
            {"game": "mtg", "positives": "teacher_neighbours", "weight": 1},
            {"game": "gundam", "positives": "decks", "weight": 1},
        ]
        document = run_document(
            Path("unused"), holdout=_GUNDAM_HOLDOUT, sources=sources
        )
        with pytest.raises(ValueError, match="test tier"):
            parse_resident_config(document)

    def test_scoring_that_disagrees_with_the_holdout_is_refused(self) -> None:
        config = parse_resident_config(
            run_document(
                Path("unused"), holdout=_GUNDAM_HOLDOUT, evaluation=_EVALUATION
            )
        )
        plain = parse_resident_config(run_document(Path("unused")))
        with pytest.raises(ValueError, match="test-tier"):
            dataclasses.replace(config, holdout=plain.holdout)


class TestScoredHeldOutGame:
    def _parts(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        patch_run(monkeypatch)
        document = run_document(
            tmp_path / "run", holdout=_GUNDAM_HOLDOUT, evaluation=_EVALUATION
        )
        context = run_context(document)
        structures = assemble_structures(context)
        return context, structures

    def test_it_gets_rows_x_and_a_test_set_but_no_structure(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        context, structures = self._parts(monkeypatch, tmp_path)
        assert set(structures.rows_by_game) == {GameId.MTG}
        assert set(structures.scored_held_out_rows) == {GameId.GUNDAM}
        assert {item.source.game for item in structures.structures} == {GameId.MTG}
        inputs = assemble_inputs(context, structures)
        sets = assemble_scoring_sets(context, structures)
        assert set(inputs) == set(sets) == {GameId.MTG, GameId.GUNDAM}

    def test_every_card_is_its_population_and_every_deck_a_test_deck(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        context, structures = self._parts(monkeypatch, tmp_path)
        rows = structures.scored_held_out_rows[GameId.GUNDAM]
        gundam = assemble_scoring_sets(context, structures)[GameId.GUNDAM]
        assert int(gundam.population.sum()) == rows.count - 1  # all but the sentinel
        assert gundam.decks is not None and gundam.decks.deck_count == 12
        assert not rows.visible[Split.TRAIN].any()

    def test_it_is_scored_but_not_averaged(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        context, structures = self._parts(monkeypatch, tmp_path)
        scorer = round_scorer_of(
            assemble_scoring_sets(context, structures),
            assemble_inputs(context, structures),
            context.config.scoring,
        )
        scores = scorer.score(context.model.card_pipeline.embedding_head)
        assert set(scores.by_game) == {GameId.MTG, GameId.GUNDAM}
        mtg = scores.by_game[GameId.MTG]
        for name, value in scores.means.items():
            assert value == pytest.approx(mtg[name.removeprefix("mean.")])
        gundam = scores.by_game[GameId.GUNDAM]
        assert gundam["deck_auc.heldout_anchor"] == pytest.approx(
            gundam["deck_auc.all"]
        )
        assert "deck_auc.train_tier" not in gundam
