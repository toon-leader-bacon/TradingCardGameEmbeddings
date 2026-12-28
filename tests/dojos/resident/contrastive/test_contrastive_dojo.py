"""Tests for the single card style (its masks), ContrastiveDojo (drafted
steps, scoring passes, refusals, residency) and the contrastive specs and
their parsers."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.dojos.resident.lesson_scopes import LessonScope
from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    DeckPositivesSpec,
    SelfPairPositivesSpec,
)
from src.dojos.resident.contrastive.pair_objectives import InfoNceObjective, PairMasks
from src.dojos.resident.contrastive.contrastive_style import ContrastivePassPart
from src.dojos.resident.contrastive.positive_source import PositiveLayout
from src.dojos.resident.contrastive.single_card_style import SingleCardStyle
from src.dojos.resident.head_reset_policy import NeverReset, ResetOnSaturation
from src.dojos.resident.dojo_chains import DojoChains
from src.utils.chunk_mods.staged_chain import EMPTY_CHAIN
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.resident_dojo_parsing import parse_dojo_specs
from src.training.resident.dojo_catalog import RESIDENT_DOJO_KINDS
from src.utils.task_staging import DirectTaskCopier
from tests.dojos.resident.contrastive.contrastive_fakes import (
    build_context,
    contrastive_step,
    drafter_of,
)

_COPIES = DirectTaskCopier(torch.device("cpu"))
MTG = DeckSourceId.main(GameId.MTG)


def _spec(**changes: Any) -> ContrastiveDojoSpec:
    fields: dict[str, Any] = {
        "name": "decks.mtg",
        "game": GameId.MTG,
        "augmentation": None,
        "head_reset": NeverReset(),
        "positives": DeckPositivesSpec(),
    }
    fields.update(changes)
    return ContrastiveDojoSpec(**fields)


def _clique_style(chunks: Any) -> SingleCardStyle[PairMasks]:
    """The decks' and self pairs' style: cliques under InfoNCE."""
    return SingleCardStyle(chunks, PositiveLayout.CLIQUE, InfoNceObjective())


class TestSingleCardStyle:
    def test_masks_pair_blocks_ignore_duplicates_and_padding(
        self, tmp_path: Path
    ) -> None:
        style = _clique_style(build_context(tmp_path).tables.chunks_of(GameId.MTG))
        # Two block rows; card 3 appears in both
        order = ContrastivePassPart(np.arange(2), np.array([[3, 9], [3, 10]]))

        masks: PairMasks = style.device_task(order, 6, None, _COPIES)

        assert masks.positives.shape == (6, 6)
        expected_positives = torch.zeros(6, 6)
        expected_positives[0, 1] = expected_positives[1, 0] = 1
        expected_positives[2, 3] = expected_positives[3, 2] = 1
        assert torch.equal(masks.positives, expected_positives)
        # Same card across blocks, the diagonal and padding are ignored
        assert masks.ignored[0, 2] and masks.ignored[2, 0]
        assert not masks.ignored[0, 3]
        assert bool(masks.ignored.diagonal().all())
        assert bool(masks.ignored[4:].all()) and bool(masks.ignored[:, 4:].all())

    def test_self_pair_copies_are_positives(self, tmp_path: Path) -> None:
        style = _clique_style(build_context(tmp_path).tables.chunks_of(GameId.MTG))
        order = ContrastivePassPart(np.arange(1), np.array([[3, 3]]))
        masks: PairMasks = style.device_task(order, 2, None, _COPIES)
        assert masks.positives[0, 1] == 1
        assert not masks.ignored[0, 1]


class TestContrastiveDojo:
    def test_a_train_step_trains(self, tmp_path: Path) -> None:
        dojo = _spec().built(build_context(tmp_path))

        step = contrastive_step(dojo, Split.TRAIN, 4, 9)

        assert step.draft.order.rows.shape == (4, 2)
        loss = dojo.task_loss(torch.randn(9, 4, requires_grad=True), step.task)
        assert loss.value.requires_grad and not loss.baseline.requires_grad

    def test_scoring_takes_each_example_once(self, tmp_path: Path) -> None:
        dojo = _spec().built(build_context(tmp_path))
        cursor = drafter_of(dojo).scoring_pass(
            dojo.drafter_view(), Split.VALIDATION, 10, np.random.default_rng(0)
        )

        first = cursor.peek(100)
        cursor.advance(first.example_count)

        # A permutation: VALIDATION's one deck, once, though 10 were asked
        assert first.example_count == dojo.example_count(Split.VALIDATION) == 1
        assert cursor.peek(100).example_count == 0

    def test_train_is_never_scored(self, tmp_path: Path) -> None:
        dojo = _spec().built(build_context(tmp_path))
        with pytest.raises(ValueError, match="not TRAIN"):
            drafter_of(dojo).scoring_pass(
                dojo.drafter_view(), Split.TRAIN, 10, np.random.default_rng(0)
            )

    def test_a_dojo_without_train_examples_refuses_to_train(
        self, tmp_path: Path
    ) -> None:
        context = build_context(tmp_path)
        dojo = _spec(per_group=5).built(context)  # no TRAIN deck shows 5 cards

        drafter = drafter_of(dojo)
        with pytest.raises(ValueError, match="no TRAIN example"):
            drafter.training_cursor(dojo.drafter_view(), 0)
        cursor = drafter.scoring_pass(
            dojo.drafter_view(), Split.TEST, 3, np.random.default_rng(0)
        )
        assert cursor.peek(3).example_count == 0

    def test_reports_its_deck_table_and_moves_its_own_tables(
        self, tmp_path: Path
    ) -> None:
        dojo = _spec().built(build_context(tmp_path))

        dojo.move_to(StageTier.DEVICE, frozenset(DojoPart))

        assert dojo.deck_sources() == frozenset({MTG})
        assert dojo.head() is None
        assert dojo.footprint().head_parameters == 0
        assert dojo.card_rows_used(Split.TRAIN)[GameId.MTG].sum() == 4

    def test_a_style_over_another_game_is_refused(self, tmp_path: Path) -> None:
        context = build_context(tmp_path)
        source = DeckPositivesSpec().source_of(GameId.MTG, 2, context)
        style = _clique_style(context.tables.chunks_of(GameId.GUNDAM))
        with pytest.raises(ValueError, match="gundam cards but"):
            chains = DojoChains(EMPTY_CHAIN, {GameId.MTG: EMPTY_CHAIN})
            ContrastiveDojo("d", context.holdout, source, style, chains, 0.1)


class TestSpecs:
    def test_self_pairs_run_their_variants_on_every_split(self, tmp_path: Path) -> None:
        spec = _spec(name="self.mtg", positives=SelfPairPositivesSpec("jitter"))

        dojo = spec.built(build_context(tmp_path))

        chain = dojo.chains().chain_for(GameId.MTG, Split.VALIDATION)
        assert len(chain.pointer_mods) == 1  # the jitter shuffle
        assert not chain.size_mods and not chain.vector_mods
        assert dojo.deck_sources() == frozenset()

    def test_variants_that_draw_nothing_are_refused(self, tmp_path: Path) -> None:
        spec = _spec(name="self.mtg", positives=SelfPairPositivesSpec("plain"))
        with pytest.raises(ValueError, match="draws nothing random"):
            spec.built(build_context(tmp_path))

    @pytest.mark.parametrize(
        "changes, message",
        [
            ({"per_group": 1}, "per_group must be >= 2"),
            ({"temperature": 0.0}, "temperature"),
            ({"head_reset": ResetOnSaturation()}, "head_reset must be never"),
        ],
    )
    def test_bad_knobs_are_refused(self, changes: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            _spec(**changes)


class TestParsing:
    def _parsed(self, *entries: dict[str, Any]) -> tuple[Any, ...]:
        sections = [
            ConfigSection(entry, f"dojos[{index}]")
            for index, entry in enumerate(entries)
        ]
        return parse_dojo_specs(sections, RESIDENT_DOJO_KINDS)

    def test_both_kinds_parse(self) -> None:
        decks, pairs = self._parsed(
            {
                "name": "d",
                "kind": "decks.single_card",
                "game": "mtg",
                "temperature": 0.0175,
            },
            {
                "name": "s",
                "kind": "self_pairs.single_card",
                "game": "mtg",
                "variants": "jitter",
            },
        )
        assert decks == _spec(name="d", temperature=0.0175)
        assert pairs.positives == SelfPairPositivesSpec("jitter")
        assert pairs.per_group == 2

    def test_a_scope_parses_and_defaults_to_unset(self) -> None:
        scoped, unset = self._parsed(
            {"name": "d", "kind": "decks.single_card", "game": "mtg", "scope": "game"},
            {"name": "e", "kind": "decks.single_card", "game": "mtg"},
        )
        assert scoped.scope is LessonScope.GAME and unset.scope is None
        with pytest.raises(ValueError, match="scope"):
            self._parsed(
                {
                    "name": "d",
                    "kind": "decks.single_card",
                    "game": "mtg",
                    "scope": "run",
                }
            )

    def test_errors_name_the_entry(self) -> None:
        with pytest.raises(ValueError, match=r"dojos\[0\].*per_group must be >= 2"):
            self._parsed(
                {
                    "name": "d",
                    "kind": "decks.single_card",
                    "game": "mtg",
                    "per_group": 1,
                }
            )
        with pytest.raises(ValueError, match="unknown game"):
            self._parsed({"name": "d", "kind": "decks.single_card", "game": "chess"})
