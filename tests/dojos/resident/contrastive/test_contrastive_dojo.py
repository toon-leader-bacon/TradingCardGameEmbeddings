"""Tests for the single card style (orders and masks), ContrastiveDojo
(train and scoring orders, refusals, residency) and the contrastive
specs and their parsers."""

from pathlib import Path
from typing import Any

import pytest
import torch

from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    DeckPositivesSpec,
    SelfPairPositivesSpec,
)
from src.dojos.resident.contrastive.pair_objectives import InfoNceObjective, PairMasks
from src.dojos.resident.contrastive.positive_source import BlockDraw, PositiveLayout
from src.dojos.resident.contrastive.single_card_style import SingleCardStyle
from src.dojos.resident.head_reset_policy import NeverReset, ResetOnSaturation
from src.dojos.resident.chain_sources import ChainSources, DojoChains
from src.utils.chunk_inputs.staged_chain import EMPTY_CHAIN
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.resident_dojo_parsing import parse_dojo_specs
from src.training.resident.dojo_catalog import RESIDENT_DOJO_KINDS
from tests.dojos.resident.contrastive.contrastive_fakes import (
    GENERATOR,
    build_context,
    draws,
)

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
        draw = BlockDraw(torch.tensor([[3, 9], [3, 10]]))

        order = style.order_of(draw, 6, (), GENERATOR)

        masks: PairMasks = order.task
        assert order.size == 6 and order.examples == 2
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
        masks: PairMasks = style.order_of(
            BlockDraw(torch.tensor([[3, 3]])), 2, (), GENERATOR
        ).task
        assert masks.positives[0, 1] == 1
        assert not masks.ignored[0, 1]

    def test_a_budget_below_one_group_is_refused(self, tmp_path: Path) -> None:
        style = _clique_style(build_context(tmp_path).tables.chunks_of(GameId.MTG))
        with pytest.raises(ValueError, match="cannot hold one block"):
            style.groups_for(1, 2)


class TestContrastiveDojo:
    def test_train_orders_fill_the_budget(self, tmp_path: Path) -> None:
        dojo = _spec().built(build_context(tmp_path))

        order = dojo.train_order(9, draws())

        assert order.size == 9
        assert order.examples == 4
        loss = dojo.loss(torch.randn(9, 4, requires_grad=True), order)
        assert loss.value.requires_grad and not loss.baseline.requires_grad

    def test_scoring_stops_at_max_examples(self, tmp_path: Path) -> None:
        dojo = _spec().built(build_context(tmp_path))

        orders = list(dojo.scoring_orders(Split.VALIDATION, 8, 10, draws()))

        assert [order.examples for order in orders] == [4, 4, 2]
        assert all(order.size == 8 for order in orders)

    def test_scoring_requests_are_checked_before_iterating(
        self, tmp_path: Path
    ) -> None:
        dojo = _spec().built(build_context(tmp_path))
        with pytest.raises(ValueError, match="not TRAIN"):
            dojo.scoring_orders(Split.TRAIN, 8, 10, draws())
        with pytest.raises(ValueError, match="cannot hold one block"):
            dojo.scoring_orders(Split.VALIDATION, 1, 10, draws())

    def test_a_dojo_without_train_examples_refuses_to_train(
        self, tmp_path: Path
    ) -> None:
        context = build_context(tmp_path)
        dojo = _spec(per_group=5).built(context)  # no TRAIN deck shows 5 cards

        with pytest.raises(ValueError, match="no TRAIN example"):
            dojo.train_order(10, draws())
        assert list(dojo.scoring_orders(Split.TEST, 10, 3, draws())) == []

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
            chains = DojoChains.of({GameId.MTG: ChainSources(EMPTY_CHAIN)})
            ContrastiveDojo("d", context.holdout, source, style, chains, 0.1)


class TestSpecs:
    def test_self_pairs_run_their_variants_on_every_split(self, tmp_path: Path) -> None:
        spec = _spec(name="self.mtg", positives=SelfPairPositivesSpec("jitter"))

        dojo = spec.built(build_context(tmp_path))

        chain = dojo.chains().chain_for(GameId.MTG, Split.VALIDATION)
        assert len(chain.flat) == 1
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
