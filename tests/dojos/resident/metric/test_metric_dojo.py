"""Tests for MetricDojo end to end: metric files over contrastive_fakes'
build context -> built dojos -> orders, losses, scoring and coverage."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.dojos.resident.metric.example_shapes import (
    OptionsShape,
)
from src.dojos.resident.metric.masked_fields import MaskedFields
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.metric.metric_reductions import PoolingKind
from src.dojos.resident.orders import Groups, Singletons
from src.dojos.resident.example_order import example_order, slice_ids
from src.dojos.resident.stage_tier import DojoPart, ExampleSlice, StageTier
from src.dojos.tensor_tables.columns import (
    ByGroupColumn,
    CardListColumn,
    DropCard,
    InputColumn,
    PickIndexLabel,
)
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_mods.chunk_edits import SelectedEdit
from src.utils.chunk_mods.chunk_slot_mods import AbsentKeyFill
from tests.dojos.resident.contrastive.contrastive_fakes import OWN_TIER_ROWS, draws
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MTG,
    MetricFixture,
    card_dojo,
    deck_dojo,
    embeddings,
    pair_dojo,
    two_game_dojo,
)

TRAIN_ROWS = OWN_TIER_ROWS[Split.TRAIN]
SENTINEL = 5


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


class TestSingleCard:
    def test_a_train_order_fills_its_budget_with_train_cards(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)

        order = dojo.train_order(8, draws())

        assert order.size == 8 and order.examples == 8
        assert isinstance(order.segments[0].grouping, Singletons)
        assert set(order.segments[0].rows.tolist()) <= set(TRAIN_ROWS)

    def test_the_loss_trains_the_head_against_a_positive_baseline(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        order = dojo.train_order(8, draws())

        loss = dojo.loss(embeddings(8), order)
        loss.value.backward()

        assert torch.isfinite(loss.value) and loss.baseline.item() > 0
        head = dojo.head()
        assert head is not None
        assert all(p.grad is not None for p in head.parameters() if p.requires_grad)

    def test_scoring_places_each_example_once(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)

        orders = list(dojo.scoring_orders(Split.VALIDATION, 3, 100, draws()))

        assert [order.size for order in orders] == [3, 3]
        ids = torch.cat([order.task.example_ids for order in orders]).tolist()
        assert sorted(ids) == [0, 1, 2, 3]

    def test_scoring_covers_a_validation_slice_once(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        cut = ExampleSlice(1, 3)
        kept = slice_ids(example_order(Split.VALIDATION, 4), cut)
        dojo.move_to(
            StageTier.DEVICE, frozenset(DojoPart), {DojoPart.VALIDATION_TABLES: cut}
        )

        orders = list(dojo.scoring_orders(Split.VALIDATION, 3, 100, draws()))

        ids = torch.cat([order.task.example_ids for order in orders]).tolist()
        assert sorted(ids) == kept.tolist()
        assert all(torch.isfinite(dojo.loss(embeddings(3), o).value) for o in orders)

    def test_scoring_refuses_train(self, fixture: MetricFixture) -> None:
        with pytest.raises(ValueError, match="not TRAIN"):
            card_dojo(fixture).scoring_orders(Split.TRAIN, 3, 1, draws())

    def test_card_rows_used_are_the_splits_cards(self, fixture: MetricFixture) -> None:
        used = card_dojo(fixture).card_rows_used(Split.TRAIN)[MTG]
        assert np.flatnonzero(used).tolist() == TRAIN_ROWS

    def test_a_reset_keeps_the_parameters_and_changes_them(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        head = dojo.head()
        assert head is not None
        before = [(id(p), p.detach().clone()) for p in head.parameters()]

        dojo.reset_head()

        after = list(head.parameters())
        assert [id(p) for p in after] == [identity for identity, _ in before]
        assert any(not torch.equal(p, old) for p, (_, old) in zip(after, before))

    def test_footprint_and_moves(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        head = dojo.head()
        assert head is not None

        footprint = dojo.footprint()
        dojo.move_to(StageTier.DEVICE, frozenset(DojoPart))

        assert footprint.train_table_bytes == 4 * 4
        assert footprint.head_parameters == sum(p.numel() for p in head.parameters())

    def test_a_train_slice_draws_its_examples_and_their_labels(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        cut = ExampleSlice(0, 2)
        kept = slice_ids(
            example_order(Split.TRAIN, dojo.example_count(Split.TRAIN)), cut
        )

        dojo.move_to(
            StageTier.DEVICE, frozenset(DojoPart), {DojoPart.TRAIN_TABLES: cut}
        )
        order = dojo.train_order(8, draws())
        loss = dojo.loss(embeddings(8), order)

        ids = order.task.example_ids.tolist()
        assert set(ids) <= set(kept.tolist())
        assert order.task.label_rows.tolist() == np.searchsorted(kept, ids).tolist()
        assert torch.isfinite(loss.value)
        assert dojo.slice_bytes(DojoPart.TRAIN_TABLES, cut) == 2 * 4
        assert dojo.example_count(Split.TRAIN) == 4

    def test_a_huber_run_and_attention_pooling_build(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture, pooling=PoolingKind.ATTENTION, hidden=4)
        order = dojo.train_order(4, draws())
        assert torch.isfinite(dojo.loss(embeddings(4), order).value)


class TestDecks:
    def test_placeholder_keeps_hidden_entries_as_the_unknown_row(
        self, fixture: MetricFixture
    ) -> None:
        dojo = deck_dojo(fixture)

        orders = list(dojo.scoring_orders(Split.VALIDATION, 8, 10, draws()))

        # Deck 3 [2, 3, 7, 8, 12] is all visible on VALIDATION
        segment = orders[0].segments[0]
        assert isinstance(segment.grouping, Groups) and segment.grouping.sizes == (5,)
        assert sorted(segment.rows.tolist()) == [2, 3, 7, 8, 12]

    def test_train_decks_keep_their_length_with_hidden_cards_masked(
        self, fixture: MetricFixture
    ) -> None:
        dojo = deck_dojo(fixture)
        assert dojo.example_count(Split.TRAIN) == 3

        order = dojo.train_order(12, draws(3))

        segment = order.segments[0]
        assert isinstance(segment.grouping, Groups)
        assert set(segment.grouping.sizes) <= {4, 3, 2}
        assert 2 not in segment.rows.tolist()
        assert dojo.deck_sources() == frozenset({DeckSourceId(MTG, "main")})

    def test_drop_card_keeps_the_visible_prefix(self, fixture: MetricFixture) -> None:
        dojo = deck_dojo(fixture, DropCard())

        used = dojo.card_rows_used(Split.TRAIN)[MTG]

        # Deck 1 shows [3, 9]; deck 4 shows [10]; no sentinel
        assert np.flatnonzero(used).tolist() == TRAIN_ROWS

    def test_the_loss_pools_each_deck(self, fixture: MetricFixture) -> None:
        dojo = deck_dojo(fixture)
        order = dojo.train_order(12, draws(1))
        loss = dojo.loss(embeddings(12), order)
        assert torch.isfinite(loss.value) and loss.baseline.item() >= 0


class TestPairs:
    def test_train_orders_swap_and_scoring_orders_never(
        self, fixture: MetricFixture
    ) -> None:
        dojo = pair_dojo(fixture)

        train = dojo.train_order(16, draws(2))
        scoring = next(iter(dojo.scoring_orders(Split.TEST, 16, 10, draws())))

        assert train.task.swapped is not None
        assert scoring.task.swapped is None
        assert train.task.unit_roles.tolist()[:2] == [0, 1]
        assert torch.isfinite(dojo.loss(embeddings(16), train).value)

    def test_a_swap_lays_the_second_deck_first(self, fixture: MetricFixture) -> None:
        dojo = pair_dojo(fixture)
        for seed in range(20):
            order = dojo.train_order(16, draws(seed))
            assert order.task.swapped is not None
            if bool(order.task.swapped[0]):
                example = int(order.task.example_ids[0])
                break
        else:
            pytest.fail("no swap in 20 draws")
        # TRAIN pairs by id: (0, 1), (1, 4), (4, 0); the first unit is "b"
        second_lengths = {0: 3, 1: 2, 2: 4}
        sizes = order.segments[0].grouping
        assert isinstance(sizes, Groups)
        assert sizes.sizes[0] == second_lengths[example]


def _pick_dojo(fixture: MetricFixture, with_context: bool = False) -> MetricDojo:
    """Draft picks among TRAIN cards, many drafts (hashed splits)."""
    pack = [fixture.uuid(row) for row in (3, 9, 10)]
    count = 30
    frame = pd.DataFrame(
        {
            "pack": [pack] * count,
            "pick": [fixture.uuid(9)] * count,
            "pool": [[fixture.uuid(11)]] * count,
            "draft": [f"d{i}" for i in range(count)],
        }
    )
    inputs = [InputColumn("pack", CardListColumn("pack"), DropCard())]
    if with_context:
        inputs.append(
            InputColumn("pool", CardListColumn("pool"), DropCard(), min_cards=0)
        )
    declaration = fixture.declaration(
        "picks" + ("_pool" if with_context else ""),
        frame,
        tuple(inputs),
        PickIndexLabel("pick", "pack"),
        ByGroupColumn("draft"),
        "pack",
    )
    shape = OptionsShape("pack", "pool" if with_context else None)
    return fixture.dojo(declaration, shape)


class TestOptions:
    def test_the_baseline_is_uniform_over_the_options(
        self, fixture: MetricFixture
    ) -> None:
        dojo = _pick_dojo(fixture)
        assert dojo.example_count(Split.TRAIN) > 0

        order = dojo.train_order(9, draws())
        loss = dojo.loss(embeddings(9), order)

        assert order.examples == 3
        assert loss.baseline.item() == pytest.approx(np.log(3))
        assert torch.isfinite(loss.value)

    def test_novelty_needs_an_options_shape_and_a_novel_answer(
        self, fixture: MetricFixture
    ) -> None:
        rows = 13
        every_row_novel = {MTG: np.ones(rows, dtype=bool)}
        none_novel = {MTG: np.zeros(rows, dtype=bool)}

        picks = _pick_dojo(fixture).option_novelty(Split.TRAIN, every_row_novel)

        assert picks is not None and picks.share == 1.0
        assert picks.loss == pytest.approx(np.log(3))
        assert _pick_dojo(fixture).option_novelty(Split.TRAIN, none_novel) is None
        assert card_dojo(fixture).option_novelty(Split.TRAIN, every_row_novel) is None

    def test_a_context_is_one_unit_after_the_options(
        self, fixture: MetricFixture
    ) -> None:
        dojo = _pick_dojo(fixture, with_context=True)

        order = dojo.train_order(8, draws())

        assert order.examples == 2
        assert order.task.unit_roles.tolist() == [0, 0, 0, 1, 0, 0, 0, 1]
        assert torch.isfinite(dojo.loss(embeddings(8), order).value)


class TestTwoGames:
    def test_units_and_examples_number_across_game_segments(
        self, fixture: MetricFixture
    ) -> None:
        dojo = two_game_dojo(fixture)

        for split in (Split.TRAIN, Split.VALIDATION, Split.TEST):
            if dojo.example_count(split) == 0:
                continue
            if split is Split.TRAIN:
                order = dojo.train_order(64, draws(4))
            else:
                order = next(iter(dojo.scoring_orders(split, 400, 100, draws())))
            real = [s for s in order.segments if isinstance(s.grouping, Groups)]
            sizes = [size for s in real for size in s.grouping.sizes]  # type: ignore[union-attr]
            if split is not Split.TRAIN:
                assert {s.game for s in real} == {MTG, GameId.GUNDAM}

            # Each real row's unit runs on across segments; padding is -1
            units = order.task.units.tolist()
            expected = np.repeat(np.arange(len(sizes)), sizes).tolist()
            assert units[: len(expected)] == expected
            assert set(units[len(expected) :]) <= {-1}

            # One unit per example, in example (id) order
            assert order.task.unit_examples.tolist() == list(range(order.examples))
            ids = order.task.example_ids.tolist()
            assert ids == sorted(ids)
            assert torch.isfinite(dojo.loss(embeddings(order.size), order).value)

    def test_a_slice_balances_over_the_games_it_holds(
        self, fixture: MetricFixture
    ) -> None:
        dojo = two_game_dojo(fixture)
        whole = dojo.example_count(Split.TRAIN)
        cut = ExampleSlice(0, whole - 1)
        kept = set(slice_ids(example_order(Split.TRAIN, whole), cut).tolist())

        dojo.move_to(
            StageTier.DEVICE, frozenset(DojoPart), {DojoPart.TRAIN_TABLES: cut}
        )
        ids = [
            i
            for _ in range(5)
            for i in dojo.train_order(16, draws()).task.example_ids.tolist()
        ]

        assert set(ids) <= kept

    def test_card_rows_used_covers_each_game(self, fixture: MetricFixture) -> None:
        dojo = two_game_dojo(fixture)
        used = dojo.card_rows_used(Split.TRAIN)
        assert set(used) == {MTG, GameId.GUNDAM}


class TestMaskedFields:
    def test_the_task_chain_fills_then_masks_on_every_split(
        self, fixture: MetricFixture
    ) -> None:
        masked = MaskedFields.of_paths({MTG: [("rarity",)]})

        chains = card_dojo(fixture, masked).chains()

        test_chain = chains.chain_for(MTG, Split.TEST)
        assert [type(mod) for mod in test_chain.flat] == [AbsentKeyFill, SelectedEdit]
        assert chains.chain_for(MTG, Split.VALIDATION) == test_chain

    def test_a_key_the_run_lacks_refuses_the_dojo(self, fixture: MetricFixture) -> None:
        masked = MaskedFields.of_paths({MTG: [("rarity",), ("colour", 0)]})
        with pytest.raises(ValueError, match=r"dojo 'card_value.mtg': .*colour"):
            card_dojo(fixture, masked)

    def test_a_game_without_masked_fields_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        masked = MaskedFields.of_paths({GameId.GUNDAM: [("ap",)]})
        with pytest.raises(ValueError, match=r"masks no field of \['mtg'\]"):
            card_dojo(fixture, masked)
