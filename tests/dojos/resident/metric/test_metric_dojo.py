"""Tests for MetricDojo end to end: metric files over contrastive_fakes'
build context -> built dojos -> drafted steps, losses, scoring and coverage."""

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
from src.utils.chunk_mods.planned_pointer_mods import PlannedSubtreeMask
from src.utils.chunk_mods.planned_slot_mods import PlannedAbsentKeyFill
from tests.dojos.resident.contrastive.contrastive_fakes import OWN_TIER_ROWS
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MTG,
    MetricFixture,
    card_dojo,
    deck_dojo,
    drafted,
    drafter_of,
    embeddings,
    loss_of,
    pair_dojo,
    two_game_dojo,
)

TRAIN_ROWS = OWN_TIER_ROWS[Split.TRAIN]
SENTINEL = 5


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


class TestSingleCard:
    def test_a_train_step_is_single_train_cards(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)

        (segment,) = drafted(dojo, Split.TRAIN, 8).candidates.segments

        assert len(segment.rows) == 8 and segment.group_sizes.tolist() == [1] * 8
        assert set(segment.rows.tolist()) <= set(TRAIN_ROWS)

    def test_the_loss_trains_the_head_against_a_positive_baseline(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        step = drafted(dojo, Split.TRAIN, 8)

        loss = dojo.task_loss(embeddings(64), step.task)
        loss.value.backward()

        assert torch.isfinite(loss.value) and loss.baseline.item() > 0
        head = dojo.head()
        assert head is not None
        assert all(p.grad is not None for p in head.parameters() if p.requires_grad)

    def test_scoring_places_each_example_once(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)

        step = drafted(dojo, Split.VALIDATION, 100)

        assert sorted(step.draft.example_ids.tolist()) == [0, 1, 2, 3]

    def test_scoring_covers_a_validation_slice_once(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        cut = ExampleSlice(1, 3)
        kept = slice_ids(example_order(Split.VALIDATION, 4), cut)
        dojo.move_to(
            StageTier.DEVICE, frozenset(DojoPart), {DojoPart.VALIDATION_TABLES: cut}
        )

        step = drafted(dojo, Split.VALIDATION, 100)

        assert sorted(step.draft.example_ids.tolist()) == kept.tolist()
        assert torch.isfinite(loss_of(dojo, step))

    def test_scoring_refuses_train(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        with pytest.raises(ValueError, match="not TRAIN"):
            drafter_of(dojo).scoring_pass(
                dojo.drafter_view(), Split.TRAIN, 1, np.random.default_rng(0)
            )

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
        step = drafted(dojo, Split.TRAIN, 8)

        ids = step.draft.example_ids.tolist()
        assert set(ids) <= set(kept.tolist())
        assert step.task.label_rows.tolist() == np.searchsorted(kept, ids).tolist()
        assert torch.isfinite(loss_of(dojo, step))
        assert dojo.slice_bytes(DojoPart.TRAIN_TABLES, cut) == 2 * 4
        assert dojo.example_count(Split.TRAIN) == 4

    def test_a_huber_run_and_attention_pooling_build(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture, pooling=PoolingKind.ATTENTION, hidden=4)
        assert torch.isfinite(loss_of(dojo, drafted(dojo, Split.TRAIN, 4)))


class TestDecks:
    def test_placeholder_keeps_hidden_entries_as_the_unknown_row(
        self, fixture: MetricFixture
    ) -> None:
        dojo = deck_dojo(fixture)

        step = drafted(dojo, Split.VALIDATION, 10)

        # Deck 3 [2, 3, 7, 8, 12] is all visible on VALIDATION
        (segment,) = step.candidates.segments
        assert segment.group_sizes.tolist() == [5]
        assert sorted(segment.rows.tolist()) == [2, 3, 7, 8, 12]

    def test_train_decks_keep_their_length_with_hidden_cards_masked(
        self, fixture: MetricFixture
    ) -> None:
        dojo = deck_dojo(fixture)
        assert dojo.example_count(Split.TRAIN) == 3

        (segment,) = drafted(dojo, Split.TRAIN, 3, seed=3).candidates.segments

        assert set(segment.group_sizes.tolist()) <= {4, 3, 2}
        assert 2 not in segment.rows.tolist()
        assert dojo.deck_sources() == frozenset({DeckSourceId(MTG, "main")})

    def test_drop_card_keeps_the_visible_prefix(self, fixture: MetricFixture) -> None:
        dojo = deck_dojo(fixture, DropCard())

        used = dojo.card_rows_used(Split.TRAIN)[MTG]

        # Deck 1 shows [3, 9]; deck 4 shows [10]; no sentinel
        assert np.flatnonzero(used).tolist() == TRAIN_ROWS

    def test_the_loss_pools_each_deck(self, fixture: MetricFixture) -> None:
        dojo = deck_dojo(fixture)
        step = drafted(dojo, Split.TRAIN, 3, seed=1)
        loss = dojo.task_loss(embeddings(64), step.task)
        assert torch.isfinite(loss.value) and loss.baseline.item() >= 0


class TestPairs:
    def test_train_steps_swap_and_scoring_passes_never(
        self, fixture: MetricFixture
    ) -> None:
        dojo = pair_dojo(fixture)

        train = drafted(dojo, Split.TRAIN, 3, seed=2)
        scoring = drafted(dojo, Split.TEST, 10)

        assert train.task.swapped is not None
        assert scoring.task.swapped is None
        assert train.task.unit_roles.tolist()[:2] == [0, 1]
        assert torch.isfinite(loss_of(dojo, train))

    def test_a_swap_lays_the_second_deck_first(self, fixture: MetricFixture) -> None:
        dojo = pair_dojo(fixture)
        for seed in range(20):
            step = drafted(dojo, Split.TRAIN, 1, seed=seed)
            assert step.task.swapped is not None
            if bool(step.task.swapped[0]):
                example = int(step.draft.example_ids[0])
                break
        else:
            pytest.fail("no swap in 20 draws")
        # TRAIN pairs by id: (0, 1), (1, 4), (4, 0); the first unit is "b"
        second_lengths = {0: 3, 1: 2, 2: 4}
        (segment,) = step.candidates.segments
        assert segment.group_sizes[0] == second_lengths[example]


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

        step = drafted(dojo, Split.TRAIN, 3)
        loss = dojo.task_loss(embeddings(64), step.task)

        assert len(step.draft.example_ids) == 3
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

        step = drafted(dojo, Split.TRAIN, 2)

        assert len(step.draft.example_ids) == 2
        assert step.task.unit_roles.tolist() == [0, 0, 0, 1, 0, 0, 0, 1]
        assert torch.isfinite(loss_of(dojo, step))


class TestTwoGames:
    def test_units_and_examples_number_across_game_segments(
        self, fixture: MetricFixture
    ) -> None:
        dojo = two_game_dojo(fixture)

        for split in (Split.TRAIN, Split.VALIDATION, Split.TEST):
            if dojo.example_count(split) == 0:
                continue
            step = drafted(dojo, split, 12, seed=4)
            segments = step.candidates.segments
            sizes = [size for s in segments for size in s.group_sizes.tolist()]
            if split is not Split.TRAIN:
                assert {s.game for s in segments} == {MTG, GameId.GUNDAM}

            # Each card's unit runs on across segments; padding is -1
            units = step.task.units.tolist()
            expected = np.repeat(np.arange(len(sizes)), sizes).tolist()
            assert units[: len(expected)] == expected
            assert set(units[len(expected) :]) <= {-1}

            # One unit per example, in step order
            examples = len(step.draft.example_ids)
            assert step.task.unit_examples.tolist() == list(range(examples))
            assert torch.isfinite(loss_of(dojo, step))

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
            for window in range(5)
            for i in drafted(dojo, Split.TRAIN, 8, window=window).draft.example_ids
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
        (fill,) = test_chain.size_mods
        (mask,) = test_chain.pointer_mods
        assert isinstance(fill, PlannedAbsentKeyFill)
        assert isinstance(mask, PlannedSubtreeMask) and not test_chain.vector_mods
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
