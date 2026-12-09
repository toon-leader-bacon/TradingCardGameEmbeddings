"""Tests for the contrastive positive sources: SplitIds, DeckPositives
(usable decks, distinct visible draws, coverage, Floyd's uniformity) and
SelfPairPositives (own-tier anchors)."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dojos.resident.contrastive import deck_positives
from src.dojos.resident.contrastive.deck_positives import DeckPositives
from src.dojos.resident.contrastive.distinct_draws import distinct_positions
from src.dojos.resident.contrastive.self_pair_positives import SelfPairPositives
from src.dojos.resident.split_tensors import SplitIds
from src.dojos.resident.stage_tier import DojoPart, ExampleSlice, StageTier
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.splits import Split
from tests.dojos.resident.contrastive.contrastive_fakes import (
    DECKS,
    OWN_TIER_ROWS,
    build_context,
    draws,
)
from tests.dojos.tensor_tables.deck_table_fakes import HOLDOUT
from tests.encoder_model.chunked.chunk_fakes import CPU

MTG = DeckSourceId.main(GameId.MTG)


@pytest.fixture
def decks(tmp_path: Path) -> DeckPositives:
    context = build_context(tmp_path)
    table = context.deck_tables.table_of(MTG)
    return DeckPositives(table, context.card_snapshots[GameId.MTG].card_count, 2, CPU)


@pytest.fixture
def self_pairs(tmp_path: Path) -> SelfPairPositives:
    cards = build_context(tmp_path).card_snapshots[GameId.MTG]
    return SelfPairPositives(cards, HOLDOUT, 3, CPU)


class TestSplitIds:
    def _ids(self) -> SplitIds:
        host = {
            Split.TRAIN: np.arange(4, dtype=np.int64),
            Split.VALIDATION: np.arange(2, dtype=np.int64),
            Split.TEST: np.arange(1, dtype=np.int64),
        }
        return SplitIds(host, CPU)

    def test_counts_and_footprint(self) -> None:
        ids = self._ids()
        assert ids.count(Split.TRAIN) == 4
        assert ids.footprint() == (32, 16, 8, 0)

    def test_moves_keep_the_values(self) -> None:
        ids = self._ids()
        ids.move_to(StageTier.DEVICE, frozenset({DojoPart.VALIDATION_TABLES}))
        ids.move_to(StageTier.PINNED, frozenset(DojoPart))
        assert ids.of(Split.VALIDATION).tolist() == [0, 1]

    def test_a_table_not_int64_is_refused(self) -> None:
        host = {split: np.zeros(2, dtype=np.int32) for split in Split}
        with pytest.raises(ValueError, match="int64"):
            SplitIds(host, CPU)


class TestDeckPositives:
    def test_usable_decks_hold_k_visible_entries(self, decks: DeckPositives) -> None:
        assert decks.example_count(Split.TRAIN) == 2
        assert decks.example_count(Split.VALIDATION) == 1
        assert decks.example_count(Split.TEST) == 1

    def test_draws_are_distinct_visible_entries_of_one_deck(
        self, decks: DeckPositives
    ) -> None:
        train_tier = set(OWN_TIER_ROWS[Split.TRAIN])
        rows = decks.draw(Split.TRAIN, 200, draws()).rows

        assert rows.shape == (200, 2)
        for first, second in rows.tolist():
            assert first != second
            assert {first, second} <= train_tier
            assert any({first, second} <= set(deck) for deck in DECKS[:2])

    def test_a_validation_deck_draws_lower_tier_cards_too(
        self, decks: DeckPositives
    ) -> None:
        rows = decks.draw(Split.VALIDATION, 300, draws()).rows
        assert set(rows.flatten().tolist()) == set(DECKS[3])

    def test_coverage_is_the_usable_decks_visible_rows(
        self, decks: DeckPositives
    ) -> None:
        covered = decks.card_rows_used(Split.TRAIN)
        assert np.flatnonzero(covered).tolist() == [3, 9, 10, 11]
        assert np.flatnonzero(decks.card_rows_used(Split.TEST)).tolist() == [0, 1, 4]

    def test_reports_its_table_and_its_own_bytes(self, decks: DeckPositives) -> None:
        assert decks.deck_sources() == frozenset({MTG})
        assert decks.footprint().train_table_bytes == 16
        assert decks.footprint().validation_table_bytes == 8
        assert decks.footprint().test_table_bytes == 8

    def test_a_train_slice_of_one_deck_draws_only_it(
        self, decks: DeckPositives
    ) -> None:
        decks.move_to(
            StageTier.DEVICE,
            frozenset(DojoPart),
            {DojoPart.TRAIN_TABLES: ExampleSlice(0, 1)},
        )

        rows = set(decks.draw(Split.TRAIN, 100, draws()).rows.flatten().tolist())

        assert any(rows <= set(deck) for deck in DECKS[:2])
        assert decks.slice_bytes(DojoPart.TRAIN_TABLES, ExampleSlice(0, 1)) == 8
        assert decks.example_count(Split.TRAIN) == 2

    def test_draws_are_reproducible(self, decks: DeckPositives) -> None:
        first = decks.draw(Split.TRAIN, 50, draws(3)).rows
        assert torch.equal(first, decks.draw(Split.TRAIN, 50, draws(3)).rows)


class TestDistinctPositions:
    def test_every_pair_is_about_equally_likely(self) -> None:
        generator = torch.Generator().manual_seed(0)
        counts = torch.full((20_000,), 5, dtype=torch.int64)

        positions = distinct_positions(counts, 2, generator)

        pairs = Counter(tuple(sorted(pair)) for pair in positions.tolist())
        assert len(pairs) == 10
        assert all(abs(seen - 2000) < 200 for seen in pairs.values())

    def test_k_equal_to_the_count_takes_every_position(self) -> None:
        generator = torch.Generator().manual_seed(0)
        counts = torch.tensor([3, 3], dtype=torch.int64)

        positions = distinct_positions(counts, 3, generator)

        assert [sorted(row) for row in positions.tolist()] == [[0, 1, 2]] * 2


class TestSelfPairPositives:
    def test_anchors_are_the_split_own_tier(
        self, self_pairs: SelfPairPositives
    ) -> None:
        for split, rows in OWN_TIER_ROWS.items():
            assert self_pairs.example_count(split) == len(rows)
            drawn = self_pairs.draw(split, 100, draws()).rows
            assert set(drawn.flatten().tolist()) <= set(rows)

    def test_a_block_row_repeats_its_anchor(
        self, self_pairs: SelfPairPositives
    ) -> None:
        rows = self_pairs.draw(Split.TRAIN, 10, draws()).rows
        assert rows.shape == (10, 3)
        assert bool((rows == rows[:, :1]).all())

    def test_covers_nothing_and_reads_no_decks(
        self, self_pairs: SelfPairPositives
    ) -> None:
        assert not self_pairs.card_rows_used(Split.TRAIN).any()
        assert self_pairs.deck_sources() == frozenset()
        assert self_pairs.game is GameId.MTG


def test_coverage_blocks_by_entries_give_the_same_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = build_context(tmp_path)
    table = context.deck_tables.table_of(MTG)
    count = context.card_snapshots[GameId.MTG].card_count
    whole = DeckPositives(table, count, 2, CPU)
    monkeypatch.setattr(deck_positives, "_COVERAGE_BLOCK_ENTRIES", 3)

    blocked = DeckPositives(table, count, 2, CPU)

    for split in Split:
        assert np.array_equal(
            whole.card_rows_used(split), blocked.card_rows_used(split)
        )
