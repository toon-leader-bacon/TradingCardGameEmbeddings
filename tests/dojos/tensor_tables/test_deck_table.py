"""Tests for the shared deck tables: the catalog and DeckSourceId, a
DeckTable's tier-ordered entries and visible prefixes, its moves, and the
DeckTables registry."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.data_refinement.deck_box.deck_box import DeckBox
from src.data_refinement.deck_box.deck_box_catalog import MAIN_BOX, deck_box_path
from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.deck_snapshot import DeckSnapshot
from src.data_refinement.snapshots.stamps import (
    DECK_SNAPSHOT_FORMAT_VERSION,
    DeckSnapshotStamp,
)
from src.dojos.file_managers.deck_split_index import DeckSplitIndex
from src.dojos.resident.stage_tier import StageTier
from src.dojos.tensor_tables import deck_table
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable, DeckTables
from src.schema.game_id import GameId
from src.schema.holdout import TIER_ORDER, HoldoutSpec
from src.schema.splits import Split
from tests.utils.chunk_inputs.chunk_input_fakes import two_games

CPU = torch.device("cpu")
MTG = DeckSourceId.main(GameId.MTG)

# Seed 2 puts the twelve MTG cards in every tier
HOLDOUT = HoldoutSpec(2, (1, 1, 1), frozenset())

# Decks as card indices (the snapshot keeps them ascending); 8 is MTG's
# Unknown sentinel; deck 2 is empty
DECKS = [[0, 1, 2, 3, 8, 9], [4, 5], [], [6, 7, 10, 11]]
DECK_SPLITS = [Split.TRAIN, Split.VALIDATION, Split.TRAIN, Split.TEST]
SPLIT_CODES = {Split.TRAIN: 0, Split.VALIDATION: 1, Split.TEST: 2}


def _ranks(cards: CardSnapshot) -> list[int]:
    """Each row's tier rank under HOLDOUT, the sentinel ranking last."""
    return [
        (
            len(TIER_ORDER)
            if row == cards.unknown_index
            else TIER_ORDER.index(HOLDOUT.tier_of(uuid, GameId.MTG))
        )
        for row, uuid in enumerate(cards.card_uuids)
    ]


def _snapshot(cards: CardSnapshot, decks: list[list[int]] = DECKS) -> DeckSnapshot:
    lengths = [len(deck) for deck in decks]
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    indices = np.array([i for deck in decks for i in deck], dtype=np.uint16)
    stamp = DeckSnapshotStamp(cards.stamp, "box v1", DECK_SNAPSHOT_FORMAT_VERSION)
    uuids = np.zeros((len(decks), 16), dtype=np.uint8)
    counts = np.ones(len(indices), dtype=np.uint8)
    table: Any = None
    return DeckSnapshot(stamp, cards, uuids, offsets, indices, counts, table)


def _splits(
    snapshot: DeckSnapshot, splits: list[Split] = DECK_SPLITS
) -> DeckSplitIndex:
    codes = np.array([SPLIT_CODES[split] for split in splits], dtype=np.uint8)
    return DeckSplitIndex("key", snapshot.stamp, codes)


@pytest.fixture
def cards(tmp_path: Path) -> CardSnapshot:
    return two_games(tmp_path)[GameId.MTG].card_snapshot


@pytest.fixture
def table(cards: CardSnapshot) -> DeckTable:
    snapshot = _snapshot(cards)
    return DeckTable.of(MTG, snapshot, _splits(snapshot), HOLDOUT, CPU)


class TestCatalog:
    def test_the_main_box_is_the_conventional_path(self) -> None:
        assert deck_box_path(GameId.MTG, MAIN_BOX) == DeckBox.default_output_path(
            GameId.MTG
        )
        assert MTG.deck_box_path() == DeckBox.default_output_path(GameId.MTG)

    def test_an_unknown_box_is_refused(self) -> None:
        with pytest.raises(KeyError, match="kingdoms"):
            DeckSourceId(GameId.MTG, "kingdoms").deck_box_path()

    def test_labels(self) -> None:
        assert MTG.label() == "mtg"
        assert DeckSourceId(GameId.MTG, "pools").label() == "mtg/pools"


class TestDeckTable:
    def test_each_split_sees_a_prefix_of_visible_cards(
        self, cards: CardSnapshot, table: DeckTable
    ) -> None:
        ranks = _ranks(cards)
        rows = table.card_rows.numpy()
        limits = {Split.TRAIN: 0, Split.VALIDATION: 1, Split.TEST: 2}
        for deck, original in enumerate(DECKS):
            start, stop = table.host_offsets[deck], table.host_offsets[deck + 1]
            entries = list(rows[start:stop])
            # The same cards, ordered by tier, ascending within a tier
            assert sorted(entries) == sorted(original)
            assert entries == sorted(original, key=lambda row: (ranks[row], row))
            for split, limit in limits.items():
                count = table.host_visible_counts[split][deck]
                assert count == sum(ranks[row] <= limit for row in original)
                assert cards.unknown_index not in entries[:count]

    def test_split_decks_come_from_the_split_index(self, table: DeckTable) -> None:
        assert list(table.split_decks[Split.TRAIN]) == [0, 2]
        assert list(table.split_decks[Split.VALIDATION]) == [1]
        assert list(table.split_decks[Split.TEST]) == [3]
        assert table.deck_count == 4

    def test_device_counts_match_the_host(self, table: DeckTable) -> None:
        for split in Split:
            assert np.array_equal(
                table.visible_counts(split).numpy(), table.host_visible_counts[split]
            )
        assert np.array_equal(table.offsets.numpy(), table.host_offsets)

    def test_blocks_give_the_same_order(
        self, cards: CardSnapshot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        snapshot = _snapshot(cards)
        whole = DeckTable.of(MTG, snapshot, _splits(snapshot), HOLDOUT, CPU)
        monkeypatch.setattr(deck_table, "_BLOCK_ENTRIES", 3)

        blocked = DeckTable.of(MTG, snapshot, _splits(snapshot), HOLDOUT, CPU)

        assert torch.equal(whole.card_rows, blocked.card_rows)
        for split in Split:
            assert torch.equal(
                whole.visible_counts(split), blocked.visible_counts(split)
            )

    @pytest.mark.parametrize(
        "decks",
        [
            [[], [], [0, 1, 8], [], []],  # empty blocks lead and trail
            [[], []],  # no entries at all
            [],  # no decks
        ],
    )
    def test_blocks_without_entries(
        self,
        cards: CardSnapshot,
        monkeypatch: pytest.MonkeyPatch,
        decks: list[list[int]],
    ) -> None:
        monkeypatch.setattr(deck_table, "_BLOCK_ENTRIES", 1)
        snapshot = _snapshot(cards, decks)
        splits = _splits(snapshot, [Split.TRAIN] * len(decks))

        table = DeckTable.of(MTG, snapshot, splits, HOLDOUT, CPU)

        ranks = _ranks(cards)
        expected = [
            row
            for deck in decks
            for row in sorted(deck, key=lambda row: (ranks[row], row))
        ]
        assert list(table.card_rows.numpy()) == expected
        assert table.deck_count == len(decks)
        for split in Split:
            assert table.host_visible_counts[split].shape == (len(decks),)

    def test_host_arrays_are_read_only(self, table: DeckTable) -> None:
        with pytest.raises(ValueError, match="read-only"):
            table.host_visible_counts[Split.TRAIN][0] = 9

    def test_nbytes_counts_offsets_rows_and_counts(self, table: DeckTable) -> None:
        entries, decks = sum(len(deck) for deck in DECKS), len(DECKS)
        assert table.nbytes() == (decks + 1) * 8 + entries * 4 + 3 * decks * 4

    def test_moves_are_idempotent(self, table: DeckTable) -> None:
        assert table.tier is StageTier.PINNED
        table.move_to(StageTier.DEVICE)
        table.move_to(StageTier.DEVICE)
        assert table.tier is StageTier.DEVICE
        table.move_to(StageTier.PINNED)
        assert table.tier is StageTier.PINNED

    def test_a_split_of_another_snapshot_is_refused(self, cards: CardSnapshot) -> None:
        snapshot = _snapshot(cards)
        other = DeckSplitIndex(
            "key",
            DeckSnapshotStamp(cards.stamp, "box v2", DECK_SNAPSHOT_FORMAT_VERSION),
            np.zeros(len(DECKS), dtype=np.uint8),
        )
        with pytest.raises(ValueError, match="another deck snapshot"):
            DeckTable.of(MTG, snapshot, other, HOLDOUT, CPU)

    def test_inconsistent_arrays_are_refused(self, table: DeckTable) -> None:
        counts = {split: np.zeros(4, dtype=np.int32) for split in Split}
        with pytest.raises(ValueError, match="offsets run"):
            DeckTable(
                MTG,
                table.stamp,
                np.array([0, 2, 5], dtype=np.int64),
                np.zeros(4, dtype=np.int32),
                {},
                counts,
                CPU,
            )

    def test_visible_counts_not_one_per_deck_are_refused(
        self, table: DeckTable
    ) -> None:
        counts = {split: np.zeros(4, dtype=np.int32) for split in Split}
        counts[Split.TEST] = np.zeros(3, dtype=np.int32)
        with pytest.raises(ValueError, match="split test: need one visible count"):
            DeckTable(
                MTG,
                table.stamp,
                table.host_offsets,
                table.card_rows.numpy(),
                table.split_decks,
                counts,
                CPU,
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_a_gpu_table_is_pinned_and_moves_to_the_device(
        self, cards: CardSnapshot
    ) -> None:
        snapshot = _snapshot(cards)
        device = torch.device("cuda")
        table = DeckTable.of(MTG, snapshot, _splits(snapshot), HOLDOUT, device)
        assert table.card_rows.is_pinned()

        table.move_to(StageTier.DEVICE)

        assert table.card_rows.device.type == "cuda"
        assert table.visible_counts(Split.TEST).device.type == "cuda"


class _Shelf:
    """Hands out one deck snapshot per game; counts its calls."""

    def __init__(self, snapshot: DeckSnapshot) -> None:
        self._snapshot = snapshot
        self.calls = 0

    def deck_snapshot(self, game: GameId, path: Path) -> DeckSnapshot:
        self.calls += 1
        return self._snapshot

    def deck_split_index(
        self, snapshot: DeckSnapshot, holdout: HoldoutSpec
    ) -> DeckSplitIndex:
        return _splits(snapshot)


class TestDeckTables:
    def _tables(self, cards: CardSnapshot) -> tuple[DeckTables, _Shelf]:
        shelf = _Shelf(_snapshot(cards))
        return DeckTables(shelf, {GameId.MTG: cards}, HOLDOUT, CPU), shelf

    def test_a_table_is_built_once(self, cards: CardSnapshot) -> None:
        tables, shelf = self._tables(cards)

        first = tables.table_of(MTG)

        assert tables.table_of(MTG) is first
        assert shelf.calls == 1
        assert tables.built() == {MTG: first}

    def test_a_game_outside_the_run_is_refused_before_opening(
        self, cards: CardSnapshot
    ) -> None:
        tables, shelf = self._tables(cards)
        with pytest.raises(ValueError, match="not a run game"):
            tables.table_of(DeckSourceId.main(GameId.GUNDAM))
        assert shelf.calls == 0

    def test_a_new_source_after_built_is_refused(self, cards: CardSnapshot) -> None:
        tables, _ = self._tables(cards)
        table = tables.table_of(MTG)
        tables.built()

        assert tables.table_of(MTG) is table
        with pytest.raises(ValueError, match="after the deck tables"):
            tables.table_of(DeckSourceId(GameId.MTG, "pools"))

    def test_decks_over_other_cards_are_refused(
        self, cards: CardSnapshot, tmp_path: Path
    ) -> None:
        other = two_games(tmp_path / "other")[GameId.GUNDAM].card_snapshot
        shelf = _Shelf(_snapshot(cards))
        tables = DeckTables(shelf, {GameId.MTG: other}, HOLDOUT, CPU)
        with pytest.raises(ValueError, match="another\\s+card snapshot"):
            tables.table_of(MTG)
