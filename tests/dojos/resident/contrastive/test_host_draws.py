"""Tests for the contrastive host draws (host_draws.py) and the positive
sources' host halves: each numpy draw against its device form's
distribution (numpy and torch never draw alike), the exact forms
(padded_spans, membership) equal, example ids naming their examples,
resident ids under a slice, and host halves that pickle."""

import pickle
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pytest
import torch

from src.dojos.resident.contrastive import distinct_draws, host_draws
from src.dojos.resident.contrastive.deck_positives import (
    DeckPositives,
    HostDeckMembership,
)
from src.dojos.resident.contrastive.neighbour_tables import neighbour_tables_of
from src.dojos.resident.contrastive.positive_source import (
    HostMembership,
    PositiveLayout,
)
from src.dojos.resident.contrastive.self_pair_positives import SelfPairPositives
from src.dojos.resident.contrastive.teacher_neighbour_positives import (
    TeacherNeighbourPositives,
)
from src.dojos.resident.stage_tier import DojoPart, ExampleSlice, StageTier
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.splits import Split
from tests.dojos.resident.contrastive.contrastive_fakes import (
    DECKS,
    build_context,
    draws,
)
from tests.dojos.resident.contrastive.teacher_fakes import teacher_of, views_of
from tests.dojos.tensor_tables.deck_table_fakes import HOLDOUT
from tests.encoder_model.chunked.chunk_fakes import CPU

MTG = DeckSourceId.main(GameId.MTG)
DRAWS = 40_000
TOLERANCE = 0.015


def _shares(keys: Iterable[tuple[int, ...]]) -> dict[tuple[int, ...], float]:
    """Each key's share of all keys."""
    counts = Counter(keys)
    total = sum(counts.values())
    return {key: count / total for key, count in counts.items()}


def _assert_alike(
    host: Iterable[tuple[int, ...]], device: Iterable[tuple[int, ...]]
) -> None:
    """The two draws reach the same keys and their shares agree."""
    host_shares, device_shares = _shares(host), _shares(device)
    assert host_shares.keys() == device_shares.keys()
    for key in host_shares:
        gap = abs(host_shares.get(key, 0.0) - device_shares.get(key, 0.0))
        assert gap < TOLERANCE, (key, host_shares.get(key), device_shares.get(key))


def _sets(rows: np.ndarray) -> list[tuple[int, ...]]:
    """Each block row's cards as a sorted tuple (order-free)."""
    return [tuple(sorted(row)) for row in rows.tolist()]


def _decks(tmp_path: Path, keep: np.ndarray | None = None) -> DeckPositives:
    context = build_context(tmp_path)
    table = context.deck_tables.table_of(MTG)
    count = context.card_snapshots[GameId.MTG].card_count
    return DeckPositives(table, count, 2, CPU, keep_weights=keep)


def _teachers(tmp_path: Path, **knobs: bool) -> TeacherNeighbourPositives:
    cards = build_context(tmp_path).card_snapshots[GameId.MTG]
    tables = neighbour_tables_of(
        views_of(teacher_of(cards, zero_rows=(9,))), cards, HOLDOUT, 2, False
    )
    settings = {"weighted_draw": False, "weighted_positives": False, **knobs}
    return TeacherNeighbourPositives(GameId.MTG, tables, 13, 3, CPU, **settings)


def _uniform_ids(count: int, seed: int = 99) -> np.ndarray:
    """DRAWS example ids uniformly with replacement, as the cursor draws
    (a seed of their own: a stream shared with the block's draws would
    correlate them)."""
    return np.random.default_rng(seed).integers(0, count, DRAWS)


class TestHostDraws:
    def test_distinct_positions_are_uniform_k_subsets_like_the_device(
        self,
    ) -> None:
        counts = np.full(DRAWS, 5, dtype=np.int64)

        host = host_draws.distinct_positions(counts, 2, np.random.default_rng(0))
        device = distinct_draws.distinct_positions(
            torch.from_numpy(counts), 2, torch.Generator().manual_seed(0)
        )

        assert (host[:, 0] != host[:, 1]).all()
        assert len(set(_sets(host))) == 10
        _assert_alike(_sets(host), _sets(device.numpy()))

    def test_k_equal_to_the_count_takes_every_position(self) -> None:
        counts = np.array([3, 3], dtype=np.int64)

        positions = host_draws.distinct_positions(counts, 3, np.random.default_rng(0))

        assert [sorted(row) for row in positions.tolist()] == [[0, 1, 2]] * 2

    def test_row_shuffles_are_uniform_permutations_like_the_device(self) -> None:
        host = host_draws.row_shuffles(DRAWS, 3, np.random.default_rng(0))
        device = distinct_draws.row_shuffles(
            DRAWS, 3, torch.Generator().manual_seed(0), CPU
        )

        assert len({tuple(row) for row in host.tolist()}) == 6
        _assert_alike(map(tuple, host.tolist()), map(tuple, device.tolist()))

    def test_padded_spans_equal_the_device_form(self) -> None:
        starts, lengths = np.array([0, 5, 9]), np.array([2, 3, 0])

        host = host_draws.padded_spans(starts, lengths, 3)
        device = distinct_draws.padded_spans(
            torch.from_numpy(starts), torch.from_numpy(lengths), 3
        )

        assert host[0].tolist() == device[0].tolist()
        assert host[1].tolist() == device[1].tolist()

    def test_weighted_columns_are_distinct_real_and_proportional(self) -> None:
        weights = np.tile(np.array([4.0, 2.0, 1.0, 1.0], dtype=np.float32), (DRAWS, 1))
        real = np.ones(weights.shape, dtype=bool)
        real[:, 3] = False

        host = host_draws.weighted_distinct_columns(
            weights, real, 2, np.random.default_rng(0)
        )
        device = distinct_draws.weighted_distinct_columns(
            torch.from_numpy(weights),
            torch.from_numpy(real),
            2,
            torch.Generator().manual_seed(0),
        )

        assert (host[:, 0] != host[:, 1]).all() and (host < 3).all()
        _assert_alike(_sets(host), _sets(device.numpy()))


class TestHostDecks:
    def test_a_block_row_is_two_visible_entries_of_the_named_deck(
        self, tmp_path: Path
    ) -> None:
        source = _decks(tmp_path)
        host = source.host_positives()
        usable = host.usable[Split.TRAIN]

        block = host.block_of(
            Split.TRAIN, np.array([1, 0, 1]), np.random.default_rng(0)
        )

        assert block.rows.shape == (3, 2) and block.weights is None
        assert block.membership_ids is not None
        assert block.membership_ids.tolist() == usable[[1, 0, 1]].tolist()
        for row, deck in zip(block.rows.tolist(), block.membership_ids.tolist()):
            assert row[0] != row[1] and set(row) <= set(DECKS[deck])

    def test_draws_match_the_device_draw(self, tmp_path: Path) -> None:
        source = _decks(tmp_path)
        host = source.host_positives()

        block = host.block_of(
            Split.TRAIN,
            _uniform_ids(source.example_count(Split.TRAIN)),
            np.random.default_rng(0),
        )
        device = source.draw(Split.TRAIN, DRAWS, draws(0)).rows

        _assert_alike(_sets(block.rows), _sets(device.numpy()))

    def test_keep_weighted_draws_match_the_device_draw(self, tmp_path: Path) -> None:
        count = build_context(tmp_path).card_snapshots[GameId.MTG].card_count
        keep = np.where(np.arange(count) % 2 == 0, 0.02, 1.0).astype(np.float32)
        source = _decks(tmp_path, keep)
        ids = _uniform_ids(source.example_count(Split.TRAIN))

        block = source.host_positives().block_of(
            Split.TRAIN, ids, np.random.default_rng(0)
        )
        device = source.draw(Split.TRAIN, DRAWS, draws(0)).rows
        uniform = (
            _decks(tmp_path)
            .host_positives()
            .block_of(Split.TRAIN, ids, np.random.default_rng(0))
        )

        _assert_alike(_sets(block.rows), _sets(device.numpy()))
        # A negative control: the weights move the shares
        weighted, plain = _shares(_sets(block.rows)), _shares(_sets(uniform.rows))
        assert max(abs(weighted.get(k, 0.0) - v) for k, v in plain.items()) > 0.05

    def test_membership_equals_the_device_form(self, tmp_path: Path) -> None:
        source = _decks(tmp_path)
        membership: HostMembership = source.host_membership()
        decks = np.array([0, 1, 2, 3], dtype=np.int64)
        rows = np.arange(13, dtype=np.int64)[None, :].repeat(4, axis=0)

        held = membership.holds(decks, rows)

        device = source.holds(torch.from_numpy(decks), torch.from_numpy(rows))
        assert held.tolist() == device.tolist()

    def test_membership_handles_empty_decks_repeats_and_bounds(self) -> None:
        offsets = np.array([0, 0, 3, 5], dtype=np.int64)
        rows = np.array([7, 2, 2, 9, 1], dtype=np.int32)
        membership = HostDeckMembership.of(offsets, rows)
        decks = np.array([0, 1, 2], dtype=np.int64)
        asked = np.array([[2, 7, 0, 99]] * 2 + [[1, 9, 0, 10]], dtype=np.int64)

        held = membership.holds(decks, asked)

        assert membership.sorted_rows.tolist() == [2, 2, 7, 1, 9]
        assert held.tolist() == [
            [False, False, False, False],
            [True, True, False, False],
            [True, True, False, False],
        ]

    def test_resident_ids_follow_the_train_slice(self, tmp_path: Path) -> None:
        source = _decks(tmp_path)
        assert source.resident_ids(Split.TRAIN) is None

        source.move_to(
            StageTier.DEVICE,
            frozenset(DojoPart),
            {DojoPart.TRAIN_TABLES: ExampleSlice(0, 1)},
        )

        resident = source.resident_ids(Split.TRAIN)
        assert resident is not None and len(resident) == 1

    def test_the_host_half_pickles(self, tmp_path: Path) -> None:
        host = _decks(tmp_path).host_positives()

        copy = pickle.loads(pickle.dumps(host))

        block = copy.block_of(Split.TEST, np.array([0]), np.random.default_rng(0))
        assert block.rows.shape == (1, 2)


class TestHostSelfPairs:
    def test_a_block_row_repeats_the_named_anchor(self, tmp_path: Path) -> None:
        cards = build_context(tmp_path).card_snapshots[GameId.MTG]
        source = SelfPairPositives(cards, HOLDOUT, 3, CPU)
        host = source.host_positives()
        anchors = host.anchors[Split.VALIDATION]

        block = host.block_of(
            Split.VALIDATION, np.array([0, 0, 1]), np.random.default_rng(0)
        )

        assert host.layout is PositiveLayout.CLIQUE
        assert block.rows.tolist() == [[anchors[i]] * 3 for i in (0, 0, 1)]
        assert source.resident_ids(Split.VALIDATION) is None


class TestHostTeacherNeighbours:
    @pytest.mark.parametrize("weighted_draw", [False, True])
    def test_stars_match_the_device_draw(
        self, tmp_path: Path, weighted_draw: bool
    ) -> None:
        source = _teachers(tmp_path, weighted_draw=weighted_draw)
        host = source.host_positives()

        block = host.block_of(
            Split.TRAIN,
            _uniform_ids(source.example_count(Split.TRAIN)),
            np.random.default_rng(0),
        )
        device = source.draw(Split.TRAIN, DRAWS, draws(0)).rows.numpy()

        # The anchor, then its neighbours as a set
        def stars(rows: np.ndarray) -> list[tuple[int, ...]]:
            return [(row[0], *sorted(row[1:])) for row in rows.tolist()]

        assert host.layout is PositiveLayout.STAR
        assert all(len(set(row)) == 3 for row in block.rows.tolist())
        _assert_alike(stars(block.rows), stars(device))

    def test_weighted_positives_weigh_the_neighbours_cosines(
        self, tmp_path: Path
    ) -> None:
        source = _teachers(tmp_path, weighted_positives=True)
        host = source.host_positives()
        lists = host.lists[Split.TRAIN]

        block = host.block_of(Split.TRAIN, np.array([0, 1]), np.random.default_rng(0))

        assert block.weights is not None
        assert block.weights[:, 0].tolist() == [1.0, 1.0]
        for anchor, row, weights in zip((0, 1), block.rows, block.weights):
            span = slice(lists.offsets[anchor], lists.offsets[anchor + 1])
            cosines = dict(zip(lists.members[span].tolist(), lists.weights[span]))
            assert [cosines[card] for card in row[1:].tolist()] == pytest.approx(
                weights[1:].tolist()
            )
