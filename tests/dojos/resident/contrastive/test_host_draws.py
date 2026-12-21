"""Tests for the contrastive host draws (host_draws.py) and the positive
sources' host halves: each random draw against its exact distribution,
the exact forms (padded_spans, membership) by hand, example ids naming
their examples, resident ids under a slice, and host halves that pickle."""

import pickle
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pytest

from src.dojos.resident.contrastive import host_draws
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
    OWN_TIER_ROWS,
    build_context,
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


def _assert_drawn_as(
    drawn: Iterable[tuple[int, ...]], expected: Mapping[tuple[int, ...], float]
) -> None:
    """The draw reaches only possible keys, and every key's share is near
    its expected one (a rare key may go undrawn: share 0)."""
    shares = _shares(drawn)
    assert shares.keys() <= {key for key, share in expected.items() if share > 0}
    for key in expected:
        share = shares.get(key, 0.0)
        assert abs(share - expected[key]) < TOLERANCE, (key, share, expected[key])


def _pair_shares(
    entries: Sequence[int], weights: Sequence[float]
) -> dict[tuple[int, ...], float]:
    """Each sorted pair's chance under successive sampling of two distinct
    entries in proportion to weights."""
    total = sum(weights)
    result: dict[tuple[int, ...], float] = Counter()
    for (a, wa), (b, wb) in permutations(zip(entries, weights), 2):
        result[tuple(sorted((a, b)))] += wa / total * wb / (total - wa)
    return dict(result)


def _mixed(parts: Sequence[Mapping[tuple[int, ...], float]]) -> dict:
    """The even mixture of parts (one per uniformly drawn example)."""
    result: dict[tuple[int, ...], float] = Counter()
    for part in parts:
        for key, share in part.items():
            result[key] += share / len(parts)
    return dict(result)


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


def _train_visible(deck: int) -> list[int]:
    """deck's entries a TRAIN draw sees: its TRAIN-tier cards."""
    return [row for row in DECKS[deck] if row in OWN_TIER_ROWS[Split.TRAIN]]


def _uniform_ids(count: int, seed: int = 99) -> np.ndarray:
    """DRAWS example ids uniformly with replacement, as the cursor draws
    (a seed of their own: a stream shared with the block's draws would
    correlate them)."""
    return np.random.default_rng(seed).integers(0, count, DRAWS)


class TestHostDraws:
    def test_distinct_positions_are_uniform_k_subsets(self) -> None:
        counts = np.full(DRAWS, 5, dtype=np.int64)

        host = host_draws.distinct_positions(counts, 2, np.random.default_rng(0))

        assert (host[:, 0] != host[:, 1]).all()
        _assert_drawn_as(_sets(host), {pair: 0.1 for pair in combinations(range(5), 2)})

    def test_k_equal_to_the_count_takes_every_position(self) -> None:
        counts = np.array([3, 3], dtype=np.int64)

        positions = host_draws.distinct_positions(counts, 3, np.random.default_rng(0))

        assert [sorted(row) for row in positions.tolist()] == [[0, 1, 2]] * 2

    def test_row_shuffles_are_uniform_permutations(self) -> None:
        host = host_draws.row_shuffles(DRAWS, 3, np.random.default_rng(0))

        expected = {order: 1 / 6 for order in permutations(range(3))}
        _assert_drawn_as(map(tuple, host.tolist()), expected)

    def test_padded_spans_repeat_the_start_past_each_span(self) -> None:
        starts, lengths = np.array([0, 5, 9]), np.array([2, 3, 0])

        positions, real = host_draws.padded_spans(starts, lengths, 3)

        assert positions.tolist() == [[0, 1, 0], [5, 6, 7], [9, 9, 9]]
        assert real.tolist() == [
            [True, True, False],
            [True, True, True],
            [False, False, False],
        ]

    def test_weighted_columns_are_distinct_real_and_proportional(self) -> None:
        weights = np.tile(np.array([4.0, 2.0, 1.0, 1.0], dtype=np.float32), (DRAWS, 1))
        real = np.ones(weights.shape, dtype=bool)
        real[:, 3] = False

        host = host_draws.weighted_distinct_columns(
            weights, real, 2, np.random.default_rng(0)
        )

        assert (host[:, 0] != host[:, 1]).all() and (host < 3).all()
        _assert_drawn_as(_sets(host), _pair_shares([0, 1, 2], [4.0, 2.0, 1.0]))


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

    def test_draws_are_uniform_pairs_of_each_deck_visible_cards(
        self, tmp_path: Path
    ) -> None:
        source = _decks(tmp_path)
        host = source.host_positives()

        block = host.block_of(
            Split.TRAIN,
            _uniform_ids(source.example_count(Split.TRAIN)),
            np.random.default_rng(0),
        )

        visible = [_train_visible(deck) for deck in host.usable[Split.TRAIN]]
        expected = _mixed(
            [_pair_shares(cards, [1.0] * len(cards)) for cards in visible]
        )
        _assert_drawn_as(_sets(block.rows), expected)

    def test_keep_weighted_draws_weigh_each_card(self, tmp_path: Path) -> None:
        count = build_context(tmp_path).card_snapshots[GameId.MTG].card_count
        keep = np.where(np.arange(count) % 2 == 0, 0.02, 1.0).astype(np.float32)
        source = _decks(tmp_path, keep)
        ids = _uniform_ids(source.example_count(Split.TRAIN))

        block = source.host_positives().block_of(
            Split.TRAIN, ids, np.random.default_rng(0)
        )
        uniform = (
            _decks(tmp_path)
            .host_positives()
            .block_of(Split.TRAIN, ids, np.random.default_rng(0))
        )

        usable = source.host_positives().usable[Split.TRAIN]
        visible = [_train_visible(deck) for deck in usable]
        expected = _mixed(
            [_pair_shares(c, [float(keep[r]) for r in c]) for c in visible]
        )
        _assert_drawn_as(_sets(block.rows), expected)
        # A negative control: the weights move the shares
        weighted, plain = _shares(_sets(block.rows)), _shares(_sets(uniform.rows))
        assert max(abs(weighted.get(k, 0.0) - v) for k, v in plain.items()) > 0.05

    def test_membership_holds_each_deck_entries(self, tmp_path: Path) -> None:
        source = _decks(tmp_path)
        membership: HostMembership = source.host_membership()
        decks = np.array([0, 1, 2, 3], dtype=np.int64)
        rows = np.arange(13, dtype=np.int64)[None, :].repeat(4, axis=0)

        held = membership.holds(decks, rows)

        # Every entry of the deck, hidden on TRAIN or not
        assert held.tolist() == [[row in DECKS[d] for row in range(13)] for d in decks]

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
    def test_stars_draw_two_neighbours_of_the_anchor(
        self, tmp_path: Path, weighted_draw: bool
    ) -> None:
        source = _teachers(tmp_path, weighted_draw=weighted_draw)
        host = source.host_positives()

        block = host.block_of(
            Split.TRAIN,
            _uniform_ids(source.example_count(Split.TRAIN)),
            np.random.default_rng(0),
        )

        # The anchor, then its neighbours as a set
        def stars(rows: np.ndarray) -> list[tuple[int, ...]]:
            return [(row[0], *sorted(row[1:])) for row in rows.tolist()]

        lists = host.lists[Split.TRAIN]
        parts = []
        for anchor in range(len(lists.anchors)):
            span = slice(lists.offsets[anchor], lists.offsets[anchor + 1])
            members = lists.members[span].tolist()
            weights = lists.weights[span] if weighted_draw else np.ones(len(members))
            pairs = _pair_shares(members, [float(w) for w in weights])
            parts.append(
                {(int(lists.anchors[anchor]), *p): v for p, v in pairs.items()}
            )
        assert host.layout is PositiveLayout.STAR
        assert all(len(set(row)) == 3 for row in block.rows.tolist())
        _assert_drawn_as(stars(block.rows), _mixed(parts))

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
