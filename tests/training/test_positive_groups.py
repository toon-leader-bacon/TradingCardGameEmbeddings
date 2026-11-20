from dataclasses import replace

import numpy as np
import pytest
import torch

from src.data_refinement.snapshots.stamps import CardSnapshotStamp, DeckSnapshotStamp
from src.schema.holdout import anchor_tier
from src.schema.splits import Split
from src.training.resident_training import positive_groups
from src.training.resident_training.positive_groups import (
    NEIGHBOUR_WEIGHT_FLOOR,
    CsrRows,
    DeckGroups,
    NeighbourLists,
    build_deck_groups,
    build_neighbour_lists,
)
from src.training.resident_training.teacher_placement import teacher_placement_of
from tests.training.resident_structures import (
    ALL_TRAIN,
    MIXED,
    card_snapshot,
    csr_of,
    deck_snapshot_of,
    rows_of,
    split_index_of,
    teacher_of,
)
from src.training.resident_training.card_rows import card_rows_of


def _groups(csr: CsrRows) -> list[list[int]]:
    offsets, members = csr.offsets.tolist(), csr.members.tolist()
    return [members[offsets[g] : offsets[g + 1]] for g in range(csr.group_count)]


class TestCsrRows:
    def test_sizes_are_read_from_the_offsets(self) -> None:
        csr = csr_of([[1, 2], [3, 4, 5], [6, 7]])
        assert (csr.group_count, csr.min_group_size, csr.max_group_size) == (3, 2, 3)

    def test_an_empty_csr_is_representable(self) -> None:
        csr = csr_of([])
        assert (csr.group_count, csr.min_group_size, csr.max_group_size) == (0, 0, 0)

    def test_moved_to_keeps_the_groups(self) -> None:
        csr = csr_of([[1, 2], [3]], [[0.5, 0.25], [1.0]])
        moved = csr.moved_to(torch.device("cpu"))
        assert _groups(moved) == [[1, 2], [3]]
        assert moved.max_group_size == 2

    @pytest.mark.parametrize(
        "offsets, members, message",
        [
            ([1, 2], [5, 6], "start at 0"),
            ([0, 2, 1], [5, 6], "never decrease"),
            ([0, 1], [5, 6], "end at"),
        ],
    )
    def test_malformed_offsets_are_refused(
        self, offsets: list[int], members: list[int], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            CsrRows(
                torch.tensor(offsets, dtype=torch.int64),
                torch.tensor(members, dtype=torch.int32),
                None,
            )

    def test_wrong_dtypes_are_refused(self) -> None:
        with pytest.raises(ValueError, match="int32"):
            CsrRows(torch.tensor([0, 1]), torch.tensor([5]), None)
        with pytest.raises(ValueError, match="float32"):
            CsrRows(
                torch.tensor([0, 1]),
                torch.tensor([5], dtype=torch.int32),
                torch.tensor([1.0, 2.0]),
            )


class TestBuildDeckGroups:
    def test_members_are_the_visible_cards_of_the_splits_decks(self) -> None:
        snapshot = card_snapshot(10)
        rows = card_rows_of(snapshot, ALL_TRAIN)
        # Deck 0 holds the sentinel (row 0)
        decks = deck_snapshot_of(snapshot, [[0, 1, 2, 3], [4, 5], [6, 7, 8]])
        index = split_index_of(decks, ALL_TRAIN, [Split.TRAIN, Split.TEST, Split.TRAIN])

        groups = build_deck_groups(decks, index, rows, Split.TRAIN, 2)

        assert _groups(groups.decks) == [[1, 2, 3], [6, 7, 8]]
        assert groups.dropped == 0
        assert groups.min_cards_per_group == 3

    def test_decks_smaller_than_min_members_are_dropped(self) -> None:
        snapshot = card_snapshot(10)
        rows = card_rows_of(snapshot, ALL_TRAIN)
        decks = deck_snapshot_of(snapshot, [[1, 2], [0, 3], [4, 5, 6], []])
        index = split_index_of(decks, ALL_TRAIN, [Split.TRAIN] * 4)

        groups = build_deck_groups(decks, index, rows, Split.TRAIN, 3)

        assert _groups(groups.decks) == [[4, 5, 6]]
        assert groups.dropped == 3

    def test_cards_invisible_in_the_split_are_left_out(self) -> None:
        snapshot = card_snapshot(40)
        rows = card_rows_of(snapshot, MIXED)
        deck = list(range(1, 41))
        decks = deck_snapshot_of(snapshot, [deck, deck])
        index = split_index_of(decks, MIXED, [Split.TRAIN, Split.TEST])

        for split in (Split.TRAIN, Split.TEST):
            built = build_deck_groups(decks, index, rows, split, 2)
            want = [row for row in deck if rows.visible[split][row]]
            assert _groups(built.decks) == ([want] if len(want) >= 2 else [])

    @pytest.mark.parametrize("deck", [[1, 1, 2], [3, 2, 1]])
    def test_a_deck_breaking_the_snapshot_invariant_is_refused(
        self, deck: list[int]
    ) -> None:
        snapshot = card_snapshot(4)
        rows = card_rows_of(snapshot, ALL_TRAIN)
        decks = deck_snapshot_of(snapshot, [deck])
        index = split_index_of(decks, ALL_TRAIN, [Split.TRAIN])

        with pytest.raises(ValueError, match="out of order or twice"):
            build_deck_groups(decks, index, rows, Split.TRAIN, 2)

    def test_chunks_give_the_same_groups(self, monkeypatch: pytest.MonkeyPatch) -> None:
        snapshot = card_snapshot(10)
        rows = card_rows_of(snapshot, ALL_TRAIN)
        decks = deck_snapshot_of(snapshot, [[1, 2], [3], [4, 5, 6], [7, 8], [9]])
        index = split_index_of(decks, ALL_TRAIN, [Split.TRAIN] * 5)
        whole = build_deck_groups(decks, index, rows, Split.TRAIN, 2)

        monkeypatch.setattr(positive_groups, "_DECK_CHUNK", 2)
        chunked = build_deck_groups(decks, index, rows, Split.TRAIN, 2)

        assert (
            _groups(chunked.decks)
            == _groups(whole.decks)
            == [[1, 2], [4, 5, 6], [7, 8]]
        )
        assert chunked.dropped == whole.dropped == 2

    def test_no_deck_left_is_an_empty_structure(self) -> None:
        snapshot = card_snapshot(4)
        rows = card_rows_of(snapshot, ALL_TRAIN)
        decks = deck_snapshot_of(snapshot, [[1, 2]])
        index = split_index_of(decks, ALL_TRAIN, [Split.TRAIN])

        groups = build_deck_groups(decks, index, rows, Split.TEST, 2)

        assert groups.group_count == 0

    def test_another_card_snapshot_is_refused(self) -> None:
        snapshot = card_snapshot(4)
        rows = card_rows_of(snapshot, ALL_TRAIN)
        other = DeckSnapshotStamp(CardSnapshotStamp("binder-v2", 1), "box-v1", 1)
        decks = deck_snapshot_of(snapshot, [[1, 2]], stamp=other)
        index = split_index_of(decks, ALL_TRAIN, [Split.TRAIN])

        with pytest.raises(ValueError, match="another card snapshot"):
            build_deck_groups(decks, index, rows, Split.TRAIN, 2)

    def test_an_index_under_another_holdout_is_refused(self) -> None:
        snapshot = card_snapshot(4)
        rows = card_rows_of(snapshot, ALL_TRAIN)
        decks = deck_snapshot_of(snapshot, [[1, 2]])
        index = split_index_of(decks, MIXED, [Split.TRAIN])

        with pytest.raises(ValueError, match="another holdout"):
            build_deck_groups(decks, index, rows, Split.TRAIN, 2)

    def test_min_members_below_two_is_refused(self) -> None:
        snapshot = card_snapshot(4)
        rows = card_rows_of(snapshot, ALL_TRAIN)
        decks = deck_snapshot_of(snapshot, [[1, 2]])
        index = split_index_of(decks, ALL_TRAIN, [Split.TRAIN])

        with pytest.raises(ValueError, match="at least 2"):
            build_deck_groups(decks, index, rows, Split.TRAIN, 1)

    def test_deck_groups_carry_no_weights(self) -> None:
        with pytest.raises(ValueError, match="no weights"):
            DeckGroups(rows_of(4), Split.TRAIN, csr_of([[1, 2]], [[1.0, 1.0]]), 0)


class TestTeacherPlacement:
    def test_rows_and_coverage(self) -> None:
        rows = rows_of(6)
        teacher = teacher_of(rows, [5, 2, 3], [[1, 0], [0, 0], [0, 2]], [[], [], []])

        placement = teacher_placement_of(teacher, rows)

        assert placement.card_rows.tolist() == [5, 2, 3]
        assert np.flatnonzero(placement.covered).tolist() == [3, 5]

    def test_another_game_is_refused(self) -> None:
        rows = rows_of(4)
        teacher = teacher_of(rows, [1], [[1.0]], [[]])
        other_table = replace(teacher.table, source_game=rows.game.__class__("gwent"))
        with pytest.raises(ValueError, match="gwent teacher"):
            teacher_placement_of(replace(teacher, table=other_table), rows)

    def test_another_card_snapshot_is_refused(self) -> None:
        rows = rows_of(4)
        teacher = teacher_of(rows, [1], [[1.0]], [[]])
        other_rows = replace(
            rows,
            snapshot_stamp=CardSnapshotStamp("binder-v2", 1),
            visible={s: m.copy() for s, m in rows.visible.items()},
        )
        with pytest.raises(ValueError, match="another card snapshot"):
            teacher_placement_of(teacher, other_rows)


class TestBuildNeighbourLists:
    def _teacher(self) -> tuple:
        rows = rows_of(8)
        # Teacher rows 0..4 are card rows 1..5; row 3's vector is zero
        teacher = teacher_of(
            rows,
            [1, 2, 3, 4, 5],
            [[1, 0], [0.9, 0.1], [0.8, 0.2], [0, 0], [0.1, 0.9]],
            [
                [(1, 0.9), (2, 0.8), (3, 0.0)],
                [(0, 0.9), (2, 0.7)],
                [(0, 0.8)],
                [(0, 0.0), (1, -0.2)],
                [(2, 0.3), (1, 0.2)],
            ],
            confident=[True, True, True, True, False],
        )
        return rows, teacher

    def test_anchors_are_confident_and_neighbours_are_card_rows(self) -> None:
        rows, teacher = self._teacher()

        lists = build_neighbour_lists(teacher, rows, Split.TRAIN, 1, False)

        assert lists.anchors.tolist() == [1, 2, 3, 4]
        assert _groups(lists.neighbours) == [[2, 3, 4], [1, 3], [1], [1, 2]]
        assert lists.covered_only is False
        assert lists.dropped == 0

    def test_weights_are_cosines_floored(self) -> None:
        rows, teacher = self._teacher()

        lists = build_neighbour_lists(teacher, rows, Split.TRAIN, 1, False)

        weights = lists.neighbours.weights
        assert weights is not None
        floor = np.float32(NEIGHBOUR_WEIGHT_FLOOR)
        assert weights.tolist() == pytest.approx(
            [0.9, 0.8, floor, 0.9, 0.7, 0.8, floor, floor]
        )

    def test_require_covered_drops_uncovered_anchors_and_neighbours(self) -> None:
        rows, teacher = self._teacher()

        lists = build_neighbour_lists(teacher, rows, Split.TRAIN, 1, True)

        assert lists.anchors.tolist() == [1, 2, 3]
        assert _groups(lists.neighbours) == [[2, 3], [1, 3], [1]]
        assert lists.covered_only is True

    def test_anchors_short_of_min_neighbours_are_dropped(self) -> None:
        rows, teacher = self._teacher()

        lists = build_neighbour_lists(teacher, rows, Split.TRAIN, 2, False)

        assert lists.anchors.tolist() == [1, 2, 4]
        assert lists.dropped == 1
        assert lists.min_cards_per_group == 3

    def test_anchors_follow_the_splits_tier(self) -> None:
        rows = rows_of(30, MIXED)
        card_rows = list(range(1, 31))
        teacher = teacher_of(
            rows,
            card_rows,
            [[1.0, 0.0]] * 30,
            [[((r + 1) % 30, 0.5)] for r in range(30)],
        )

        for split in (Split.TRAIN, Split.TEST):
            lists = build_neighbour_lists(teacher, rows, split, 1, False)
            for anchor in lists.anchors.tolist():
                uuid = rows.card_uuids[anchor]
                assert rows.holdout.tier_of(uuid, rows.game) is anchor_tier(split)
            for neighbour in lists.neighbours.members.tolist():
                assert rows.visible[split][neighbour]

    @pytest.mark.parametrize(
        "anchors, neighbours",
        [([1, 3], [[2, 1], [4]]), ([1, 3], [[2, 2], [4]])],
        ids=["anchor among its own neighbours", "a neighbour twice"],
    )
    def test_a_group_repeating_a_card_is_refused(
        self, anchors: list[int], neighbours: list[list[int]]
    ) -> None:
        rows = rows_of(6)
        weights = [[1.0] * len(group) for group in neighbours]

        with pytest.raises(ValueError, match="a neighbour group repeats a card"):
            NeighbourLists(
                rows,
                Split.TRAIN,
                torch.tensor(anchors, dtype=torch.int32),
                csr_of(neighbours, weights),
                False,
                0,
            )

    def test_one_card_in_two_groups_is_allowed(self) -> None:
        rows = rows_of(6)

        lists = NeighbourLists(
            rows,
            Split.TRAIN,
            torch.tensor([1, 3], dtype=torch.int32),
            csr_of([[2, 3], [2, 1]], [[1.0, 1.0], [1.0, 1.0]]),
            False,
            0,
        )

        assert lists.group_count == 2

    def test_weights_below_the_floor_are_refused(self) -> None:
        rows = rows_of(4)
        with pytest.raises(ValueError, match="finite"):
            NeighbourLists(
                rows,
                Split.TRAIN,
                torch.tensor([1], dtype=torch.int32),
                csr_of([[2]], [[0.0]]),
                False,
                0,
            )

    def test_min_neighbours_below_one_is_refused(self) -> None:
        rows, teacher = self._teacher()
        with pytest.raises(ValueError, match="at least 1"):
            build_neighbour_lists(teacher, rows, Split.TRAIN, 0, False)
