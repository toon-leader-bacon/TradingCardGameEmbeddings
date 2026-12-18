import hashlib
from uuid import UUID

import numpy as np
import pytest

from src.evaluation.device_scoring import deck_sampling
from src.evaluation.device_scoring.deck_sampling import (
    EvaluationDeckSpec,
    sample_scoring_decks,
)
from tests.evaluation.device_scoring.scoring_fixtures import (
    card_snapshot,
    deck_snapshot_of,
)

DECKS = [
    [1, 2, 3, 4],
    [2, 3, 5, 6, 7],
    [1, 8],
    [4, 5, 6, 7, 8, 9],
    [3, 6, 9, 10],
]


def _snapshot():
    return deck_snapshot_of(card_snapshot(11), DECKS)


def _ordered(snapshot, deck_rows: list[int], seed: int) -> list[int]:
    def key(row: int) -> bytes:
        uuid = UUID(bytes=snapshot.deck_uuid_bytes[row].tobytes())
        return hashlib.sha256(f"{seed}:{uuid}".encode()).digest()

    return sorted(deck_rows, key=key)


def _member_lists(decks) -> list[list[int]]:
    offsets, members = decks.offsets.tolist(), decks.members.tolist()
    return [members[offsets[g] : offsets[g + 1]] for g in range(decks.deck_count)]


def _eligible(rows: list[int] | None = None) -> np.ndarray:
    result = np.ones(12, dtype=bool) if rows is None else np.isin(np.arange(12), rows)
    result[0] = False  # the sentinel (11 cards + the sentinel = 12 rows)
    return result


class TestSampleScoringDecks:
    def test_decks_come_in_seeded_uuid_order(self) -> None:
        snapshot = _snapshot()
        decks = sample_scoring_decks(
            snapshot,
            np.arange(5),
            _eligible(),
            EvaluationDeckSpec(count=10, seed=3, min_cards=2),
        )
        order = _ordered(snapshot, list(range(5)), seed=3)
        assert _member_lists(decks) == [DECKS[row] for row in order]
        expected_uuids = [
            UUID(bytes=snapshot.deck_uuid_bytes[r].tobytes()) for r in order
        ]
        assert list(decks.deck_uuids) == expected_uuids

    def test_only_eligible_members_are_kept_and_small_decks_dropped(self) -> None:
        snapshot = _snapshot()
        eligible = _eligible([1, 2, 3, 5, 6, 9, 10])
        decks = sample_scoring_decks(
            snapshot,
            np.arange(5),
            eligible,
            EvaluationDeckSpec(count=10, seed=0, min_cards=3),
        )
        kept = {tuple(members) for members in _member_lists(decks)}
        # deck 2 keeps [1] only, deck 3 keeps [5, 6, 9]
        assert kept == {(1, 2, 3), (2, 3, 5, 6), (5, 6, 9), (3, 6, 9, 10)}

    def test_count_caps_the_decks_in_order(self) -> None:
        snapshot = _snapshot()
        spec = EvaluationDeckSpec(count=2, seed=1, min_cards=2)
        decks = sample_scoring_decks(snapshot, np.arange(5), _eligible(), spec)
        order = _ordered(snapshot, list(range(5)), seed=1)
        assert _member_lists(decks) == [DECKS[row] for row in order[:2]]

    def test_only_the_given_deck_rows_are_candidates(self) -> None:
        decks = sample_scoring_decks(
            _snapshot(), np.array([0, 4]), _eligible(), EvaluationDeckSpec(10, 0, 2)
        )
        assert sorted(map(tuple, _member_lists(decks))) == [(1, 2, 3, 4), (3, 6, 9, 10)]

    def test_same_inputs_same_decks(self) -> None:
        spec = EvaluationDeckSpec(count=3, seed=7, min_cards=2)
        first = sample_scoring_decks(_snapshot(), np.arange(5), _eligible(), spec)
        second = sample_scoring_decks(_snapshot(), np.arange(5), _eligible(), spec)
        assert _member_lists(first) == _member_lists(second)

    def test_no_qualifying_deck_gives_none(self) -> None:
        decks = sample_scoring_decks(
            _snapshot(), np.arange(5), _eligible([1]), EvaluationDeckSpec(10, 0, 2)
        )
        assert decks is None

    def test_a_mask_of_another_length_is_refused(self) -> None:
        with pytest.raises(ValueError, match="eligible"):
            sample_scoring_decks(
                _snapshot(),
                np.arange(5),
                np.ones(4, dtype=bool),
                EvaluationDeckSpec(1, 0),
            )

    def test_a_deck_row_outside_the_snapshot_is_refused(self) -> None:
        with pytest.raises(ValueError, match="deck row"):
            sample_scoring_decks(
                _snapshot(), np.array([0, 9]), _eligible(), EvaluationDeckSpec(1, 0)
            )


class TestEvaluationDeckSpec:
    def test_bad_values_are_refused(self) -> None:
        with pytest.raises(ValueError):
            EvaluationDeckSpec(count=0, seed=0)
        with pytest.raises(ValueError):
            EvaluationDeckSpec(count=1, seed=0, min_cards=1)


class TestChunking:
    @pytest.mark.parametrize("chunk", [1, 2, 3])
    @pytest.mark.parametrize("count", [2, 4, 10])
    def test_chunk_size_does_not_change_the_decks(
        self, monkeypatch: pytest.MonkeyPatch, chunk: int, count: int
    ) -> None:
        spec = EvaluationDeckSpec(count=count, seed=5, min_cards=3)
        eligible = _eligible([1, 2, 3, 5, 6, 7, 9, 10])
        whole = sample_scoring_decks(_snapshot(), np.arange(5), eligible, spec)
        monkeypatch.setattr(deck_sampling, "_DECK_CHUNK", chunk)
        chunked = sample_scoring_decks(_snapshot(), np.arange(5), eligible, spec)
        assert _member_lists(chunked) == _member_lists(whole)
        assert chunked.deck_uuids == whole.deck_uuids
