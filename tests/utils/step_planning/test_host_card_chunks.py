"""Tests for HostCardChunks: weights beside the pointers, kept, added
and replaced slots."""

import numpy as np
import pytest

from src.schema.game_id import GameId
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.host_card_chunks import HostCardChunks


def _cards(weights: list[float]) -> HostCardChunks:
    """Two cards: ids 10, 11 and 12."""
    pointers = CsrIds.of_lengths(np.array([2, 1]), np.array([10, 11, 12]))
    return HostCardChunks(
        GameId.MTG,
        pointers,
        np.array(weights, dtype=np.float32),
        np.zeros(2, dtype=bool),
    )


class TestHostCardChunks:
    def test_unit_weighted_cards_have_weight_one(self) -> None:
        pointers = CsrIds.of_lengths(np.array([2, 0]), np.array([1, 2]))

        cards = HostCardChunks.unit_weighted(
            GameId.MTG, pointers, np.array([False, True])
        )

        assert cards.weights.tolist() == [1.0, 1.0]
        assert cards.real.all()

    def test_a_prefix_keeps_the_first_cards_and_their_weights(self) -> None:
        cards = HostCardChunks(
            GameId.MTG,
            CsrIds.of_lengths(np.array([2, 1]), np.array([10, 11, 12])),
            np.array([0.5, 1.0, 0.25], dtype=np.float32),
            np.array([False, False]),
        )

        first = cards.prefix(1)

        assert first.pointers.ids.tolist() == [10, 11]
        assert first.weights.tolist() == [0.5, 1.0]
        assert first.absent.tolist() == [False]

    def test_weights_of_another_length_are_refused(self) -> None:
        with pytest.raises(ValueError, match="for 3 slots"):
            _cards([1.0, 1.0])

    def test_added_ids_come_at_weight_one_after_the_own(self) -> None:
        cards = _cards([0.0, 1.0, 0.5])
        added = CsrIds.of_lengths(np.array([1, 1]), np.array([20, 21]))

        result = cards.with_added(added)

        assert result.pointers.ids.tolist() == [10, 11, 20, 12, 21]
        assert result.weights.tolist() == [0.0, 1.0, 1.0, 0.5, 1.0]

    def test_kept_slots_keep_their_weights(self) -> None:
        cards = _cards([0.0, 1.0, 0.5])

        result = cards.kept(np.array([False, True, True]))

        assert result.pointers.ids.tolist() == [11, 12]
        assert result.weights.tolist() == [1.0, 0.5]
        assert result.pointers.lengths.tolist() == [1, 1]

    def test_with_slots_replaces_ids_and_weights_in_place(self) -> None:
        cards = _cards([1.0, 1.0, 1.0])

        result = cards.with_slots(np.array([5, 6, 7]), np.array([1.0, 0.0, 1.0]))

        assert result.pointers.ids.tolist() == [5, 6, 7]
        assert result.pointers.lengths.tolist() == [2, 1]
        assert result.real.tolist() == [True, False, True]
        assert cards.pointers.ids.tolist() == [10, 11, 12]  # unchanged

    def test_with_slots_of_another_count_is_refused(self) -> None:
        with pytest.raises(ValueError, match="for 3 slots"):
            _cards([1.0] * 3).with_slots(np.array([5]), np.array([1.0]))
