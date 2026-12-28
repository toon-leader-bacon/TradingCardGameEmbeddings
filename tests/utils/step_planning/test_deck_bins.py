"""Tests for DeckBins: decks packed whole into attention bins."""

import numpy as np
import pytest

from src.utils.step_planning.deck_bins import DeckBins, bins_for_cards
from src.utils.step_planning.step_input import BIN_WIDTH


def _sizes(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def _placed(packing: DeckBins, *sizes: int) -> bool:
    placement = packing.placement_of(_sizes(*sizes))
    if placement is None:
        return False
    packing.record(placement)
    return True


class TestPlacement:
    def test_decks_go_first_fit_and_never_split(self) -> None:
        packing = DeckBins(2)

        assert _placed(packing, 200, 100, 50)
        positions = packing.positions(2 * BIN_WIDTH)

        first, second, third = positions[:200], positions[200:300], positions[300:350]
        assert set(first // BIN_WIDTH) == {0}
        assert set(second // BIN_WIDTH) == {1}  # 100 does not fit beside 200
        assert set(third // BIN_WIDTH) == {0}  # 50 does
        assert len(set(positions.tolist())) == 2 * BIN_WIDTH

    def test_singles_fill_the_gaps_in_bin_order(self) -> None:
        packing = DeckBins(2)

        assert _placed(packing, 250, 1, 1, 1, 1, 1, 1, 1)
        positions = packing.positions(258)

        assert positions[250:256].tolist() == [250, 251, 252, 253, 254, 255]
        assert positions[256] == BIN_WIDTH  # the seventh single opens bin 1
        assert packing.bins_used == 2

    def test_a_batch_that_does_not_fit_asks_none_and_changes_nothing(self) -> None:
        packing = DeckBins(1)
        assert _placed(packing, 200)

        assert packing.placement_of(_sizes(60)) is None
        assert packing.placement_of(_sizes(*([1] * 57))) is None
        assert packing.cards == 200 and packing.deck_sizes.tolist() == [200]

    def test_asking_does_not_record(self) -> None:
        packing = DeckBins(1)

        packing.placement_of(_sizes(10, 1))

        assert packing.cards == 0

    @pytest.mark.parametrize("size", [0, BIN_WIDTH + 1])
    def test_a_deck_of_no_card_or_past_a_bin_is_refused(self, size: int) -> None:
        with pytest.raises(ValueError, match="decks hold"):
            DeckBins(2).placement_of(_sizes(5, size))

    def test_too_few_positions_for_the_cards_is_refused(self) -> None:
        packing = DeckBins(1)
        assert _placed(packing, 10)

        with pytest.raises(ValueError, match="positions"):
            packing.positions(BIN_WIDTH + 1)
        with pytest.raises(ValueError, match="recorded"):
            packing.positions(9)

    def test_an_empty_packing_lays_padding_in_order(self) -> None:
        assert DeckBins(1).positions(4).tolist() == [0, 1, 2, 3]
        assert DeckBins(1).bins_used == 0

    def test_a_placement_asked_before_another_record_is_refused(self) -> None:
        packing = DeckBins(2)
        stale = packing.placement_of(_sizes(10))
        assert _placed(packing, 20)

        with pytest.raises(ValueError, match="before the last record"):
            packing.record(stale)  # type: ignore[arg-type]

    @pytest.mark.parametrize("seed", range(20))
    def test_bins_for_cards_place_any_decks(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        cards = 1024
        packing = DeckBins(bins_for_cards(cards))
        placed = 0
        while placed < cards:
            size = int(min(rng.integers(1, BIN_WIDTH + 1), cards - placed))
            assert _placed(packing, size), f"refused {size} after {placed} cards"
            placed += size

        assert len(set(packing.positions(cards).tolist())) == cards

    def test_bins_for_cards_follow_the_cards(self) -> None:
        assert (bins_for_cards(1), bins_for_cards(256), bins_for_cards(1024)) == (
            3,
            3,
            9,
        )

    def test_no_bin_is_refused(self) -> None:
        with pytest.raises(ValueError, match=">= 1 bin"):
            DeckBins(0)
