"""CardExampleIndex and serve_picks: which examples a step's cards serve."""

import numpy as np
import pytest

from src.dojos.resident.card_examples import CardExampleIndex, serve_picks


def _index() -> CardExampleIndex:
    # card 7 owns examples 0, 2, 4; card 3 owns 1; example 5's card unknown
    return CardExampleIndex.of(
        np.array([7, 3, 7, 9, 7, -1], dtype=np.int64), np.arange(6, dtype=np.int64)
    )


def _rng() -> np.random.Generator:
    return np.random.default_rng(0)


class TestIndex:
    def test_matches_pair_each_query_with_its_examples(self) -> None:
        queries, ids = _index().matches(np.array([3, 5, 7, -1], dtype=np.int64))

        assert queries.tolist() == [0, 2, 2, 2]
        assert ids.tolist() == [1, 0, 2, 4]

    def test_an_unknown_card_is_not_indexed(self) -> None:
        assert -1 not in _index().codes.tolist()

    def test_an_example_is_indexed_once(self) -> None:
        with pytest.raises(ValueError, match="once"):
            CardExampleIndex.of(np.array([1, 2]), np.array([0, 0]))

    def test_lengths_must_agree(self) -> None:
        with pytest.raises(ValueError):
            CardExampleIndex.of(np.array([1, 2]), np.array([0]))


class TestServePicks:
    def test_each_distinct_card_reads_its_first_place(self) -> None:
        codes = np.array([3, 7, 3, -1, 7], dtype=np.int64)
        none = np.zeros(5, dtype=bool)

        picks = serve_picks(_index(), codes, none, 10, 10, _rng())

        assert sorted(picks.example_ids.tolist()) == [0, 1, 2, 4]
        assert set(picks.card_indices.tolist()) == {0, 1}

    def test_per_card_caps_a_popular_card(self) -> None:
        codes = np.array([7], dtype=np.int64)

        picks = serve_picks(_index(), codes, np.zeros(1, dtype=bool), 10, 2, _rng())

        assert picks.count == 2 and set(picks.example_ids.tolist()) <= {0, 2, 4}

    def test_limit_caps_the_total_in_step_card_order(self) -> None:
        codes = np.array([3, 7, 9], dtype=np.int64)

        picks = serve_picks(_index(), codes, np.zeros(3, dtype=bool), 2, 1, _rng())

        assert picks.count == 2
        assert (np.diff(picks.card_indices) >= 0).all()

    def test_an_excluded_place_is_skipped_for_the_next(self) -> None:
        codes = np.array([3, 3], dtype=np.int64)

        picks = serve_picks(_index(), codes, np.array([True, False]), 10, 10, _rng())

        assert picks.card_indices.tolist() == [1]

    def test_the_same_rng_picks_alike(self) -> None:
        codes = np.array([7, 3, 9], dtype=np.int64)
        none = np.zeros(3, dtype=bool)

        first = serve_picks(_index(), codes, none, 2, 1, np.random.default_rng(5))
        again = serve_picks(_index(), codes, none, 2, 1, np.random.default_rng(5))

        assert first.example_ids.tolist() == again.example_ids.tolist()

    def test_a_limit_of_zero_serves_nothing(self) -> None:
        codes = np.array([7], dtype=np.int64)

        assert (
            serve_picks(_index(), codes, np.zeros(1, dtype=bool), 0, 1, _rng()).count
            == 0
        )

    @pytest.mark.parametrize("limit, per_card", [(-1, 1), (1, 0)])
    def test_bad_knobs_are_refused(self, limit: int, per_card: int) -> None:
        with pytest.raises(ValueError):
            serve_picks(
                _index(),
                np.zeros(1, np.int64),
                np.zeros(1, bool),
                limit,
                per_card,
                _rng(),
            )

    def test_exclusions_of_another_length_are_refused(self) -> None:
        with pytest.raises(ValueError, match="exclusions"):
            serve_picks(
                _index(), np.zeros(2, np.int64), np.zeros(1, bool), 1, 1, _rng()
            )
