"""Tests for the key statistics file (KeyStatistics.save / load) and the
key-name pairs files record names as."""

from pathlib import Path

import pytest
import torch

from src.encoder_model.chunked.key_registry import key_name_pairs, key_names_of
from src.encoder_model.chunked.key_statistics import KeyStatistics
from src.schema.game_id import GameId
from tests.encoder_model.chunked.chunk_fakes import statistics
from tests.encoder_model.fakes import HIDDEN

_COST = (GameId.MTG, "cost")
_NAME = (GameId.GUNDAM, "name")


def _vector(seed: int) -> torch.Tensor:
    return torch.rand(HIDDEN, generator=torch.Generator().manual_seed(seed)) + 0.5


def _assert_equal(loaded: KeyStatistics, original: KeyStatistics) -> None:
    assert loaded.stamp == original.stamp
    assert loaded.means.keys() == original.means.keys()
    for name, mean in original.means.items():
        assert torch.equal(loaded.means[name], mean)
    assert torch.equal(loaded.global_mean, original.global_mean)
    if original.scales is None:
        assert loaded.scales is None
        return
    assert loaded.scales is not None
    assert torch.equal(loaded.scales.global_scale, original.scales.global_scale)
    for name, scale in original.scales.per_key.items():
        assert torch.equal(loaded.scales.per_key[name], scale)


class TestSaveAndLoad:
    def test_centres_and_scales_round_trip(self, tmp_path: Path) -> None:
        original = statistics(
            {_COST: _vector(0), _NAME: _vector(1)},
            per_key_scales={_COST: _vector(2), _NAME: _vector(3)},
            global_mean=_vector(4),
            global_scale=_vector(5),
        )
        path = tmp_path / "nested" / "statistics.pt"

        original.save(path)

        _assert_equal(KeyStatistics.load(path), original)

    def test_centres_only_round_trip(self, tmp_path: Path) -> None:
        original = statistics({_COST: _vector(0)})
        original.save(tmp_path / "s.pt")

        _assert_equal(KeyStatistics.load(tmp_path / "s.pt"), original)

    def test_no_fitted_keys_round_trip(self, tmp_path: Path) -> None:
        original = statistics({}, per_key_scales={})
        original.save(tmp_path / "s.pt")

        _assert_equal(KeyStatistics.load(tmp_path / "s.pt"), original)

    def test_the_stamp_still_checks_a_run(self, tmp_path: Path) -> None:
        original = statistics({_COST: _vector(0)})
        original.save(tmp_path / "s.pt")

        KeyStatistics.load(tmp_path / "s.pt").stamp.require_fits(original.stamp)

    def test_another_file_is_refused(self, tmp_path: Path) -> None:
        torch.save({"mean": torch.zeros(HIDDEN)}, tmp_path / "whitening.pt")

        with pytest.raises(ValueError, match="not a key_statistics/1"):
            KeyStatistics.load(tmp_path / "whitening.pt")

    def test_rows_that_do_not_match_the_names_are_refused(self, tmp_path: Path) -> None:
        statistics({_COST: _vector(0)}).save(tmp_path / "s.pt")
        raw = torch.load(tmp_path / "s.pt", weights_only=True)
        raw["means"] = torch.zeros(2, HIDDEN)
        torch.save(raw, tmp_path / "s.pt")

        with pytest.raises(ValueError, match="one row per key name"):
            KeyStatistics.load(tmp_path / "s.pt")

    def test_a_malformed_stamp_is_refused(self, tmp_path: Path) -> None:
        statistics({_COST: _vector(0)}).save(tmp_path / "s.pt")
        raw = torch.load(tmp_path / "s.pt", weights_only=True)
        raw["stamp"]["chunker"] = "sideways"
        torch.save(raw, tmp_path / "s.pt")

        with pytest.raises(ValueError, match="malformed key statistics stamp"):
            KeyStatistics.load(tmp_path / "s.pt")

    def test_a_missing_file_is_reported(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            KeyStatistics.load(tmp_path / "absent.pt")


class TestKeyNamePairs:
    def test_names_round_trip_in_order(self) -> None:
        names = [_NAME, _COST]

        assert key_names_of(key_name_pairs(names), "x") == names

    def test_no_names(self) -> None:
        assert key_names_of(key_name_pairs([]), "x") == []

    @pytest.mark.parametrize(
        "pairs, problem",
        [
            ({"mtg": "cost"}, "must be a list"),
            ([["mtg"]], r"not a \[game, key\] pair"),
            ([["mtg", 3]], r"not a \[game, key\] pair"),
            ([["chess", "cost"]], "'chess' is not a game"),
        ],
    )
    def test_malformed_pairs_are_refused(self, pairs: object, problem: str) -> None:
        with pytest.raises(ValueError, match=problem):
            key_names_of(pairs, "x")
