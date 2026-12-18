from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.intrinsic.embedding.centered_embedding_table import (
    CenteredEmbeddingTable,
)
from src.evaluation.intrinsic.embedding_geometry import EmbeddingGeometry
from src.schema.game_id import GameId
from tests.evaluation.intrinsic.tables import labeled_table


def _brute_mean_cosine(
    vectors: np.ndarray, first: list[int], second: list[int]
) -> float:
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    if first == second:
        pairs = [(i, j) for i, j in combinations(first, 2)]
    else:
        pairs = [(i, j) for i in first for j in second]
    return float(np.mean([unit[i] @ unit[j] for i, j in pairs]))


def _two_games(tmp_path: Path, offset: float = 0.0):
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((12, 6)) + offset
    vectors[:7, 0] += 2.0  # MTG leans one way
    vectors[7:, 1] += 2.0  # Gwent another
    games = [GameId.MTG] * 7 + [GameId.GWENT] * 5
    table, _ = labeled_table(tmp_path / "t.db", vectors, [None] * 12, games)
    return table


def _run(table, out: Path) -> dict:
    return dict(EmbeddingGeometry().run(table, out).scalars)


def test_cosines_match_brute_force_over_pairs(tmp_path: Path) -> None:
    table = _two_games(tmp_path)
    with table:
        rows = table.rows()
        vectors = table.vectors_for(rows).astype(np.float64)
        scalars = _run(table, tmp_path / "out")

    mtg = [i for i, row in enumerate(rows) if row.source_game == GameId.MTG]
    gwent = [i for i, row in enumerate(rows) if row.source_game == GameId.GWENT]
    everyone = list(range(len(rows)))
    same = {
        "mtg": _brute_mean_cosine(vectors, mtg, mtg),
        "gwent": _brute_mean_cosine(vectors, gwent, gwent),
    }
    assert scalars["mean_cosine"] == pytest.approx(
        _brute_mean_cosine(vectors, everyone, everyone)
    )
    assert scalars["same_game_cosine.mtg"] == pytest.approx(same["mtg"])
    assert scalars["same_game_cosine.gwent"] == pytest.approx(same["gwent"])
    assert scalars["same_game_cosine"] == pytest.approx(np.mean(list(same.values())))
    assert scalars["cross_game_cosine"] == pytest.approx(
        _brute_mean_cosine(vectors, mtg, gwent)
    )
    centered = vectors - vectors.mean(axis=0)
    assert scalars["cross_game_cosine_centered"] == pytest.approx(
        _brute_mean_cosine(centered, mtg, gwent)
    )
    assert scalars["n_cards"] == 12 and scalars["n_games"] == 2


def test_a_shared_offset_shows_in_raw_cosines_and_offset_share_only(
    tmp_path: Path,
) -> None:
    clean = _two_games(tmp_path / "a")
    shifted = _two_games(tmp_path / "b", offset=40.0)
    with clean, shifted:
        before = _run(clean, tmp_path / "a" / "out")
        after = _run(shifted, tmp_path / "b" / "out")

    assert after["mean_cosine"] > 0.95 > before["mean_cosine"]
    assert after["offset_share"] > 0.95 > before["offset_share"]
    for key in ("mean_cosine", "same_game_cosine", "cross_game_cosine"):
        assert after[f"{key}_centered"] == pytest.approx(before[f"{key}_centered"])
    # Centered, the games separate: same-game above cross-game
    assert after["same_game_cosine_centered"] > after["cross_game_cosine_centered"]


def test_offset_scalars(tmp_path: Path) -> None:
    vectors = np.array([[3.0, 1.0], [3.0, -1.0]])
    table, _ = labeled_table(tmp_path / "t.db", vectors, [None, None])
    with table:
        scalars = _run(table, tmp_path / "out")

    assert scalars["offset_norm"] == pytest.approx(3.0)
    assert scalars["mean_norm"] == pytest.approx(np.sqrt(10.0))
    assert scalars["offset_share"] == pytest.approx(0.9)


def test_on_a_centered_view_raw_equals_centered(tmp_path: Path) -> None:
    table = _two_games(tmp_path, offset=5.0)
    with table:
        scalars = _run(CenteredEmbeddingTable(table), tmp_path / "out")

    assert scalars["offset_share"] == pytest.approx(0.0, abs=1e-9)
    assert scalars["mean_cosine"] == pytest.approx(scalars["mean_cosine_centered"])


def test_one_game_has_no_cross_game_key(tmp_path: Path) -> None:
    table, _ = labeled_table(tmp_path / "t.db", np.eye(3), [None] * 3)
    with table:
        scalars = _run(table, tmp_path / "out")

    assert scalars["same_game_cosine"] == pytest.approx(0.0)
    assert "cross_game_cosine" not in scalars


def test_a_game_with_one_card_has_no_same_game_key(tmp_path: Path) -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    games = [GameId.MTG, GameId.MTG, GameId.GWENT]
    table, _ = labeled_table(tmp_path / "t.db", vectors, [None] * 3, games)
    with table:
        scalars = _run(table, tmp_path / "out")

    assert "same_game_cosine.gwent" not in scalars
    assert scalars["same_game_cosine"] == pytest.approx(0.0)
    assert scalars["cross_game_cosine"] == pytest.approx(np.sqrt(0.5))


def test_a_zero_vector_adds_zero_to_its_pairs(tmp_path: Path) -> None:
    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    table, _ = labeled_table(tmp_path / "t.db", vectors, [None] * 3)
    with table:
        scalars = _run(table, tmp_path / "out")

    # Pairs: (a, b) = 1, (a, zero) = 0, (b, zero) = 0
    assert scalars["mean_cosine"] == pytest.approx(1 / 3)


def test_fewer_than_two_cards_raise(tmp_path: Path) -> None:
    table, _ = labeled_table(tmp_path / "t.db", np.ones((1, 2)), [None])
    with table:
        with pytest.raises(ValueError, match="at least 2"):
            _run(table, tmp_path / "out")
