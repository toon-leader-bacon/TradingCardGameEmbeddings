from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from src.evaluation.intrinsic.card_row import CardRow
from src.evaluation.intrinsic.embedding import centered_embedding_table
from src.evaluation.intrinsic.embedding.centered_embedding_table import (
    CenteredEmbeddingTable,
)
from src.evaluation.intrinsic.label_agreement.card_sample import AllCards
from src.evaluation.intrinsic.label_agreement.label_compactness import LabelCompactness
from src.schema.game_id import GameId
from tests.evaluation.intrinsic.tables import labeled_table, separated_clusters


def _vectors() -> np.ndarray:
    return np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 8.0]], dtype=np.float32)


def test_the_mean_is_over_every_stored_card(tmp_path: Path) -> None:
    table, _ = labeled_table(tmp_path / "t.db", _vectors(), [None] * 3)
    with table:
        centered = CenteredEmbeddingTable(table)

        assert np.allclose(centered.mean, [3.0, 4.0])


def test_vectors_are_the_stored_ones_minus_the_mean(tmp_path: Path) -> None:
    table, _ = labeled_table(tmp_path / "t.db", _vectors(), [None] * 3)
    with table:
        centered = CenteredEmbeddingTable(table)
        rows = centered.rows()

        result = centered.vectors_for(rows)

        assert rows == table.rows()
        assert result.dtype == np.float32
        assert np.allclose(result, table.vectors_for(rows) - [3.0, 4.0])
        assert np.allclose(result.mean(axis=0), 0.0)


def test_a_subset_is_centered_with_the_whole_table_s_mean(tmp_path: Path) -> None:
    table, _ = labeled_table(tmp_path / "t.db", _vectors(), [None] * 3)
    with table:
        centered = CenteredEmbeddingTable(table)
        first = table.rows()[:1]

        assert np.allclose(
            centered.vectors_for(first), table.vectors_for(first) - [3.0, 4.0]
        )


def test_the_mean_is_summed_across_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(centered_embedding_table, "_MEAN_CHUNK_ROWS", 2)
    table, _ = labeled_table(tmp_path / "t.db", _vectors(), [None] * 3)
    with table:
        assert np.allclose(CenteredEmbeddingTable(table).mean, [3.0, 4.0])


def test_an_empty_table_cannot_be_centered(tmp_path: Path) -> None:
    table, _ = labeled_table(tmp_path / "t.db", np.zeros((0, 2)), [])
    with table:
        with pytest.raises(ValueError, match="empty"):
            CenteredEmbeddingTable(table).mean


def test_an_analysis_on_the_view_ignores_a_shared_offset(tmp_path: Path) -> None:
    # The same clusters, once with every card pushed far along one shared
    # direction: raw cosines differ, centered ones do not
    vectors, labels = separated_clusters()
    offset = vectors + 50.0
    clean_table, clean_labels = labeled_table(tmp_path / "a.db", vectors, labels)
    offset_table, offset_labels = labeled_table(tmp_path / "b.db", offset, labels)
    with clean_table, offset_table:
        clean = LabelCompactness(clean_labels, AllCards(), seed=0).run(
            CenteredEmbeddingTable(clean_table), tmp_path / "clean"
        )
        shifted = LabelCompactness(offset_labels, AllCards(), seed=0).run(
            CenteredEmbeddingTable(offset_table), tmp_path / "shifted"
        )

    assert shifted.scalars["silhouette"] == pytest.approx(
        clean.scalars["silhouette"], abs=1e-4
    )
    assert shifted.scalars["nearest_centroid_accuracy"] == 1.0


def _two_game_table(path: Path):
    # MTG cards around (10, 0), Gwent cards around (0, 10)
    vectors = np.array(
        [[9.0, 1.0], [11.0, -1.0], [1.0, 9.0], [-1.0, 13.0], [0.0, 8.0]],
        dtype=np.float32,
    )
    games = [GameId.MTG, GameId.MTG, GameId.GWENT, GameId.GWENT, GameId.GWENT]
    table, _ = labeled_table(path, vectors, [None] * 5, games)
    return table, vectors, games


def test_per_game_subtracts_each_row_s_own_game_mean(tmp_path: Path) -> None:
    table, _, _ = _two_game_table(tmp_path / "t.db")
    with table:
        centered = CenteredEmbeddingTable(table, per_game=True)
        rows = centered.rows()

        result = centered.vectors_for(rows)

        expected_means = {GameId.MTG: [10.0, 0.0], GameId.GWENT: [0.0, 10.0]}
        for game, mean in expected_means.items():
            assert np.allclose(centered.game_means[game], mean)
            in_game = [
                index for index, row in enumerate(rows) if row.source_game == game
            ]
            assert np.allclose(result[in_game].mean(axis=0), 0.0)
        expected = table.vectors_for(rows) - np.array(
            [expected_means[row.source_game] for row in rows]
        )
        assert np.allclose(result, expected)
        assert result.dtype == np.float32


def test_global_centering_leaves_each_game_s_offset(tmp_path: Path) -> None:
    table, _, _ = _two_game_table(tmp_path / "t.db")
    with table:
        centered = CenteredEmbeddingTable(table)
        rows = centered.rows()
        mtg = [row for row in rows if row.source_game == GameId.MTG]

        assert not centered.per_game
        assert not np.allclose(centered.vectors_for(mtg).mean(axis=0), 0.0)


def test_per_game_refuses_a_row_of_a_game_with_no_cards(tmp_path: Path) -> None:
    table, _, _ = _two_game_table(tmp_path / "t.db")
    with table:
        centered = CenteredEmbeddingTable(table, per_game=True)

        with pytest.raises(ValueError, match="pokemon"):
            centered.vectors_for([CardRow(uuid4(), GameId.POKEMON)])


def test_per_game_handles_no_rows(tmp_path: Path) -> None:
    table, _, _ = _two_game_table(tmp_path / "t.db")
    with table:
        result = CenteredEmbeddingTable(table, per_game=True).vectors_for([])

        assert result.shape == (0, 2)


def test_per_game_lifts_within_game_deck_signal_hidden_by_a_game_offset(
    tmp_path: Path,
) -> None:
    # Within each game, cards sit at +-1 along a game-specific axis, on top of
    # a large game offset: per-game centering leaves only the +-1 split, so
    # same-sign cards become cosine-similar and opposite-sign ones dissimilar
    vectors = np.array(
        [[50.0, 1.0], [50.0, -1.0], [50.0, 1.0], [50.0, -1.0]], dtype=np.float32
    )
    table, _ = labeled_table(tmp_path / "t.db", vectors, [None] * 4)
    with table:
        rows = table.rows()
        centered = CenteredEmbeddingTable(table, per_game=True).vectors_for(rows)
        unit = centered / np.linalg.norm(centered, axis=1, keepdims=True)

        assert np.allclose(np.abs(unit @ unit.T), 1.0)
