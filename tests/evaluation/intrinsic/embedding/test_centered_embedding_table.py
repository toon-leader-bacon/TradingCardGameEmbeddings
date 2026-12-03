from pathlib import Path

import numpy as np
import pytest

from src.evaluation.intrinsic.embedding import centered_embedding_table
from src.evaluation.intrinsic.embedding.centered_embedding_table import (
    CenteredEmbeddingTable,
)
from src.evaluation.intrinsic.label_agreement.card_sample import AllCards
from src.evaluation.intrinsic.label_agreement.label_compactness import LabelCompactness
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
