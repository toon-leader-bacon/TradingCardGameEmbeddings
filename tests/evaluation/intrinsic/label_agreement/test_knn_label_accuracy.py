from pathlib import Path

import numpy as np
import pytest

from src.evaluation.intrinsic.label_agreement import knn_label_accuracy
from src.evaluation.intrinsic.label_agreement.card_sample import AllCards
from src.evaluation.intrinsic.label_agreement.knn_label_accuracy import (
    KnnLabelAccuracy,
)
from src.schema.game_id import GameId
from tests.evaluation.intrinsic.tables import (
    DictClusterLabels,
    labeled_table,
    separated_clusters,
)

_GWENT = frozenset({GameId.GWENT})


def _at_degrees(*angles: float) -> np.ndarray:
    radians = np.deg2rad(angles)
    return np.stack([np.cos(radians), np.sin(radians)], axis=1)


def _run(table, labels, out: Path, **options) -> dict:
    analysis = KnnLabelAccuracy(labels, AllCards(), seed=0, **options)
    return dict(analysis.run(table, out).scalars)


def test_separated_labels_are_read_off_their_neighbors(tmp_path: Path) -> None:
    vectors, labels = separated_clusters()
    table, card_labels = labeled_table(tmp_path / "t.db", vectors, labels)
    with table:
        scalars = _run(table, card_labels, tmp_path / "out")

    assert scalars["knn_accuracy_k1"] == 1.0
    assert scalars["knn_accuracy_k5"] == 1.0
    assert scalars["knn_accuracy_k10"] == 1.0
    assert scalars["majority_baseline"] == pytest.approx(1 / 3)
    assert scalars["n_queries"] == 60 and scalars["n_references"] == 59
    assert "query_label_coverage" not in scalars


def test_random_labels_score_near_chance(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    vectors = rng.standard_normal((400, 16))
    labels = [str(label) for label in rng.integers(0, 4, size=400)]
    table, card_labels = labeled_table(tmp_path / "t.db", vectors, labels)
    with table:
        scalars = _run(table, card_labels, tmp_path / "out", k_values=(5,))

    assert abs(scalars["knn_accuracy_k5"] - 0.25) < 0.08


def test_a_card_is_never_its_own_neighbor(tmp_path: Path) -> None:
    # Each "a" card's nearest other card is a "b" card, so 1-NN gets every
    # "a" wrong; counting a card as its own neighbor would get them right
    vectors = _at_degrees(0, 90, 5, 95)
    table, card_labels = labeled_table(tmp_path / "t.db", vectors, ["a", "a", "b", "b"])
    with table:
        scalars = _run(table, card_labels, tmp_path / "out", k_values=(1,))

    assert scalars["knn_accuracy_k1"] == 0.0


def test_a_tied_vote_goes_to_the_label_of_the_closest_card(tmp_path: Path) -> None:
    # Cards at 0, 10 ("a") and 25, 180 ("b") degrees, no equal distances.
    # k=2: card 0 sees 10 (a), 25 (b): tie, a is closer -> a, right.
    # Card 10 sees 0 (a), 25 (b): tie -> a, right. Card 25 sees 10 (a),
    # 0 (a) -> a, wrong. Card 180 sees 25 (b), 10 (a): tie, b is closer ->
    # b, right (breaking ties alphabetically would say a).
    vectors = _at_degrees(0, 10, 25, 180)
    table, card_labels = labeled_table(tmp_path / "t.db", vectors, ["a", "a", "b", "b"])
    with table:
        scalars = _run(table, card_labels, tmp_path / "out", k_values=(2,))

    assert scalars["knn_accuracy_k2"] == 0.75


def test_transfer_reads_query_labels_off_other_games_only(tmp_path: Path) -> None:
    # MTG and Gwent cards share the label structure: Gwent queries find
    # their label among MTG references, and never among other Gwent cards
    vectors, labels = separated_clusters(per_label=10, label_count=2)
    both = np.vstack([vectors, vectors + 0.001])
    games = [GameId.MTG] * 20 + [GameId.GWENT] * 20
    table, card_labels = labeled_table(tmp_path / "t.db", both, labels * 2, games)
    with table:
        scalars = _run(
            table, card_labels, tmp_path / "out", k_values=(1, 5), query_games=_GWENT
        )

    assert scalars["knn_accuracy_k1"] == 1.0 and scalars["knn_accuracy_k5"] == 1.0
    assert scalars["n_queries"] == 20 and scalars["n_references"] == 20
    assert scalars["query_label_coverage"] == 1.0


def test_transfer_counts_query_labels_the_references_lack(tmp_path: Path) -> None:
    vectors = _at_degrees(0, 5, 90, 95)
    games = [GameId.MTG, GameId.MTG, GameId.GWENT, GameId.GWENT]
    table, card_labels = labeled_table(
        tmp_path / "t.db", vectors, ["a", "a", "a", "z"], games
    )
    with table:
        scalars = _run(
            table, card_labels, tmp_path / "out", k_values=(1,), query_games=_GWENT
        )

    assert scalars["query_label_coverage"] == 0.5
    assert scalars["knn_accuracy_k1"] == 0.5
    # The references' majority ("a") is right for one query of two
    assert scalars["majority_baseline"] == 0.5


def test_queries_are_scored_in_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vectors, labels = separated_clusters(per_label=7)
    table, card_labels = labeled_table(tmp_path / "t.db", vectors, labels)
    with table:
        whole = _run(table, card_labels, tmp_path / "a")
        monkeypatch.setattr(knn_label_accuracy, "_QUERY_BLOCK_ROWS", 4)
        blocked = _run(table, card_labels, tmp_path / "b")

    assert whole == blocked


def test_a_k_larger_than_the_neighbors_raises(tmp_path: Path) -> None:
    vectors, labels = separated_clusters(per_label=2)
    table, card_labels = labeled_table(tmp_path / "t.db", vectors, labels)
    with table:
        with pytest.raises(ValueError, match="k=10"):
            _run(table, card_labels, tmp_path / "out")

    assert not (tmp_path / "out").exists()


def test_transfer_without_query_cards_raises(tmp_path: Path) -> None:
    vectors, labels = separated_clusters(per_label=5)
    table, card_labels = labeled_table(tmp_path / "t.db", vectors, labels)
    with table:
        with pytest.raises(ValueError, match="no sampled card"):
            _run(table, card_labels, tmp_path / "out", query_games=_GWENT)


@pytest.mark.parametrize("k_values", [(), (0,), (3, 3)])
def test_bad_k_values_raise(k_values: tuple) -> None:
    with pytest.raises(ValueError, match="k_values"):
        KnnLabelAccuracy(DictClusterLabels({}), AllCards(), seed=0, k_values=k_values)


def test_empty_query_games_raise() -> None:
    with pytest.raises(ValueError, match="query_games"):
        KnnLabelAccuracy(
            DictClusterLabels({}), AllCards(), seed=0, query_games=frozenset()
        )
