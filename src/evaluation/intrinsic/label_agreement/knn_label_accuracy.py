"""KnnLabelAccuracy: can a card's label be read off its nearest neighbors?"""

from pathlib import Path
from typing import Sequence

import numpy as np

from src.evaluation.intrinsic.cluster_labels.cluster_labels import ClusterLabels
from src.evaluation.intrinsic.embedding.centered_embedding_table import (
    EmbeddingSource,
)
from src.evaluation.intrinsic.embedding_analysis import (
    AnalysisResult,
    require_fresh_output_dir,
    write_analysis_result,
)
from src.evaluation.intrinsic.label_agreement.card_sample import CardSample
from src.evaluation.intrinsic.label_agreement.labeled_sample import (
    LabeledSample,
    draw_labeled_sample,
)
from src.schema.game_id import GameId

_DEFAULT_K_VALUES = (1, 5, 10)
# Query rows scored per similarity block, bounding memory at
# _QUERY_BLOCK_ROWS x n_references floats
_QUERY_BLOCK_ROWS = 1024


class KnnLabelAccuracy:
    """k-nearest-neighbor label accuracy, by cosine, with no trained head:
    the label-transfer measure a frozen embedding supports directly.

    Two modes:
    - query_games None (leave-one-out): every sampled card is a query, and
      its neighbors are the other sampled cards. E.g. Gwent factions, on a
      corpus of Gwent cards only.
    - query_games set (transfer): the sampled cards of query_games are the
      queries, and the sampled cards of every other game are the only
      neighbors. E.g. rarity tiers of a held-out game read off the
      training games' cards: does a label learned elsewhere carry over?

    Each query's label is the majority among its k nearest neighbors; a
    tie goes to the tied label whose nearest card is closest. Neighbors are
    ranked by cosine (unit vectors), ties by sample order.

    Scalars:
        "knn_accuracy_k<k>" for each k in k_values.
        "majority_baseline": the accuracy of always guessing the most
            common label among the neighbor cards (leave-one-out: the
            sample's largest label share).
        "n_queries", "n_references" (cards neighbors are drawn from),
            "n_cards", "n_labels".
        Transfer mode only: "query_label_coverage", the share of queries
            whose label occurs among the references at all (the others can
            never be right).
    name = "knn_label_accuracy".

    Inputs (constructor): cluster_labels, sample, seed (sampling only),
        k_values (distinct, each >= 1), query_games (None: leave-one-out).
    """

    def __init__(
        self,
        cluster_labels: ClusterLabels,
        sample: CardSample,
        seed: int,
        k_values: Sequence[int] = _DEFAULT_K_VALUES,
        query_games: frozenset[GameId] | None = None,
    ) -> None:
        """Side effects: none.
        Exceptions: ValueError if k_values is empty, repeats a value or has
            one below 1, or query_games is empty (use None instead)."""
        if not k_values or min(k_values) < 1 or len(set(k_values)) != len(k_values):
            raise ValueError(f"k_values must be distinct and >= 1, got {k_values}")
        if query_games is not None and not query_games:
            raise ValueError("query_games is empty; pass None for leave-one-out")
        self.name = "knn_label_accuracy"
        self._cluster_labels = cluster_labels
        self._sample = sample
        self._seed = seed
        self._k_values = tuple(sorted(k_values))
        self._query_games = query_games

    def run(self, table: EmbeddingSource, output_dir: Path) -> AnalysisResult:
        """See EmbeddingAnalysis.run. Writes only scalars.json. Also raises
        ValueError (nothing written) if the largest k exceeds the cards a
        query can draw neighbors from, or (transfer) the sample has no
        query card or no reference card.

        Example:
            >>> KnnLabelAccuracy(rarity, PerLabelCap(500), seed=0,
            ...                  query_games=frozenset({GameId.GWENT})).run(
            ...     table, out / "knn_label_accuracy").scalars["knn_accuracy_k5"]
            0.61
        """
        require_fresh_output_dir(output_dir)
        sample = draw_labeled_sample(
            table, self._cluster_labels, self._sample, self._seed
        )
        is_query = self._query_mask(sample)
        leave_one_out = self._query_games is None
        n_references = len(sample.rows) - (1 if leave_one_out else int(is_query.sum()))
        _require_enough_neighbors(max(self._k_values), n_references)

        # Rank each query's neighbors, then vote at every k
        names, label_index = np.unique(np.array(sample.labels), return_inverse=True)
        unit = sample.unit_vectors()
        queries = np.flatnonzero(is_query)
        # Leave-one-out: every card is also a reference (never its own)
        references = queries if leave_one_out else np.flatnonzero(~is_query)
        neighbors = _ranked_neighbors(
            unit, queries, references, max(self._k_values), leave_one_out
        )
        neighbor_labels = label_index[neighbors]
        query_labels = label_index[queries]

        scalars = sample.size_scalars()
        for k in self._k_values:
            predicted = _vote(neighbor_labels[:, :k], len(names))
            scalars[f"knn_accuracy_k{k}"] = float(np.mean(predicted == query_labels))
        reference_labels = label_index[references]
        majority = np.bincount(reference_labels, minlength=len(names)).argmax()
        scalars["majority_baseline"] = float(np.mean(query_labels == majority))
        scalars["n_queries"] = float(len(queries))
        scalars["n_references"] = float(n_references)
        if not leave_one_out:
            seen = np.isin(query_labels, reference_labels)
            scalars["query_label_coverage"] = float(np.mean(seen))
        return write_analysis_result(output_dir, scalars)

    def _query_mask(self, sample: LabeledSample) -> np.ndarray:
        """Inputs: sample. Output: bool (len(sample.rows),), True for the
        query cards (every card when leave-one-out). Side effects: none.
        Exceptions: ValueError (transfer) if no sampled card is a query or
        every one is."""
        if self._query_games is None:
            return np.ones(len(sample.rows), dtype=bool)
        result = np.array([row.source_game in self._query_games for row in sample.rows])
        names = sorted(game.value for game in self._query_games)
        if not result.any():
            raise ValueError(f"no sampled card is of the query games {names}")
        if result.all():
            raise ValueError(f"every sampled card is of the query games {names}")
        return result


def _require_enough_neighbors(k: int, n_references: int) -> None:
    """Inputs: the largest k, the cards a query draws neighbors from.
    Output: None. Side effects: none. Exceptions: ValueError if k is
    larger."""
    if k > n_references:
        raise ValueError(f"k={k} needs {k} neighbor cards, only {n_references}")


def _ranked_neighbors(
    unit: np.ndarray,
    queries: np.ndarray,
    references: np.ndarray,
    k: int,
    leave_one_out: bool,
) -> np.ndarray:
    """Each query's k nearest references, nearest first.

    Inputs: unit vectors (n, d); queries and references (row indices into
        unit; the same rows when leave_one_out, where a card is never its
        own neighbor); k (<= the references each query can use).
    Output: int (len(queries), k), row indices into unit. Ties in cosine
        keep the lower reference position first (a stable sort).
    Side effects: none. Exceptions: none.
    """
    result = np.empty((len(queries), k), dtype=np.int64)
    reference_vectors = unit[references].astype(np.float64)
    for start in range(0, len(queries), _QUERY_BLOCK_ROWS):
        block = queries[start : start + _QUERY_BLOCK_ROWS]
        similarity = unit[block].astype(np.float64) @ reference_vectors.T
        if leave_one_out:
            # references == queries here, so a query's own column is its row
            similarity[np.arange(len(block)), block] = -np.inf
        order = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
        result[start : start + len(block)] = references[order]
    return result


def _vote(neighbor_labels: np.ndarray, label_count: int) -> np.ndarray:
    """The majority label of each row's neighbors.

    Inputs: neighbor_labels (queries, k) label indices, nearest first;
        label_count. Output: int (queries,). A tie goes to the tied label
        that appears first in the row (its nearest card is closest).
    Side effects: none. Exceptions: none.
    """
    result = np.empty(len(neighbor_labels), dtype=np.int64)
    for index, labels in enumerate(neighbor_labels):
        counts = np.bincount(labels, minlength=label_count)
        tied = counts == counts.max()
        result[index] = labels[tied[labels]][0]
    return result
