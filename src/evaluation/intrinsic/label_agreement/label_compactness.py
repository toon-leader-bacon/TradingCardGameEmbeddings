"""LabelCompactness: how tightly cards group by their known label."""

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import silhouette_score

from src.evaluation.device_scoring.geometry import nearest_centroid
from src.evaluation.intrinsic.label_agreement.card_sample import CardSample
from src.evaluation.intrinsic.embedding_analysis import (
    AnalysisResult,
    require_fresh_output_dir,
    write_analysis_result,
)
from src.evaluation.intrinsic.label_agreement.labeled_sample import draw_labeled_sample
from src.evaluation.intrinsic.embedding.embedding_table import EmbeddingTable
from src.evaluation.intrinsic.cluster_labels.cluster_labels import ClusterLabels


class LabelCompactness:
    """Two views of label grouping, on unit-length vectors (Euclidean
    distance between them ranks pairs like cosine distance).

    Needs at least one label with two or more sampled cards (so a
    PerLabelCap(1) sample is refused): both scores are undefined otherwise.

    Scalars:
        "silhouette": mean silhouette of the labels as clusters (-1..1;
            higher = tighter, better-separated labels), Euclidean on unit
            vectors - not numerically a cosine silhouette. A card whose
            label has only one sampled card scores 0.
        "nearest_centroid_accuracy": the fraction of cards whose nearest
            label centroid is their own label's, each card's own label
            centroid computed without it (leave-one-out, so a card never
            votes for itself). Cards of a label with only one sampled card
            have no such centroid and are left out of this score.
        "majority_baseline": the largest label's share of the scored
            cards - what always guessing that label would get.
        "n_scored_cards": how many cards the two scores above cover.
        "n_cards", "n_labels".
    name = "label_compactness".

    Inputs (constructor): cluster_labels, sample, seed (sampling only).
    """

    def __init__(
        self, cluster_labels: ClusterLabels, sample: CardSample, seed: int
    ) -> None:
        """Side effects: none. Exceptions: none."""
        self.name = "label_compactness"
        self._cluster_labels = cluster_labels
        self._sample = sample
        self._seed = seed

    def run(self, table: EmbeddingTable, output_dir: Path) -> AnalysisResult:
        """See EmbeddingAnalysis.run. Writes only scalars.json. Also raises
        ValueError (nothing written) if no label has two or more sampled
        cards.

        Example:
            >>> LabelCompactness(GameClusterLabels(), PerLabelCap(500), seed=0).run(
            ...     table, out / "label_compactness").scalars["silhouette"]
            0.31
        """
        require_fresh_output_dir(output_dir)
        sample = draw_labeled_sample(
            table, self._cluster_labels, self._sample, self._seed
        )
        vectors = sample.unit_vectors()
        label_array = np.array(sample.labels)
        # Both scores need some label with a second card to compare against
        _require_a_repeated_label(label_array)

        scalars = sample.size_scalars()
        scalars["silhouette"] = _silhouette(vectors, label_array)
        # Leave-one-out nearest centroid, with its chance baseline
        scalars.update(_nearest_centroid_scalars(vectors, label_array))
        return write_analysis_result(output_dir, scalars)


def _silhouette(vectors: np.ndarray, labels: np.ndarray) -> float:
    """Inputs: unit vectors, labels (>= 2 distinct, some label repeated).
    Output: mean silhouette (Euclidean on unit vectors). Side effects:
    none. Exceptions: none expected given those preconditions."""
    return float(silhouette_score(vectors, labels, metric="euclidean"))


def _nearest_centroid_scalars(
    vectors: np.ndarray, labels: np.ndarray
) -> dict[str, float]:
    """Inputs: unit vectors, labels (some label repeated). Output:
    "nearest_centroid_accuracy", "majority_baseline" and
    "n_scored_cards", over the cards whose label has >= 2 cards (at least
    two, by the precondition). Side effects: none. Exceptions: none.

    device_scoring's nearest_centroid (the one definition: each card's own
    label centroid excludes the card) on float64 CPU tensors.
    """
    _, label_index, counts = np.unique(labels, return_inverse=True, return_counts=True)
    accuracy, majority = nearest_centroid(
        torch.from_numpy(np.ascontiguousarray(vectors, dtype=np.float64)),
        torch.from_numpy(label_index.astype(np.int64)),
        len(counts),
        torch.arange(len(labels)),
    )
    return {
        "nearest_centroid_accuracy": float(accuracy),
        "majority_baseline": float(majority),
        "n_scored_cards": float((counts[label_index] >= 2).sum()),
    }


def _require_a_repeated_label(labels: np.ndarray) -> None:
    """Inputs: labels. Output: None. Side effects: none. Exceptions:
    ValueError if every label occurs exactly once (e.g. a PerLabelCap(1)
    sample)."""
    _, counts = np.unique(labels, return_counts=True)
    if counts.max() < 2:
        raise ValueError(
            "label compactness needs a label with at least 2 sampled cards; "
            f"all {len(counts)} labels have one each"
        )
