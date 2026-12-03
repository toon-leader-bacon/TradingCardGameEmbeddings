"""EmbeddingSource, the read side every intrinsic analysis uses, and
CenteredEmbeddingTable, a view of a table with its mean vector subtracted.

Centered cosine: encoders differ in mean cosine (0.53 to 0.99 in
2026-10-11_model_by_diet_r2), because a shared offset points every card
one way. That offset confounds every cosine-based comparison across
encoders (deck AUC, nearest-centroid, cluster agreement). Subtracting the
table's mean vector once, here, gives every analysis the centered variant
without a per-analysis option: run the same analysis on the view.
"""

from typing import Protocol, Sequence

import numpy as np

from src.evaluation.intrinsic.card_row import CardRow

# Rows read per vectors_for call while summing the mean
_MEAN_CHUNK_ROWS = 4096


class EmbeddingSource(Protocol):
    """The read side of an EmbeddingTable: what analyses call. Both
    EmbeddingTable and CenteredEmbeddingTable satisfy it."""

    def rows(self) -> list[CardRow]:
        """Every stored card, sorted by nocab_uuid (see EmbeddingTable.rows)."""
        ...

    def vectors_for(self, rows: Sequence[CardRow]) -> np.ndarray:
        """float32 (len(rows), d), in rows' order; KeyError for an unknown
        card (see EmbeddingTable.vectors_for)."""
        ...


class CenteredEmbeddingTable:
    """source's vectors minus source's mean vector over every stored card.

    Read-only, and it reads source lazily: the mean is computed on first
    use, then every vectors_for is source's minus it. Cosines on the view
    are centered cosines.
    """

    def __init__(self, source: EmbeddingSource) -> None:
        """
        Inputs: source (an open EmbeddingTable, or any EmbeddingSource).
        Output: none (constructor). Side effects: none.
        Exceptions: none.

        Example:
            >>> centered = CenteredEmbeddingTable(table)
            >>> DeckRetrievalAuc(decks).run(centered, out / "deck_auc")
        """
        self._source = source
        self._mean: np.ndarray | None = None

    @property
    def mean(self) -> np.ndarray:
        """The subtracted mean: float32 (d,), over every row of source,
        summed in float64.

        Inputs: none. Output: np.ndarray.
        Side effects: reads source on first use (in chunks), then caches.
        Exceptions: ValueError if source has no cards (no mean to take).
        """
        if self._mean is None:
            self._mean = _mean_vector(self._source)
        return self._mean

    def rows(self) -> list[CardRow]:
        """See EmbeddingSource.rows: source's rows, unchanged."""
        return self._source.rows()

    def vectors_for(self, rows: Sequence[CardRow]) -> np.ndarray:
        """See EmbeddingSource.vectors_for: source's vectors minus mean.

        Example:
            >>> centered.vectors_for(centered.rows()).mean(axis=0)  # ~0
        """
        return (self._source.vectors_for(rows) - self.mean).astype(np.float32)


def _mean_vector(source: EmbeddingSource) -> np.ndarray:
    """Private helper - single caller is CenteredEmbeddingTable.mean.
    Inputs: source. Output: float32 (d,), the mean over every row.
    Side effects: reads source in chunks of _MEAN_CHUNK_ROWS rows.
    Exceptions: ValueError if source has no rows.
    """
    rows = source.rows()
    if not rows:
        raise ValueError("cannot center an empty embedding table")
    total: np.ndarray | None = None
    for start in range(0, len(rows), _MEAN_CHUNK_ROWS):
        chunk = source.vectors_for(rows[start : start + _MEAN_CHUNK_ROWS])
        chunk_sum = chunk.astype(np.float64).sum(axis=0)
        total = chunk_sum if total is None else total + chunk_sum
    assert total is not None  # rows is non-empty
    return (total / len(rows)).astype(np.float32)
