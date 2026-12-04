"""EmbeddingSource, the read side every intrinsic analysis uses, and
CenteredEmbeddingTable, a view of a table with its mean vector subtracted
(one mean over every card, or one mean per game).

Centered cosine: encoders differ in mean cosine (0.53 to 0.99 in
2026-10-11_model_by_diet_r2), because a shared offset points every card
one way. That offset confounds every cosine-based comparison across
encoders (deck AUC, nearest-centroid, cluster agreement). Subtracting the
table's mean vector once, here, gives every analysis the centered variant
without a per-analysis option: run the same analysis on the view.

Per-game centering: each game also has its own offset from the global
mean. An analysis that compares cards within one game (deck AUC) still
sees that offset after global centering; subtracting each game's own mean
removes it. Across games, per-game centering also removes what tells the
games apart, so the game grouping is meaningless on that view.
"""

from typing import Protocol, Sequence

import numpy as np

from src.evaluation.intrinsic.card_row import CardRow
from src.schema.game_id import GameId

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
    """source's vectors minus source's mean vector: over every stored card,
    or (per_game) over every stored card of the row's own game.

    Read-only, and it reads source lazily: the means are computed on first
    use, then every vectors_for is source's minus them. Cosines on the view
    are centered cosines.
    """

    def __init__(self, source: EmbeddingSource, per_game: bool = False) -> None:
        """
        Inputs: source (an open EmbeddingTable, or any EmbeddingSource);
            per_game (subtract each game's own mean instead of the global
            one).
        Output: none (constructor). Side effects: none.
        Exceptions: none.

        Example:
            >>> centered = CenteredEmbeddingTable(table)
            >>> DeckRetrievalAuc(decks).run(centered, out / "deck_auc")
            >>> by_game = CenteredEmbeddingTable(table, per_game=True)
        """
        self._source = source
        self._per_game = per_game
        self._mean: np.ndarray | None = None
        self._game_means: dict[GameId, np.ndarray] | None = None

    @property
    def per_game(self) -> bool:
        """Whether each game's own mean is subtracted. Inputs: none.
        Output: bool. Side effects: none. Exceptions: none."""
        return self._per_game

    @property
    def mean(self) -> np.ndarray:
        """The global mean: float32 (d,), over every row of source, summed
        in float64. Available in both modes; only subtracted when not
        per_game.

        Inputs: none. Output: np.ndarray.
        Side effects: reads source on first use (in chunks), then caches.
        Exceptions: ValueError if source has no cards (no mean to take).
        """
        if self._mean is None:
            self._mean = _mean_vector(self._source, self._source.rows())
        return self._mean

    @property
    def game_means(self) -> dict[GameId, np.ndarray]:
        """Each stored game's mean: float32 (d,) per game, over that game's
        rows, summed in float64. Available in both modes.

        Inputs: none. Output: a new dict (GameId -> np.ndarray), games in
            first-seen row order.
        Side effects: reads source on first use (in chunks), then caches.
        Exceptions: ValueError if source has no cards.
        """
        if self._game_means is None:
            self._game_means = _game_mean_vectors(self._source)
        return dict(self._game_means)

    def rows(self) -> list[CardRow]:
        """See EmbeddingSource.rows: source's rows, unchanged."""
        return self._source.rows()

    def vectors_for(self, rows: Sequence[CardRow]) -> np.ndarray:
        """See EmbeddingSource.vectors_for: source's vectors minus the
        global mean, or minus each row's own game mean (per_game).

        Exceptions: also ValueError (per_game) for a row whose game has no
            stored card, so no mean.

        Example:
            >>> centered.vectors_for(centered.rows()).mean(axis=0)  # ~0
        """
        if not self._per_game:
            return (self._source.vectors_for(rows) - self.mean).astype(np.float32)
        # Each row's game mean first: an unknown game is named before the read
        row_means = self._row_game_means(rows)
        return (self._source.vectors_for(rows) - row_means).astype(np.float32)

    def _row_game_means(self, rows: Sequence[CardRow]) -> np.ndarray:
        """Inputs: rows. Output: float32 (len(rows), d), each row's game
        mean. Side effects: as game_means. Exceptions: ValueError for a
        game with no stored card."""
        means = self.game_means
        missing = {row.source_game for row in rows} - means.keys()
        if missing:
            names = sorted(game.value for game in missing)
            raise ValueError(f"no stored cards (so no mean) for games {names}")
        if not rows:
            return np.empty((0, len(self.mean)), dtype=np.float32)
        return np.stack([means[row.source_game] for row in rows])


def _mean_vector(source: EmbeddingSource, rows: Sequence[CardRow]) -> np.ndarray:
    """Inputs: source, rows (of source). Output: float32 (d,), the mean of
    rows' vectors, summed in float64.
    Side effects: reads source in chunks of _MEAN_CHUNK_ROWS rows.
    Exceptions: ValueError if rows is empty.
    """
    if not rows:
        raise ValueError("cannot center an empty embedding table")
    total: np.ndarray | None = None
    for start in range(0, len(rows), _MEAN_CHUNK_ROWS):
        chunk = source.vectors_for(rows[start : start + _MEAN_CHUNK_ROWS])
        chunk_sum = chunk.astype(np.float64).sum(axis=0)
        total = chunk_sum if total is None else total + chunk_sum
    assert total is not None  # rows is non-empty
    return (total / len(rows)).astype(np.float32)


def _game_mean_vectors(source: EmbeddingSource) -> dict[GameId, np.ndarray]:
    """Inputs: source. Output: GameId -> float32 (d,) mean of that game's
    rows, games in first-seen row order.
    Side effects: reads source in chunks. Exceptions: ValueError if source
    has no rows."""
    rows = source.rows()
    if not rows:
        raise ValueError("cannot center an empty embedding table")
    by_game: dict[GameId, list[CardRow]] = {}
    for row in rows:
        by_game.setdefault(row.source_game, []).append(row)
    return {
        game: _mean_vector(source, game_rows) for game, game_rows in by_game.items()
    }
