"""EmbeddingGeometry: how much of an embedding is one shared offset, and how
cosines split within and across games, raw and centered."""

from itertools import combinations
from pathlib import Path

import numpy as np

from src.evaluation.intrinsic.embedding.centered_embedding_table import (
    EmbeddingSource,
)
from src.evaluation.intrinsic.embedding_analysis import (
    AnalysisResult,
    require_fresh_output_dir,
    write_analysis_result,
)
from src.evaluation.intrinsic.unit_length import scale_to_unit_length
from src.schema.game_id import GameId


class EmbeddingGeometry:
    """Label-free geometry over every card in the table (no sampling): each
    mean cosine below is exact, from per-game sums of unit vectors, so it
    costs O(cards x width), not O(cards^2).

    The diagnostic behind the "shared offset" finding
    (experiments/TODO.md, 2026-10-10_lr_pilot): frozen ModernBERT features
    sat at mean cosine ~0.98, and once centered showed same-game 0.31
    against cross-game -0.15. A shared offset leaves metric heads alone
    but hides card differences from every cosine-based loss and analysis.

    Each cosine is over pairs of distinct cards. The "centered" variants
    subtract the table's mean over every card first (as
    CenteredEmbeddingTable does); running this analysis on such a view
    makes the raw and centered numbers equal.

    Scalars:
        "mean_norm": mean vector length.
        "offset_norm": length of the mean vector (the shared offset).
        "offset_share": offset_norm^2 / mean squared length, in [0, 1]:
            the share of the vectors' second moment that is the offset
            (E|v|^2 = |mean|^2 + E|v - mean|^2). Near 1: every card is
            mostly the same vector.
        "mean_cosine", "mean_cosine_centered": over all pairs.
        "same_game_cosine", "same_game_cosine_centered": the mean over
            games of each game's within-game mean (games with one card are
            left out; the key too, if every game has one).
        "same_game_cosine.<game>", "same_game_cosine_centered.<game>".
        "cross_game_cosine", "cross_game_cosine_centered": the mean over
            game pairs of each pair's between-game mean (left out with one
            game).
        "n_cards", "n_games".
    name = "embedding_geometry".
    """

    def __init__(self) -> None:
        """Side effects: none. Exceptions: none."""
        self.name = "embedding_geometry"

    def run(self, table: EmbeddingSource, output_dir: Path) -> AnalysisResult:
        """See EmbeddingAnalysis.run. Writes only scalars.json. Raises
        ValueError (nothing written) with fewer than two cards.

        Example:
            >>> EmbeddingGeometry().run(table, out / "embedding_geometry").scalars[
            ...     "offset_share"]
            0.9
        """
        require_fresh_output_dir(output_dir)
        rows = table.rows()
        if len(rows) < 2:
            raise ValueError(f"need at least 2 cards, table has {len(rows)}")
        vectors = table.vectors_for(rows).astype(np.float64)
        games = [row.source_game for row in rows]

        scalars = _offset_scalars(vectors)
        scalars["n_cards"] = float(len(rows))
        scalars["n_games"] = float(len(set(games)))
        scalars.update(_cosine_scalars(vectors, games, suffix=""))
        centered = vectors - vectors.mean(axis=0)
        scalars.update(_cosine_scalars(centered, games, suffix="_centered"))
        return write_analysis_result(output_dir, scalars)


def _offset_scalars(vectors: np.ndarray) -> dict[str, float]:
    """Inputs: vectors (n, d) float64. Output: "mean_norm", "offset_norm",
    "offset_share" (0 for all-zero vectors). Side effects: none.
    Exceptions: none."""
    mean = vectors.mean(axis=0)
    mean_square = float(np.mean(np.sum(vectors**2, axis=1)))
    offset_square = float(mean @ mean)
    return {
        "mean_norm": float(np.mean(np.linalg.norm(vectors, axis=1))),
        "offset_norm": float(np.sqrt(offset_square)),
        "offset_share": offset_square / mean_square if mean_square > 0 else 0.0,
    }


def _cosine_scalars(
    vectors: np.ndarray, games: list[GameId], suffix: str
) -> dict[str, float]:
    """The pairwise mean cosines, from per-game sums of unit vectors.

    Inputs: vectors (n, d), n >= 2; games (one per row); suffix appended
        to each key's base name ("" or "_centered").
    Output: "mean_cosine", "same_game_cosine" (+ ".<game>"),
        "cross_game_cosine" with suffix; see EmbeddingGeometry.
    Side effects: none. Exceptions: none.

    A zero vector stays zero when scaled, so it adds 0 to every pair, and
    its self-product is 0, not 1: the self-term subtracted is sum |u|^2.
    """
    unit = scale_to_unit_length(vectors)
    game_array = np.array([game.value for game in games])
    sums: dict[str, np.ndarray] = {}
    self_products: dict[str, float] = {}
    counts: dict[str, int] = {}
    for game in sorted(set(game_array)):
        members = unit[game_array == game]
        sums[game] = members.sum(axis=0)
        self_products[game] = float(np.sum(members**2))
        counts[game] = len(members)

    result: dict[str, float] = {}
    total = unit.sum(axis=0)
    result[f"mean_cosine{suffix}"] = _mean_within(
        total, sum(self_products.values()), len(unit)
    )

    # Within each game with two or more cards, then their unweighted mean
    within = {
        game: _mean_within(sums[game], self_products[game], counts[game])
        for game in sums
        if counts[game] >= 2
    }
    for game, value in within.items():
        result[f"same_game_cosine{suffix}.{game}"] = value
    if within:
        result[f"same_game_cosine{suffix}"] = float(np.mean(list(within.values())))

    # Between each pair of games, then their unweighted mean
    between = [
        float(sums[first] @ sums[second]) / (counts[first] * counts[second])
        for first, second in combinations(sorted(sums), 2)
    ]
    if between:
        result[f"cross_game_cosine{suffix}"] = float(np.mean(between))
    return result


def _mean_within(unit_sum: np.ndarray, self_product: float, count: int) -> float:
    """Mean of u_i . u_j over ordered pairs i != j of count vectors.
    Inputs: their sum, the sum of their self-products, count (>= 2).
    Output: float. Side effects: none. Exceptions: none."""
    return (float(unit_sum @ unit_sum) - self_product) / (count * (count - 1))
