"""Round scoring: plug-in scorers of the model as a whole, run on swept
rounds beside the dojo losses (the device scoring suite).

RoundScorer is a Strategy: each declares the scalar names it may give
(dotted, unique across a run's scorers, checked when RoundScoring is
made) and the device bytes it holds (counted in the run's fixed part),
and scores the model in eval mode without gradients. RoundScoring
runs a run's scorers in order; a scorer that raises is logged and its
scalars left out of the round, never failing the run.

GameEmbeddingScorer is the built-in suite: each scored game's canonical
embeddings (every row of X, no mods, each card alone) scored by
evaluation.device_scoring (deck AUC views, label nearest centroid and
majority, effective rank, mean cosine), named "<game>.<scalar>", with
"mean.<scalar>" macro means over the games that have it. It declares
only the names each game's set can give (scalar_names_of), so a
selection naming a scalar no game can give is refused before training.
"""

import logging
from contextlib import contextmanager
from typing import Iterator, Mapping, Protocol, Sequence

import torch

from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.evaluation.device_scoring.game_scores import (
    MEAN_PREFIX,
    game_scalar_name,
    macro_means,
    scalar_names_of,
    score_game,
)
from src.evaluation.device_scoring.scoring_sets import GameScoringSet
from src.utils.chunk_inputs.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_tables import ChunkTables

logger = logging.getLogger(__name__)

# Canonical rows embedded per model call (a run passes its step budget)
DEFAULT_EMBED_ROWS = 1024


class RoundScorer(Protocol):
    """Strategy: one plug-in's scalars of the model."""

    @property
    def scalar_names(self) -> frozenset[str]:
        """Every name scalars may give (a round may give fewer).
        Inputs: none. Output: frozenset. Side effects: none.
        Exceptions: none."""
        ...

    @property
    def device_bytes(self) -> int:
        """The bytes it keeps on the device between rounds.
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        ...

    def scalars(self, model: ChunkedCardModel) -> Mapping[str, float]:
        """The model's scalars (called in eval mode, under no_grad).

        Inputs: model (on the device). Output: name -> finite value, each
            name in scalar_names.
        Side effects: the scorer's (device work). Exceptions: any (logged
            by RoundScoring).
        """
        ...


class GameEmbeddingScorer:
    """Satisfies RoundScorer: the device scoring suite over games."""

    def __init__(
        self,
        assembler: CardAssembler,
        sets: Sequence[GameScoringSet],
        embed_rows: int = DEFAULT_EMBED_ROWS,
    ) -> None:
        """Inputs: assembler (the run's, over X); sets (at least one, on
            X's device, no game twice, each over its game's X rows);
            embed_rows (rows per model call, >= 1: the run's step budget,
            so scoring's activations stay within what training uses).
        Output: none. Side effects: allocates each game's row index on
            the device; one host read per set with decks (its names).
        Exceptions: ValueError for no set, a game twice, a game X lacks,
            a set over another card snapshot or row count than its
            game's X, a set on another device, or embed_rows < 1.

        Example:
            >>> GameEmbeddingScorer(assembler, [scoring_set.moved_to(device)])
        """
        tables = assembler.tables
        _require_scored_sets(sets, tables, embed_rows)
        self._assembler = assembler
        self._sets = tuple(sets)
        self._embed_rows = embed_rows
        self._generator = torch.Generator(device=tables.device)
        self._rows = tuple(
            torch.arange(
                scoring_set.rows.key.row_count, dtype=torch.int64, device=tables.device
            )
            for scoring_set in sets
        )

        # The names each game's set can give, and their means
        per_game = [scalar_names_of(scoring_set) for scoring_set in sets]
        names = {
            game_scalar_name(scoring_set.game, name)
            for scoring_set, own in zip(sets, per_game)
            for name in own
        }
        means = {MEAN_PREFIX + name for own in per_game for name in own}
        self._names = frozenset(names | means)
        self._bytes = sum(scoring_set.byte_count for scoring_set in sets)
        self._bytes += sum(rows.numel() * rows.element_size() for rows in self._rows)

    @property
    def scalar_names(self) -> frozenset[str]:
        """See RoundScorer: every game's possible scalars and their means.
        Inputs: none. Output: frozenset. Side effects: none.
        Exceptions: none."""
        return self._names

    @property
    def device_bytes(self) -> int:
        """See RoundScorer: the scoring sets and row indexes.
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return self._bytes

    def scalars(self, model: ChunkedCardModel) -> Mapping[str, float]:
        """See RoundScorer: "<game>.<scalar>" per game, then "mean.<scalar>".

        Inputs: model. Output: dict (NaN scalars left out).
        Side effects: device work; one host read per game.
        Exceptions: whatever the model or score_game raises.

        Example:
            >>> scorer.scalars(model)["mean.deck_auc.all"]
            0.81
        """
        result: dict[str, float] = {}
        per_game: list[dict[str, float]] = []

        # Each game's canonical embeddings, scored on the device
        for scoring_set, rows in zip(self._sets, self._rows):
            embeddings = self._embedded(model, scoring_set, rows)
            scalars = score_game(embeddings, scoring_set).host_scalars()
            per_game.append(scalars)
            game = scoring_set.game
            result.update(
                {game_scalar_name(game, name): value for name, value in scalars.items()}
            )

        # Macro means over the games that have each scalar
        result.update(macro_means(per_game))
        return result

    def _embedded(
        self, model: ChunkedCardModel, scoring_set: GameScoringSet, rows: torch.Tensor
    ) -> torch.Tensor:
        """rows' canonical embeddings, each card alone, embed_rows at a time.

        Private helper - single caller is scalars.
        Inputs: model, scoring_set (names the game), rows (int64 on X's
            device). Output: float32 [n, D] on the device.
        Side effects: device work. Exceptions: whatever the model raises.
        """
        blocks: list[torch.Tensor] = []
        device = rows.device
        for start in range(0, len(rows), self._embed_rows):
            block = rows[start : start + self._embed_rows]
            batch = self._assembler.assemble(
                scoring_set.game, block, (), self._generator
            )
            blocks.append(
                model(batch, CardGroups.singletons(len(block), device)).float()
            )
        return torch.cat(blocks)


class RoundScoring:
    """A run's scorers, run together (module docstring)."""

    def __init__(self, scorers: Sequence[RoundScorer] = ()) -> None:
        """Inputs: scorers (in order; none: no round scoring).
        Output: none. Side effects: none.
        Exceptions: ValueError when two scorers declare the same name."""
        names: set[str] = set()
        for scorer in scorers:
            shared = names & scorer.scalar_names
            if shared:
                raise ValueError(f"round scorers both give {sorted(shared)[:5]}")
            names |= scorer.scalar_names
        self._scorers = tuple(scorers)
        self._names = frozenset(names)

    @property
    def enabled(self) -> bool:
        """Whether any scorer runs. Inputs: none. Output: bool.
        Side effects: none. Exceptions: none."""
        return bool(self._scorers)

    @property
    def scalar_names(self) -> frozenset[str]:
        """Every name a round may give. Inputs: none. Output: frozenset.
        Side effects: none. Exceptions: none."""
        return self._names

    @property
    def device_bytes(self) -> int:
        """Every scorer's device bytes (the run's fixed part counts them).
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return sum(scorer.device_bytes for scorer in self._scorers)

    def scores(self, model: ChunkedCardModel) -> dict[str, float]:
        """Every scorer's scalars, the model in eval mode under no_grad
        (its mode restored after).

        Inputs: model. Output: name -> value; a failed scorer's names
            absent.
        Side effects: logs a failed scorer; device work.
        Exceptions: none of the scorers' (logged).

        Example:
            >>> RoundScoring([scorer]).scores(model)["mean.effective_rank"]
        """
        result: dict[str, float] = {}

        # Each scorer in turn, eval mode, no gradients
        with _eval_mode(model), torch.no_grad():
            for scorer in self._scorers:
                try:
                    result.update(scorer.scalars(model))
                except Exception:
                    logger.error(
                        "round scorer %s failed", type(scorer).__name__, exc_info=True
                    )
        return result


@contextmanager
def _eval_mode(model: ChunkedCardModel) -> Iterator[None]:
    """model in eval mode for the block, its mode restored after.

    Private helper - single caller is RoundScoring.scores.
    Inputs: model. Output: a context manager. Side effects: toggles the
    mode. Exceptions: none of its own.
    """
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


def _require_scored_sets(
    sets: Sequence[GameScoringSet], tables: ChunkTables, embed_rows: int
) -> None:
    """Raise unless the sets fit X (GameEmbeddingScorer's exceptions).

    Private helper - single caller is GameEmbeddingScorer.__init__.
    Inputs: sets, tables (X), embed_rows.
    Output: none. Side effects: none. Exceptions: ValueError.
    """
    if embed_rows < 1:
        raise ValueError(f"embed_rows must be >= 1, got {embed_rows}")
    if not sets:
        raise ValueError("a game embedding scorer needs a game")
    games = [scoring_set.game for scoring_set in sets]
    if len(set(games)) != len(games):
        raise ValueError(f"a game is scored twice: {sorted(g.value for g in games)}")
    for scoring_set in sets:
        game = scoring_set.game
        if game not in tables.games:
            raise ValueError(f"{game.value} is scored but not in the run's X")
        if scoring_set.population.device != tables.device:
            raise ValueError(f"{game.value}'s scoring set is not on X's device")
        if (
            scoring_set.rows.key.snapshot_stamp
            != tables.games[game].stamp.card_snapshot
        ):
            raise ValueError(
                f"{game.value}'s scoring set is over another card snapshot than its X"
            )
        x_rows = tables.chunks_of(game).card_chunks.shape[0]
        if x_rows != scoring_set.rows.key.row_count:
            raise ValueError(
                f"{game.value}'s scoring set has {scoring_set.rows.key.row_count} rows, "
                f"its X {x_rows}"
            )
