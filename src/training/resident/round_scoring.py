"""Round scoring: plug-in scorers of the model as a whole, run on swept
rounds beside the dojo losses (the device scoring suite).

RoundScorer is a Strategy: each declares the scalar names it may give
(dotted, unique across a run's scorers, checked when RoundScoring is
made), the device bytes it holds (counted in the run's fixed part) and
the working bytes a round holds beyond them (from shapes; scorers run
one after another, after a round's training activations are freed, so
the run's activation reserve must cover the largest, not their sum), and
scores the model in eval mode without gradients. RoundScoring
runs a run's scorers in order; a scorer that raises is logged and its
scalars left out of the round, never failing the run.

GameEmbeddingScorer is the built-in suite. Each scored game's set
declares the rows its metrics read (GameScoringSet.scored_rows) as one
CardSegment (no mods, each card alone); only those are embedded
(order_composition.embedded_segment), written into a zero table over
the game's rows, and scored by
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

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    FrontierDepth,
)
from src.dojos.resident.orders import CardSegment, Singletons
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.evaluation.device_scoring.game_scores import (
    MEAN_PREFIX,
    GameScores,
    game_scalar_name,
    macro_means,
    scalar_names_of,
    score_game,
    score_game_work_bytes,
)
from src.evaluation.device_scoring.scoring_sets import GameScoringSet
from src.training.resident.order_composition import (
    BatchEmbedder,
    OrderComposer,
    embedded_segment,
)
from src.utils.chunk_inputs.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.staged_chain import EMPTY_CHAIN

logger = logging.getLogger(__name__)

# Canonical rows embedded per model call (a run passes its step budget)
DEFAULT_EMBED_ROWS = 1024
# Bytes per element of the embeddings scoring works on (embedded_segment
# returns float32)
_FLOAT32_BYTES = 4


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

    def working_bytes(self, width: int) -> int:
        """An upper estimate, from shapes, of the device bytes one call of
        scalars holds at once beyond device_bytes, for a model whose
        embeddings are width wide. Not counted: the model's own no-grad
        forward activations (a training step over as many rows keeps
        more), though while embedding they sit beside the blocks embedded
        so far (at most [s, D] for s rows: about 30 MiB at 30k x 256), a
        little past the training peak when the reserve is sized exactly
        to it.

        Inputs: width (the model's output_dim). Output: int (>= 0).
        Side effects: none. Exceptions: none.
        """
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
        *,
        canonical_depth: FrontierDepth = FIELD_DEPTH,
    ) -> None:
        """Inputs: assembler (the run's, over X); sets (at least one, on
            X's device, no game twice, each over its game's X rows);
            embed_rows (rows per model call, >= 1: the run's step budget,
            so scoring's activations stay within what training uses);
            canonical_depth (the model's: the base depth cards are read
            at).
        Output: none. Side effects: one host read per set with decks
            (its names).
        Exceptions: ValueError for no set, a game twice, a game X lacks,
            a set over another card snapshot or row count than its
            game's X, a set on another device, a set with no scored row,
            or embed_rows < 1.

        Example:
            >>> GameEmbeddingScorer(assembler, [scoring_set.moved_to(device)])
        """
        tables = assembler.tables
        _require_scored_sets(sets, tables, embed_rows)
        self._composer = OrderComposer(assembler)
        self._sets = tuple(sets)
        self._embed_rows = embed_rows
        self._generator = torch.Generator(device=tables.device)

        # Each set's declaration: its scored rows, each card alone,
        # unmodified, at the canonical depth
        canonical = EMPTY_CHAIN.at_depth(canonical_depth)
        self._segments = tuple(
            CardSegment(
                scoring_set.game, scoring_set.scored_rows, canonical, Singletons()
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

    @property
    def scalar_names(self) -> frozenset[str]:
        """See RoundScorer: every game's possible scalars and their means.
        Inputs: none. Output: frozenset. Side effects: none.
        Exceptions: none."""
        return self._names

    @property
    def device_bytes(self) -> int:
        """See RoundScorer: the scoring sets (their scored rows included).
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return self._bytes

    def game_scores(self, model: BatchEmbedder) -> tuple[GameScores, ...]:
        """Each set's GameScores (device tensors, per-deck AUCs included),
        in the sets' order: the scored rows embedded, written into a zero
        table over the game's rows, and scored by score_game. The caller
        sets the model's mode and gradient context.

        Inputs: model (a ChunkedCardModel, or any BatchEmbedder).
        Output: tuple of GameScores, one per set.
        Side effects: device work; one device synchronisation per game
            (score_game's SVD).
        Exceptions: whatever the model or score_game raises.

        Example:
            >>> scorer.game_scores(model)[0].per_deck[DeckAucView.ALL].shape
            torch.Size([1000])
        """
        result: list[GameScores] = []
        for scoring_set, segment in zip(self._sets, self._segments):
            # The embedded rows live only until the table holds them
            table = _scored_table(
                embedded_segment(
                    model, self._composer, segment, self._embed_rows, self._generator
                ),
                scoring_set,
            )
            result.append(score_game(table, scoring_set))
            del table  # freed before the next game embeds (working_bytes)
        return tuple(result)

    def working_bytes(self, width: int) -> int:
        """See RoundScorer: the largest game's peak (games are scored one
        after another, each one's tensors freed before the next).

        Per game, the peak of three phases: embedding (the blocks and
        their join, two [s, D] for s scored rows), the table (the join
        and the [n, D] table), and scoring (the table and score_game's
        work, score_game_work_bytes).

        Inputs: width (D). Output: int (bytes). Side effects: none (shapes
            only). Exceptions: none.

        Example:
            >>> scorer.working_bytes(model.output_dim) // 2**20
            420
        """
        result = 0
        for scoring_set in self._sets:
            scored = scoring_set.scored_rows.numel() * width * _FLOAT32_BYTES
            table = scoring_set.rows.row_count * width * _FLOAT32_BYTES
            work = score_game_work_bytes(scoring_set, width, _FLOAT32_BYTES)
            result = max(result, 2 * scored, scored + table, table + work)
        return result

    def scalars(self, model: BatchEmbedder) -> Mapping[str, float]:
        """See RoundScorer: "<game>.<scalar>" per game, then "mean.<scalar>".

        Inputs: model (a ChunkedCardModel, or any BatchEmbedder).
        Output: dict (NaN scalars left out).
        Side effects: device work; one host read per game.
        Exceptions: whatever the model or score_game raises.

        Example:
            >>> scorer.scalars(model)["mean.deck_auc.all"]
            0.81
        """
        result: dict[str, float] = {}
        per_game: list[dict[str, float]] = []

        # Each game's scalars, named by game
        for scores in self.game_scores(model):
            scalars = scores.host_scalars()
            per_game.append(scalars)
            result.update(
                {
                    game_scalar_name(scores.game, name): value
                    for name, value in scalars.items()
                }
            )

        # Macro means over the games that have each scalar
        result.update(macro_means(per_game))
        return result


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

    def working_bytes(self, width: int) -> int:
        """The largest scorer's working bytes (scorers run one after
        another); 0 without scorers.

        Inputs: width (the model's output_dim). Output: int.
        Side effects: none. Exceptions: none.

        Example:
            >>> RoundScoring([scorer]).working_bytes(model.output_dim)
        """
        return max((scorer.working_bytes(width) for scorer in self._scorers), default=0)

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


def _scored_table(embedded: torch.Tensor, scoring_set: GameScoringSet) -> torch.Tensor:
    """Private helper - single caller is GameEmbeddingScorer.game_scores.
    embedded written at scoring_set's scored rows of a zero
    [row_count, D] table (score_game reads no other row).

    Inputs: embedded (float32 [len(scored_rows), D], in scored-row
        order), scoring_set (its scored_rows and row count).
    Output: float32 [row_count, D] on embedded's device.
    Side effects: none. Exceptions: none.
    """
    row_count = scoring_set.rows.key.row_count
    table = embedded.new_zeros((row_count, embedded.shape[1]))
    return table.index_copy_(0, scoring_set.scored_rows, embedded)


def _require_scored_sets(
    sets: Sequence[GameScoringSet], tables: ChunkTables, embed_rows: int
) -> None:
    """Raise unless the sets fit X (GameEmbeddingScorer's exceptions).

    Private helper - single caller is GameEmbeddingScorer.__init__.
    Inputs: sets, tables (X), embed_rows.
    Output: none. Side effects: none.
    Exceptions: ValueError for embed_rows < 1, no set, a game twice, and
        per set: a game X lacks, another device, another card snapshot or
        row count than its X, or no scored row (a metadata read).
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
        if scoring_set.scored_rows.numel() == 0:
            raise ValueError(f"{game.value}'s scoring set scores no row")
        x_rows = tables.chunks_of(game).card_chunks.shape[0]
        if x_rows != scoring_set.rows.key.row_count:
            raise ValueError(
                f"{game.value}'s scoring set has {scoring_set.rows.key.row_count} rows, "
                f"its X {x_rows}"
            )
