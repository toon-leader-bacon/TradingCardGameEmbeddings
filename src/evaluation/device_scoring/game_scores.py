"""score_game: every device metric for one game, and the scalar names
they are reported under.

Scalar names follow one grammar, so a config can name one and be checked
before anything runs (game_scalar_names): `deck_auc.<view>` per
DeckAucView, `effective_rank`, `mean_cosine`,
`label.<grouping>.nearest_centroid`, `label.<grouping>.majority`. A
round names one game's as `<game>.<scalar>` (game_scalar_name) and the
mean over games as `mean.<scalar>` (macro_means); SelectionScalar parses
both back. scalar_names_of narrows the names to those one scoring set
can give.
"""

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import torch

from src.evaluation.device_scoring.deck_auc import (
    DeckAucView,
    deck_auc_work_bytes,
    deck_aucs,
)
from src.evaluation.device_scoring.geometry import (
    effective_rank,
    effective_rank_work_bytes,
    mean_cosine,
    mean_cosine_work_bytes,
    nearest_centroid,
    nearest_centroid_work_bytes,
)
from src.evaluation.device_scoring.scoring_sets import GameScoringSet
from src.schema.game_id import GameId

MEAN_PREFIX = "mean."
EFFECTIVE_RANK = "effective_rank"
MEAN_COSINE = "mean_cosine"


@dataclass(frozen=True, eq=False)
class GameScores:
    """One game's results, still on the device.

    game: the scored game.
    scalars: scalar name -> 0-d tensor (NaN allowed until host_scalars).
    per_deck: view -> float [g] per-deck AUCs (NaN where the deck has
        nothing to score in that view); empty without decks.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    game: GameId
    scalars: Mapping[str, torch.Tensor]
    per_deck: Mapping[DeckAucView, torch.Tensor]

    def host_scalars(self) -> dict[str, float]:
        """Every scalar as a host float, NaN ones left out; one device read.

        Inputs: none. Output: name -> float.
        Side effects: one host read (waits for the device).
        Exceptions: none.

        Example:
            >>> scores.host_scalars()["deck_auc.all"]
            0.84
        """
        if not self.scalars:
            return {}
        names = list(self.scalars)
        values = torch.stack([self.scalars[name].double() for name in names]).tolist()
        return {
            name: value for name, value in zip(names, values) if not math.isnan(value)
        }


def game_scalar_names(groupings: Iterable[str]) -> frozenset[str]:
    """Every per-game scalar name score_game can report, for these label
    groupings.

    Inputs: groupings (label groupings configured for some game).
    Output: frozenset of names. Side effects: none. Exceptions: none.

    Example:
        >>> "deck_auc.heldout_anchor" in game_scalar_names(["class"])
        True
    """
    result = {deck_auc_name(view) for view in DeckAucView}
    result |= {EFFECTIVE_RANK, MEAN_COSINE}
    for grouping in groupings:
        result |= set(label_scalar_names(grouping))
    return frozenset(result)


def scalar_names_of(scoring_set: GameScoringSet) -> frozenset[str]:
    """The per-game scalar names score_game can give for scoring_set: deck
    AUC only with decks, and only in the views it has rows for
    (HELDOUT_ANCHOR: a member not TRAIN-tier; TRAIN_TIER: a TRAIN-tier
    member; PLAYED: a played row), its own groupings' label names, and
    the geometry. A round may still leave one out (NaN).

    Inputs: scoring_set (any device).
    Output: frozenset of names, a subset of game_scalar_names.
    Side effects: one host read with decks. Exceptions: none.

    Example:
        >>> "deck_auc.played" in scalar_names_of(held_out_game_set)
        False
    """
    result = {EFFECTIVE_RANK, MEAN_COSINE}
    for column in scoring_set.labels:
        result |= set(label_scalar_names(column.grouping))

    # Deck AUC in each view the decks and row roles can fill
    decks = scoring_set.decks
    if decks is not None:
        member_train = scoring_set.rows.train_tier[decks.members]
        held_out_member, train_member, played = torch.stack(
            [
                (~member_train).any(),
                member_train.any(),
                scoring_set.rows.played.any(),
            ]
        ).tolist()
        fillable = {
            DeckAucView.ALL: True,
            DeckAucView.HELDOUT_ANCHOR: held_out_member,
            DeckAucView.TRAIN_TIER: train_member,
            DeckAucView.PLAYED: played,
        }
        result |= {deck_auc_name(view) for view in DeckAucView if fillable[view]}
    return frozenset(result)


def game_scalar_name(game: GameId, scalar: str) -> str:
    """One game's scalar as a round names it.

    Inputs: game, scalar (a per-game name). Output: "<game>.<scalar>".
    Side effects: none. Exceptions: none.

    Example:
        >>> game_scalar_name(GameId.MTG, "effective_rank")
        'mtg.effective_rank'
    """
    return f"{game.value}.{scalar}"


def selectable_scalar_names(groupings: Iterable[str]) -> frozenset[str]:
    """The per-game scalars a run may pick its best checkpoint by: the
    ones where higher is better and that depend on the embeddings (deck
    AUC in every view, each grouping's nearest centroid, effective rank).
    Not the label majority baselines (fixed by the labels) nor mean
    cosine (lower is usually better).

    Inputs: groupings. Output: frozenset of names, a subset of
        game_scalar_names(groupings). Side effects: none. Exceptions: none.

    Example:
        >>> "label.class.majority" in selectable_scalar_names(["class"])
        False
    """
    result = {deck_auc_name(view) for view in DeckAucView} | {EFFECTIVE_RANK}
    result |= {label_scalar_names(grouping)[0] for grouping in groupings}
    return frozenset(result)


@dataclass(frozen=True)
class SelectionScalar:
    """The one scalar a run's best checkpoint is chosen by (higher is
    better), parsed once.

    game: None for the macro mean over games, else one game.
    scalar: a per-game scalar name (selectable_scalar_names).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    game: GameId | None
    scalar: str

    @classmethod
    def parsed(cls, name: str, games: Iterable[GameId]) -> "SelectionScalar":
        """name ("mean.<scalar>" or "<game>.<scalar>", a game of games)
        split into its parts; the scalar is not checked here.

        Inputs: name, games (the ones it may name).
        Output: SelectionScalar. Side effects: none.
        Exceptions: ValueError when the prefix is neither "mean" nor one
            of games, or no scalar follows it.

        Example:
            >>> SelectionScalar.parsed("mtg.effective_rank", {GameId.MTG}).game
            <GameId.MTG: 'mtg'>
        """
        prefix, _, scalar = name.partition(".")
        game = next((g for g in games if g.value == prefix), None)
        if not scalar or (game is None and prefix + "." != MEAN_PREFIX):
            raise ValueError(
                f"{name!r} is neither 'mean.<scalar>' nor '<game>.<scalar>' of "
                f"{sorted(g.value for g in games)}"
            )
        return cls(game, scalar)

    @property
    def name(self) -> str:
        """ "mean.<scalar>" or "<game>.<scalar>", as a round names it.
        Inputs: none. Output: str. Side effects: none. Exceptions: none.

        Example:
            >>> SelectionScalar(None, "deck_auc.all").name
            'mean.deck_auc.all'
        """
        if self.game is None:
            return MEAN_PREFIX + self.scalar
        return game_scalar_name(self.game, self.scalar)

    def value_in(self, scores: Mapping[str, float]) -> float | None:
        """This scalar's finite value in one round's scores.

        Inputs: scores (name -> value, as a round gives them).
        Output: the value, or None when absent or not finite.
        Side effects: none. Exceptions: none.

        Example:
            >>> SelectionScalar(None, "deck_auc.all").value_in({"mean.deck_auc.all": 0.7})
            0.7
        """
        value = scores.get(self.name)
        return value if value is not None and math.isfinite(value) else None


def deck_auc_name(view: DeckAucView) -> str:
    """Inputs: view. Output: "deck_auc.<view>". Side effects: none.
    Exceptions: none.

    Example:
        >>> deck_auc_name(DeckAucView.PLAYED)
        'deck_auc.played'
    """
    return f"deck_auc.{view.value}"


def label_scalar_names(grouping: str) -> tuple[str, str]:
    """Inputs: grouping. Output: (its nearest-centroid name, its majority
    baseline name). Side effects: none. Exceptions: none.

    Example:
        >>> label_scalar_names("class")
        ('label.class.nearest_centroid', 'label.class.majority')
    """
    return (f"label.{grouping}.nearest_centroid", f"label.{grouping}.majority")


def score_game(embeddings: torch.Tensor, scoring_set: GameScoringSet) -> GameScores:
    """Every metric of one game: deck AUC in each view (with decks), each
    label column's nearest centroid and majority baseline, effective rank
    and mean cosine over the population. Embeddings are read only at
    scoring_set.scored_rows: the other rows may hold anything (a new
    metric must keep scored_rows covering what it reads).

    Inputs: embeddings (float [n, D] in the set's row order, any width,
        on the set's device; unit-normalised here, in float32 or the
        embeddings' wider float type), scoring_set.
    Output: GameScores (device tensors).
    Side effects: one device synchronisation (effective_rank's SVD, run
        last); nothing else is read back before host_scalars.
    Exceptions: ValueError if embeddings is not [rows.row_count, D] or not
        on the set's device.

    Example:
        >>> score_game(head(x_canonical), scoring_set).host_scalars()["effective_rank"]
        38.2
    """
    scalars: dict[str, torch.Tensor] = {}
    per_deck: dict[DeckAucView, torch.Tensor] = {}

    # Validate inputs; unit rows once, shared by every metric
    unit = _unit_rows(embeddings, scoring_set)

    # Deck AUC per view: the per-deck values and their mean
    if scoring_set.decks is not None:
        for view in DeckAucView:
            per_deck[view] = deck_aucs(unit, scoring_set.decks, scoring_set.rows, view)
            scalars[deck_auc_name(view)] = _nan_mean(per_deck[view])

    # Each label column over the population's labelled rows
    for column, labelled in zip(scoring_set.labels, scoring_set.labelled_rows):
        accuracy, majority = nearest_centroid(
            unit, column.codes, len(column.names), labelled
        )
        accuracy_name, majority_name = label_scalar_names(column.grouping)
        scalars[accuracy_name] = accuracy
        scalars[majority_name] = majority

    # Label-free geometry over the population
    population = scoring_set.population_rows
    scalars[EFFECTIVE_RANK] = effective_rank(unit, population)
    scalars[MEAN_COSINE] = mean_cosine(unit, population)
    return GameScores(scoring_set.game, scalars, per_deck)


def score_game_work_bytes(
    scoring_set: GameScoringSet, width: int, element_size: int = 4
) -> int:
    """An upper estimate of the device bytes score_game holds at once
    beyond the set and its input embeddings, from shapes only: the unit
    rows ([n, D], kept throughout, with one more [n, D] while they are
    made), the per-deck AUCs, and the largest one metric's work (metrics
    run one after another; each metric's estimate sits beside its code).

    Inputs: scoring_set (any device; only shapes are read), width (D, the
        embeddings' width), element_size (bytes per element of the type
        score_game works in: 4 for float32 embeddings, 8 for float64).
    Output: int (bytes). Side effects: none (no device read).
    Exceptions: none.

    Example:
        >>> score_game_work_bytes(scoring_set, 256) // 2**20
        310
    """
    rows = scoring_set.rows.row_count
    unit = rows * width * element_size
    metrics = [unit + rows * element_size]

    # Deck AUC, one view at a time; the per-deck results kept for every view
    kept = 0
    decks = scoring_set.decks
    if decks is not None:
        widest = decks.padded.shape[1]
        metrics.append(
            deck_auc_work_bytes(rows, decks.member_count, widest, width, element_size)
        )
        kept = len(DeckAucView) * decks.deck_count * element_size

    # Each label column, then the geometry over the population
    for column, labelled in zip(scoring_set.labels, scoring_set.labelled_rows):
        metrics.append(
            nearest_centroid_work_bytes(
                labelled.numel(), len(column.names), width, element_size
            )
        )
    population = scoring_set.population_rows.numel()
    metrics.append(effective_rank_work_bytes(population, width, element_size))
    metrics.append(mean_cosine_work_bytes(population, width, element_size))
    return unit + kept + max(metrics)


def macro_means(scores: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """ "mean.<name>" for every name some game has: the unweighted mean
    over the games that have it.

    Inputs: scores (one host-scalar map per game).
    Output: dict, names sorted. Side effects: none. Exceptions: none.

    Example:
        >>> macro_means([{"deck_auc.all": 0.8}, {"deck_auc.all": 0.6}])
        {'mean.deck_auc.all': 0.7}
    """
    values: dict[str, list[float]] = {}
    for game_scalars in scores:
        for name, value in game_scalars.items():
            values.setdefault(name, []).append(value)
    return {
        MEAN_PREFIX + name: sum(values[name]) / len(values[name])
        for name in sorted(values)
    }


def _unit_rows(embeddings: torch.Tensor, scoring_set: GameScoringSet) -> torch.Tensor:
    """Private helper - single consumer is score_game. Validate, then
    scale each row to unit length (a zero row stays zero).

    Inputs: embeddings, scoring_set. Output: float [n, D], float32 or
        wider. Side effects: none.
    Exceptions: ValueError as score_game.
    """
    rows = scoring_set.rows
    if embeddings.dim() != 2 or embeddings.shape[0] != rows.row_count:
        raise ValueError(
            f"{rows.game.value} embeddings are {tuple(embeddings.shape)}, want "
            f"[{rows.row_count} rows, D]"
        )
    if embeddings.device != rows.negative_pool.device:
        raise ValueError(
            f"{rows.game.value} embeddings are on {embeddings.device}, the scoring set "
            f"on {rows.negative_pool.device}"
        )
    wide = embeddings if embeddings.dtype == torch.float64 else embeddings.float()
    norms = wide.norm(dim=1, keepdim=True)
    return torch.where(norms > 0, wide / torch.clamp(norms, min=1e-30), wide)


def _nan_mean(values: torch.Tensor) -> torch.Tensor:
    """Private helper - single consumer is score_game. Mean of the finite
    entries; NaN when none is.

    Inputs: values (float [g]). Output: 0-d tensor. Side effects: none.
    Exceptions: none.
    """
    finite = torch.isfinite(values)
    count = finite.sum()
    total = torch.where(finite, values, torch.zeros_like(values)).sum()
    return torch.where(
        count > 0,
        total / torch.clamp(count, min=1),
        torch.full_like(total, float("nan")),
    )
