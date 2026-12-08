"""score_game: every device metric for one game, and the scalar names
they are reported under.

Scalar names follow one grammar, so a config can name one and be checked
before anything runs (game_scalar_names): `deck_auc.<view>` per
DeckAucView, `effective_rank`, `mean_cosine`,
`label.<grouping>.nearest_centroid`, `label.<grouping>.majority`. Across
games, macro_means prefixes each with `mean.`.
"""

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import torch

from src.evaluation.device_scoring.deck_auc import DeckAucView, deck_aucs
from src.evaluation.device_scoring.geometry import (
    effective_rank,
    mean_cosine,
    nearest_centroid,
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

    @property
    def name(self) -> str:
        """ "mean.<scalar>" or "<game>.<scalar>" (scores.csv, manifests).
        Inputs: none. Output: str. Side effects: none. Exceptions: none.

        Example:
            >>> SelectionScalar(None, "deck_auc.all").name
            'mean.deck_auc.all'
        """
        prefix = MEAN_PREFIX if self.game is None else f"{self.game.value}."
        return prefix + self.scalar

    def value_in(
        self,
        by_game: Mapping[GameId, Mapping[str, float]],
        means: Mapping[str, float],
    ) -> float | None:
        """This scalar's value in one round's host scores.

        Inputs: by_game (game -> scalar -> value), means (macro_means').
        Output: the finite value, or None when it is absent.
        Side effects: none. Exceptions: none.

        Example:
            >>> SelectionScalar(None, "deck_auc.all").value_in({}, {"mean.deck_auc.all": 0.7})
            0.7
        """
        if self.game is None:
            value = means.get(self.name)
        else:
            value = by_game.get(self.game, {}).get(self.scalar)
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
    and mean cosine over the population.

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
