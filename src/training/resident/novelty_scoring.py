"""OptionNoveltyScorer: the option choice novelty baseline
(dojos/resident/metric/option_novelty.py) of every option-pick metric
dojo, reported each swept round beside the dojos' losses.

Data only: the baselines are computed once, at assembly, over each
dojo's VALIDATION examples, and the same values are given every round
(so they sit beside the losses in every round's scores). Named
"novelty.<dojo>.<loss|accuracy|share>"; no such name is selectable. The
loss matches the dojo's swept loss in expectation when share is 1 (a
pick split by its answer card), exactly when the sweep scores the whole
VALIDATION split; below 1 it covers only the examples whose answer is
novel.
"""

from typing import Any, Mapping

import numpy as np

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.metric.option_novelty import OptionNovelty
from src.dojos.resident.resident_dojo import ResidentDojo
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.schema.game_id import GameId
from src.schema.holdout import CardTier, HoldoutSpec
from src.schema.splits import Split

# Every scalar name's prefix
NOVELTY_PREFIX = "novelty."
# The tiers whose cards are novel to a model (never trained on)
_NOVEL_TIERS = frozenset({CardTier.VALIDATION, CardTier.TEST})


class OptionNoveltyScorer:
    """Satisfies RoundScorer: fixed baselines by dojo."""

    def __init__(self, baselines: Mapping[str, OptionNovelty]) -> None:
        """Inputs: baselines (dojo name -> its VALIDATION baseline; at
            least one). Output: none. Side effects: none.
        Exceptions: ValueError for no baseline.

        Example:
            >>> OptionNoveltyScorer({"mtg.held_out_card": novelty})
        """
        if not baselines:
            raise ValueError("an option novelty scorer needs a baseline")
        self._scalars: dict[str, float] = {}
        for dojo, baseline in baselines.items():
            prefix = f"{NOVELTY_PREFIX}{dojo}."
            self._scalars[prefix + "loss"] = baseline.loss
            self._scalars[prefix + "accuracy"] = baseline.accuracy
            self._scalars[prefix + "share"] = baseline.share

    @property
    def scalar_names(self) -> frozenset[str]:
        """See RoundScorer: three names per dojo.
        Inputs: none. Output: frozenset. Side effects: none.
        Exceptions: none."""
        return frozenset(self._scalars)

    @property
    def device_bytes(self) -> int:
        """See RoundScorer: none. Inputs: none. Output: 0.
        Side effects: none. Exceptions: none."""
        return 0

    def working_bytes(self, width: int) -> int:
        """See RoundScorer: none (no device work). Inputs: width (unused).
        Output: 0. Side effects: none. Exceptions: none."""
        return 0

    def scalars(self, model: ChunkedCardModel) -> Mapping[str, float]:
        """See RoundScorer: the fixed baselines (model unused).

        Inputs: model. Output: name -> value. Side effects: none.
        Exceptions: none.

        Example:
            >>> scorer.scalars(model)["novelty.mtg.held_out_card.loss"]
            1.79
        """
        return dict(self._scalars)


def option_novelty_scorer_of(
    dojos: Mapping[str, ResidentDojo[Any, Any]],
    card_snapshots: Mapping[GameId, CardSnapshot],
    holdout: HoldoutSpec,
) -> OptionNoveltyScorer | None:
    """The scorer over every metric dojo picking among options whose
    VALIDATION examples have a baseline; None when no dojo has one.

    Inputs: dojos (the run's, by name); card_snapshots (every run game's:
        the tiers of its rows); holdout (the run's).
    Output: OptionNoveltyScorer or None.
    Side effects: reads each metric dojo's VALIDATION example table
        (host); builds the novel row masks only when a metric dojo exists.
    Exceptions: as option_novelty_of.

    Example:
        >>> option_novelty_scorer_of(dojos, run_tables.card_snapshots, holdout)
    """
    baselines: dict[str, OptionNovelty] = {}
    metric_dojos = {
        name: dojo for name, dojo in dojos.items() if isinstance(dojo, MetricDojo)
    }
    if not metric_dojos:
        return None
    novel_rows = _novel_row_masks(card_snapshots, holdout)

    # Each option-pick metric dojo's baseline, where it covers an example
    for name, dojo in metric_dojos.items():
        baseline = dojo.option_novelty(Split.VALIDATION, novel_rows)
        if baseline is not None:
            baselines[name] = baseline
    return OptionNoveltyScorer(baselines) if baselines else None


def _novel_row_masks(
    card_snapshots: Mapping[GameId, CardSnapshot], holdout: HoldoutSpec
) -> dict[GameId, np.ndarray]:
    """Per game, bool over its card rows: VALIDATION or TEST tier (the
    Unknown row never: tier_mask's rule).

    Private helper - single caller is option_novelty_scorer_of.
    Inputs: card_snapshots, holdout. Output: dict. Side effects: none.
    Exceptions: none.
    """
    return {
        game: snapshot.tier_mask(holdout, _NOVEL_TIERS)
        for game, snapshot in card_snapshots.items()
    }
