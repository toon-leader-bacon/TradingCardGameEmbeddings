"""Tests for OptionNoveltyScorer: fixed baselines, named per dojo."""

from typing import Any, Mapping

import numpy as np
import pytest

from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.metric.option_novelty import OptionNovelty
from src.schema.game_id import GameId
from src.schema.holdout import CardTier
from src.schema.splits import Split
from src.training.resident.novelty_scoring import (
    OptionNoveltyScorer,
    option_novelty_scorer_of,
)

BASELINE = OptionNovelty(4, 1.0, 0.69, 0.5)
# The stub snapshot ignores the holdout
HOLDOUT: Any = None


class _StubMetric(MetricDojo):
    """A metric dojo whose VALIDATION baseline is given; records the masks."""

    def __init__(self, baseline: OptionNovelty | None) -> None:  # no super: a stub
        self._baseline = baseline
        self.seen: Mapping[GameId, np.ndarray] | None = None

    def option_novelty(
        self, split: Split, novel_rows: Mapping[GameId, np.ndarray]
    ) -> OptionNovelty | None:
        assert split is Split.VALIDATION
        self.seen = novel_rows
        return self._baseline


class _Snapshot:
    """A card snapshot whose tier mask records the tiers asked for."""

    def __init__(self) -> None:
        self.tiers: frozenset[CardTier] | None = None

    def tier_mask(self, holdout: Any, tiers: frozenset[CardTier]) -> np.ndarray:
        self.tiers = tiers
        return np.array([False, True])


def _snapshots(snapshot: _Snapshot) -> Any:
    """snapshot as the run's only card snapshot (a stub: typed Any)."""
    return {GameId.MTG: snapshot}


def test_three_fixed_scalars_per_dojo() -> None:
    scorer = OptionNoveltyScorer({"picks": BASELINE})

    assert scorer.scalar_names == {
        "novelty.picks.loss",
        "novelty.picks.accuracy",
        "novelty.picks.share",
    }
    assert scorer.scalars(None) == {  # type: ignore[arg-type]  # the model is unused
        "novelty.picks.loss": 0.69,
        "novelty.picks.accuracy": 0.5,
        "novelty.picks.share": 1.0,
    }
    assert scorer.device_bytes == 0
    assert scorer.working_bytes(64) == 0


def test_no_baseline_is_refused() -> None:
    with pytest.raises(ValueError, match="needs a baseline"):
        OptionNoveltyScorer({})


def test_the_scorer_holds_metric_dojos_with_a_baseline() -> None:
    snapshot = _Snapshot()
    with_baseline = _StubMetric(BASELINE)
    dojos: dict[str, Any] = {
        "picks": with_baseline,
        "no_options": _StubMetric(None),
        "contrastive": object(),
    }

    scorer = option_novelty_scorer_of(dojos, _snapshots(snapshot), HOLDOUT)

    assert scorer is not None
    assert scorer.scalar_names == {
        "novelty.picks.loss",
        "novelty.picks.accuracy",
        "novelty.picks.share",
    }
    assert snapshot.tiers == {CardTier.VALIDATION, CardTier.TEST}
    assert with_baseline.seen is not None and list(with_baseline.seen) == [GameId.MTG]


def test_no_baseline_or_no_metric_dojo_gives_none() -> None:
    snapshot = _Snapshot()
    no_metric: dict[str, Any] = {"contrastive": object()}
    assert option_novelty_scorer_of(no_metric, _snapshots(snapshot), HOLDOUT) is None
    # No metric dojo: the masks are never built
    assert snapshot.tiers is None
    no_baseline: dict[str, Any] = {"metric": _StubMetric(None)}
    assert option_novelty_scorer_of(no_baseline, _snapshots(snapshot), HOLDOUT) is None
