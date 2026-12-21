"""Tests for RoundValidation's sweeps: each dojo's ranges (subset, then
the rest of the cap), scored cut by cut, the swept and subset losses
from the cuts' added sums, failures left out, and the training window
entered again."""

from typing import Any, Mapping, Sequence

import pytest
from torch import nn

from src.training.resident.scoring import ScoringDraws
from src.dojos.resident.stage_tier import ExampleSlice
from src.schema.splits import Split
from src.training.recording.reports import SplitLoss
from src.training.resident.round_validation import (
    RoundValidation,
    ValidationSettings,
)
from src.training.resident.scoring import LossSums
from src.training.resident.stage_windows import (
    DojoSlice,
    StageWindow,
    TrainingWindow,
    ValidationWindow,
)
from src.training.resident.staging_spec import SweepSpec

COUNT = 12
TRAINING = TrainingWindow(frozenset({"a"}), frozenset())


class _Dojo:
    """A headless dojo of COUNT VALIDATION examples."""

    def example_count(self, split: Split) -> int:
        return COUNT

    def head(self) -> nn.Module | None:
        return None


class _Stage:
    """Cuts every range into pieces of at most piece examples, one cut
    per window; records the windows entered."""

    def __init__(self, subset: int, piece: int) -> None:
        self._subset = subset
        self._piece = piece
        self.entered: list[StageWindow] = []
        self.staged: list[StageWindow] = []

    def validation_subset_of(self, dojo: str) -> ExampleSlice | None:
        return None if self._subset >= COUNT else ExampleSlice(0, self._subset)

    def sweep_windows(
        self, ranges: Mapping[str, Sequence[ExampleSlice]]
    ) -> tuple[ValidationWindow, ...]:
        result: list[ValidationWindow] = []
        for name in sorted(ranges):
            for whole in ranges[name]:
                for start in range(whole.start, whole.stop, self._piece):
                    cut = ExampleSlice(start, min(start + self._piece, whole.stop))
                    named = frozenset({DojoSlice(name, cut)})
                    result.append(ValidationWindow(frozenset({name}), named))
        return tuple(result)

    def enter(self, window: StageWindow) -> None:
        self.entered.append(window)

    def stage_ahead(self, window: StageWindow) -> None:
        self.staged.append(window)

    @property
    def training_window(self) -> TrainingWindow:
        return TRAINING


class _Scorer:
    """Scores the resident cut: each example id's loss is the id itself
    (baseline 1); a dojo in failing raises on any cut past its subset."""

    def __init__(self, stage: _Stage, failing: frozenset[str] = frozenset()) -> None:
        self._stage = stage
        self._failing = failing

    def summed(
        self, dojo: Any, split: Split, max_examples: int, draws: ScoringDraws
    ) -> LossSums | None:
        window = self._stage.entered[-1]
        name = next(iter(window.dojos))
        cut = ExampleSlice(0, COUNT)
        if isinstance(window, ValidationWindow):
            cut = window.slice_of(name) or cut
        elif (subset := self._stage.validation_subset_of(name)) is not None:
            cut = subset
        assert max_examples == cut.length
        if name in self._failing and cut.start > 0:
            raise RuntimeError("scoring failed")
        ids = range(cut.start, cut.stop)
        return LossSums(float(sum(ids)), float(cut.length), cut.length)

    def loss_of(self, sums: LossSums) -> SplitLoss:
        return SplitLoss(sums.loss / sums.examples, sums.baseline / sums.examples)


def _validation(
    subset: int = 4,
    piece: int = 3,
    cap: int | None = None,
    failing: frozenset[str] = frozenset(),
) -> tuple[RoundValidation, _Stage]:
    stage = _Stage(subset, piece)
    dojos: dict[str, Any] = {"a": _Dojo(), "b": _Dojo()}
    validation = RoundValidation(
        nn.Linear(1, 1),  # type: ignore[arg-type]
        dojos,
        stage,  # type: ignore[arg-type]
        _Scorer(stage, failing),  # type: ignore[arg-type]
        ValidationSettings(0, SweepSpec(1, cap)),
    )
    return validation, stage


def _mean_id(stop: int) -> float:
    return (stop - 1) / 2


class TestSweptLosses:
    def test_a_cut_sweep_adds_its_cuts_over_the_cap(self) -> None:
        validation, stage = _validation()

        losses = validation.swept_losses("p", frozenset({"a", "b"}), {})

        assert losses.swept["a"].loss == pytest.approx(_mean_id(COUNT))
        assert losses.subset["a"].loss == pytest.approx(_mean_id(4))
        # Ranges [0, 4) and [4, 12) in cuts of 3: the subset's split at its end
        cuts = [w.slice_of("a") for w in stage.entered if "a" in w.dojos]
        assert cuts[:4] == [
            ExampleSlice(0, 3),
            ExampleSlice(3, 4),
            ExampleSlice(4, 7),
            ExampleSlice(7, 10),
        ]

    def test_the_cap_ends_the_swept_loss(self) -> None:
        validation, _ = _validation(cap=7)
        losses = validation.swept_losses("p", frozenset({"a"}), {})
        assert losses.swept["a"].loss == pytest.approx(_mean_id(7))

    def test_a_dojo_resident_validation_scored_gets_no_subset_loss(self) -> None:
        validation, _ = _validation()
        resident = {"a": SplitLoss(1.0, 1.0)}

        losses = validation.swept_losses("p", frozenset({"a", "b"}), resident)

        assert set(losses.swept) == {"a", "b"}
        assert set(losses.subset) == {"b"}

    def test_a_failing_cut_leaves_the_dojo_out(self) -> None:
        validation, _ = _validation(failing=frozenset({"a"}))

        losses = validation.swept_losses("p", frozenset({"a", "b"}), {})

        assert "a" not in losses.swept and "a" not in losses.subset
        assert "b" in losses.swept

    def test_the_training_window_is_entered_again(self) -> None:
        validation, stage = _validation()
        validation.swept_losses("p", frozenset({"a"}), {})
        assert stage.entered[-1] == TRAINING

    def test_each_window_stages_the_next_ahead(self) -> None:
        validation, stage = _validation()

        validation.swept_losses("p", frozenset({"a"}), {})

        # Each sweep window staged the one entered after it, the last training
        assert stage.staged == stage.entered[1:]

    def test_the_resident_loss_is_the_subset_the_sweep_scores(self) -> None:
        validation, stage = _validation(piece=COUNT)
        stage.enter(TRAINING)

        resident = validation.resident_losses("p", TRAINING)
        swept = validation.swept_losses("p", frozenset({"a"}), {})

        assert resident["a"] == swept.subset["a"]


class TestStops:
    def test_a_cap_before_the_subset_is_refused(self) -> None:
        with pytest.raises(ValueError, match="ends before its VALIDATION subset"):
            _validation(subset=4, cap=3)

    def test_a_whole_subset_and_sweep_are_one_range(self) -> None:
        validation, stage = _validation(subset=COUNT, piece=COUNT)
        losses = validation.swept_losses("p", frozenset({"a"}), {})
        assert losses.swept["a"] == losses.subset["a"]
        assert len([w for w in stage.entered if "a" in w.dojos]) == 2
