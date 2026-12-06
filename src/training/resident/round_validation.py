"""Round-end validation for the resident trainer: the resident validation
of the training window's dojos, and sweeps of every dojo through the
StageManager's validation windows.

Eval mode, no gradients, VALIDATION only. Every pass uses a dojo's fixed
scoring draws (scoring_draws), so a capped pass scores the same subset
every round. A dojo whose scoring raises is logged and left out.
"""

import logging
from typing import Any, Mapping, NamedTuple

from src.dojos.resident.resident_dojo import ResidentDojo
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.schema.splits import Split
from src.training.recording.reports import SplitLoss
from src.training.resident.scoring import SplitScorer, scoring_draws
from src.training.resident.stage_manager import StageManager
from src.training.resident.stage_windows import TrainingWindow
from src.training.resident.staging_spec import SweepSpec

logger = logging.getLogger(__name__)


class ValidationSettings(NamedTuple):
    """seed: the run's (the scoring draws'). subset_examples: the resident
    validation's cap per dojo (the plan's eval_examples_per_dojo, >= 1).
    sweep: when sweeps run and their cap."""

    seed: int
    subset_examples: int
    sweep: SweepSpec


class SweepLosses(NamedTuple):
    """One sweep's losses.

    swept: every swept dojo's loss at the sweep's cap (the sweep report).
    subset: the fixed-subset loss of each swept dojo the resident
        validation did not score (for the tracker; the trainer decides
        which of them are idle).
    """

    swept: dict[str, SplitLoss]
    subset: dict[str, SplitLoss]


class RoundValidation:
    """Scores dojos on VALIDATION at round end, moving residency for
    sweeps through the StageManager."""

    def __init__(
        self,
        model: ChunkedCardModel,
        dojos: Mapping[str, ResidentDojo[Any]],
        stage: StageManager,
        scorer: SplitScorer,
        settings: ValidationSettings,
    ) -> None:
        """Inputs: model (on the device), dojos (every built dojo, by
            name, config order), stage (the run's StageManager), scorer
            (the run's), settings.
        Output: none (constructor). Side effects: none.
        Exceptions: ValueError if settings.subset_examples < 1.

        Example:
            >>> validation = RoundValidation(model, dojos, stage, scorer, settings)
        """
        if settings.subset_examples < 1:
            raise ValueError(
                f"eval_examples_per_dojo must be >= 1, got {settings.subset_examples}"
            )
        self._model = model
        self._dojos = dojos
        self._stage = stage
        self._scorer = scorer
        self._settings = settings
        self._device = next(model.parameters()).device

    def sweep_due(self, round_index: int) -> bool:
        """Whether the sweep is due after round_index (0-based within the
        phase): every sweep.every_rounds rounds, counted from the first.
        The end-of-phase sweep is the caller's decision.

        Inputs: round_index (>= 0). Output: bool. Side effects: none.
        Exceptions: none.

        Example:
            >>> RoundValidation(..., ValidationSettings(0, 4096, SweepSpec(3))).sweep_due(2)
            True
        """
        return (round_index + 1) % self._settings.sweep.every_rounds == 0

    def resident_losses(
        self, phase: str, window: TrainingWindow
    ) -> dict[str, SplitLoss]:
        """Every dojo of window (trained and scored) on VALIDATION, at most
        subset_examples each, in the window already resident.

        Inputs: phase (its name, for log lines), window (the current,
            entered training window).
        Output: dict by dojo name (a dojo with no VALIDATION examples, or
            whose scoring raised, is absent).
        Side effects: model and heads to eval mode; device reads; logs.
        Exceptions: none (KeyboardInterrupt propagates).

        Example:
            >>> validation.resident_losses("p", window)
            {'decks.mtg': SplitLoss(...)}
        """
        result: dict[str, SplitLoss] = {}
        self._set_eval_modes()

        # Each dojo of the window on its fixed subset
        for name in self._in_config_order(window.dojos):
            split_loss = self._scored(phase, name, self._settings.subset_examples)
            if split_loss is not None:
                result[name] = split_loss
        return result

    def swept_losses(
        self,
        phase: str,
        dojos: frozenset[str],
        resident: Mapping[str, SplitLoss],
    ) -> SweepLosses:
        """dojos through the StageManager's validation windows: each scored
        at the sweep's cap, and a dojo resident does not hold also on its
        fixed subset (one pass when the two caps cover the same examples).
        Then the StageManager's training window is entered again.

        Inputs: phase (its name), dojos (the phase's diet and the held-out
            dojos), resident (resident_losses' this round).
        Output: SweepLosses.
        Side effects: moves units (enter); model and heads to eval mode;
            device reads; logs.
        Exceptions: torch.OutOfMemoryError from a move; ValueError as
            StageManager.sweep_windows.

        Example:
            >>> validation.swept_losses("p", diet | held_out, resident)
        """
        result = SweepLosses({}, {})
        stage = self._stage
        self._set_eval_modes()

        # Each validation window in turn, every dojo in it scored
        for validation_window in stage.sweep_windows(dojos):
            stage.enter(validation_window)
            for name in self._in_config_order(validation_window.validated):
                self._sweep_one(phase, name, name not in resident, result)

        # Back to training
        stage.enter(stage.training_window)
        return result

    def _sweep_one(
        self, phase: str, name: str, needs_subset: bool, into: SweepLosses
    ) -> None:
        """Score dojo name at the sweep's cap into into.swept; when
        needs_subset, its fixed subset into into.subset (the swept loss
        itself when both caps cover the same examples).

        Private helper - single caller is swept_losses.
        Inputs: phase, name, needs_subset (resident validation did not
            score it), into (filled in place).
        Output: none. Side effects: fills into; device reads; logs.
        Exceptions: none.
        """
        sweep_cap = self._sweep_cap(name)
        swept = self._scored(phase, name, sweep_cap)
        if swept is not None:
            into.swept[name] = swept
        if not needs_subset:
            return

        # One pass when both caps cover the same examples (the same draws)
        subset_cap = self._settings.subset_examples
        count = self._dojos[name].example_count(Split.VALIDATION)
        if min(sweep_cap, count) == min(subset_cap, count):
            subset = swept
        else:
            subset = self._scored(phase, name, subset_cap)
        if subset is not None:
            into.subset[name] = subset

    def _sweep_cap(self, name: str) -> int:
        """The sweep's cap for dojo name: sweep.examples_per_dojo, or its
        VALIDATION example count when that is None.

        Private helper - single caller is _sweep_one.
        Inputs: name. Output: int (>= 0). Side effects: none.
        Exceptions: none.
        """
        cap = self._settings.sweep.examples_per_dojo
        if cap is None:
            return self._dojos[name].example_count(Split.VALIDATION)
        return cap

    def _scored(self, phase: str, name: str, cap: int) -> SplitLoss | None:
        """Dojo name on VALIDATION, at most cap examples, with its fixed
        draws; None when it has no examples (cap 0 included) or its
        scoring raised (logged).

        Private helper - consumers are resident_losses and _sweep_one.
        Inputs: phase, name, cap (>= 0). Output: SplitLoss or None.
        Side effects: device reads; logs. Exceptions: none.
        """
        if cap < 1:
            return None
        draws = scoring_draws(self._settings.seed, name, Split.VALIDATION, self._device)
        try:
            return self._scorer.scored(self._dojos[name], Split.VALIDATION, cap, draws)
        except Exception:
            logger.error("[%s] scoring %r failed", phase, name, exc_info=True)
            return None

    def _set_eval_modes(self) -> None:
        """The model and every head to eval mode.

        Private helper - consumers are resident_losses and swept_losses.
        Inputs: none. Output: none. Side effects: module modes.
        Exceptions: none.
        """
        self._model.eval()
        for dojo in self._dojos.values():
            head = dojo.head()
            if head is not None:
                head.eval()

    def _in_config_order(self, names: frozenset[str]) -> list[str]:
        """names in the dojos' config order.

        Private helper - consumers are resident_losses and swept_losses.
        Inputs: names. Output: list. Side effects: none. Exceptions: none.
        """
        return [name for name in self._dojos if name in names]
