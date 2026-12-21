"""Round-end validation for the resident trainer: the resident validation
of the training window's dojos, and sweeps of every dojo through the
StageManager's validation windows.

Eval mode, no gradients, VALIDATION only. Every pass scores a slice of
a dojo's fixed VALIDATION order (the resident examples) with its fixed
scoring draws (scoring_draws), as many examples as the slice holds, so
every round scores the same inputs. The resident validation scores each
dojo's fixed subset (StageManager.validation_subset_of: the first
eval_examples_per_dojo examples). A sweep covers the first
examples_per_dojo examples (all when None; config parsing and the
constructor refuse a cap below the subset) as two ranges: the subset,
then the rest. The StageManager cuts a range that does not fit alone and
the cuts' sums add (LossSums);
the subset fits alone (StageManager.check_phase refuses a phase whose
dojos' subsets do not), so it is one cut, scored exactly as the
resident validation scores it. Cuts depend on the VRAM budget, so swept
losses compare across rounds of a run, not across runs with different
budgets. A dojo whose scoring raises is logged and left out.
"""

import logging
from typing import Any, Mapping, NamedTuple

from src.dojos.resident.resident_dojo import ResidentDojo
from src.dojos.resident.stage_tier import ExampleSlice
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.schema.splits import Split
from src.training.recording.reports import SplitLoss
from src.training.resident.scoring import (
    LossSums,
    SplitScorer,
    scoring_draws,
    sum_of,
)
from src.training.resident.stage_manager import StageManager
from src.training.resident.stage_windows import (
    StageWindow,
    TrainingWindow,
    ValidationWindow,
)
from src.training.resident.staging_spec import SweepSpec

logger = logging.getLogger(__name__)


class ValidationSettings(NamedTuple):
    """seed: the run's (the scoring draws'). sweep: when sweeps run and
    their cap. (Each dojo's subset is the StageManager's.)"""

    seed: int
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


class _SweepStops(NamedTuple):
    """Where a dojo's fixed subset and the sweep's cap end in its
    VALIDATION order (each at most its count; sweep >= subset), fixed for
    the run."""

    subset: int
    sweep: int

    def ranges(self) -> tuple[ExampleSlice, ...]:
        """The sweep's ranges: the subset, then the rest of the cap when
        there is any; none for a dojo with no VALIDATION example.

        Inputs: none. Output: tuple of ExampleSlice. Side effects: none.
        Exceptions: none.

        Example:
            >>> _SweepStops(4, 12).ranges()
            (ExampleSlice(start=0, stop=4), ExampleSlice(start=4, stop=12))
        """
        if self.subset == 0:
            return ()
        if self.sweep == self.subset:
            return (ExampleSlice(0, self.subset),)
        return (ExampleSlice(0, self.subset), ExampleSlice(self.subset, self.sweep))


class _ScoredCut(NamedTuple):
    """One cut of a dojo's VALIDATION order a sweep scored, and its sums."""

    cut: ExampleSlice
    sums: LossSums


class RoundValidation:
    """Scores dojos on VALIDATION at round end, moving residency for
    sweeps through the StageManager."""

    def __init__(
        self,
        model: ChunkedCardModel,
        dojos: Mapping[str, ResidentDojo[Any, Any]],
        stage: StageManager,
        scorer: SplitScorer,
        settings: ValidationSettings,
    ) -> None:
        """Inputs: model (on the device), dojos (every built dojo, by
            name, config order), stage (the run's StageManager), scorer
            (the run's), settings.
        Output: none (constructor). Side effects: reads each dojo's
            VALIDATION count and the StageManager's subset.
        Exceptions: ValueError if the sweep's cap ends before a dojo's
            subset (a sweep scores every subset as one range).

        Example:
            >>> validation = RoundValidation(model, dojos, stage, scorer, settings)
        """
        self._stops = {
            name: _sweep_stops_of(name, dojo, stage, settings.sweep)
            for name, dojo in dojos.items()
        }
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
            >>> RoundValidation(..., ValidationSettings(0, SweepSpec(3))).sweep_due(2)
            True
        """
        return (round_index + 1) % self._settings.sweep.every_rounds == 0

    def resident_losses(
        self, phase: str, window: TrainingWindow
    ) -> dict[str, SplitLoss]:
        """Every dojo of window (trained and scored) on its fixed subset,
        in the window already resident.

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
            sums = self._summed(phase, name, self._stops[name].subset)
            if sums is not None:
                result[name] = self._scorer.loss_of(sums)
        return result

    def swept_losses(
        self,
        phase: str,
        dojos: frozenset[str],
        resident: Mapping[str, SplitLoss],
    ) -> SweepLosses:
        """dojos through the StageManager's validation windows: each
        dojo's sweep ranges (_SweepStops.ranges) scored cut by cut, its swept
        loss the sums of the cuts within the sweep's cap, and, for a dojo
        resident does not hold, its subset loss the sums of the cuts
        within its subset. Then the StageManager's training window is
        entered again.

        Inputs: phase (its name), dojos (the phase's diet and the held-out
            dojos), resident (resident_losses' this round).
        Output: SweepLosses.
        Side effects: moves units (enter; each next window staged ahead,
            StageManager.stage_ahead); model and heads to eval mode;
            device reads; logs.
        Exceptions: torch.OutOfMemoryError from a move; ValueError as
            StageManager.sweep_windows.

        Example:
            >>> validation.swept_losses("p", diet | held_out, resident)
        """
        result = SweepLosses({}, {})
        scored: dict[str, list[_ScoredCut]] = {name: [] for name in dojos}
        failed: set[str] = set()
        stage = self._stage
        self._set_eval_modes()

        # Each validation window in turn (the next one staged ahead), its cuts scored
        ranges = {name: self._stops[name].ranges() for name in dojos}
        windows = stage.sweep_windows(ranges)
        for validation_window, after in _with_next(windows, stage.training_window):
            stage.enter(validation_window)
            stage.stage_ahead(after)
            for name in self._in_config_order(validation_window.validated - failed):
                cut = self._cut_of(validation_window, name)
                sums = self._summed(phase, name, cut.length)
                if sums is None:
                    failed.add(name)
                    continue
                scored[name].append(_ScoredCut(cut, sums))

        # Back to training
        stage.enter(stage.training_window)

        # Each dojo's swept loss, and its subset loss when resident lacked it
        for name in self._in_config_order(dojos - failed):
            self._combine_into(name, scored[name], name not in resident, result)
        return result

    def _combine_into(
        self,
        name: str,
        cuts: list[_ScoredCut],
        needs_subset: bool,
        into: SweepLosses,
    ) -> None:
        """name's swept loss (its cuts within the sweep's cap) into
        into.swept and, when needs_subset, its subset loss (its cuts
        within its subset) into into.subset; nothing for no cuts.

        Private helper - single caller is swept_losses.
        Inputs: name, cuts (its scored cuts), needs_subset (resident
            validation did not score it), into (filled in place).
        Output: none. Side effects: fills into. Exceptions: none.
        """
        stops = self._stops[name]
        swept = _sums_within(cuts, stops.sweep)
        if swept is not None:
            into.swept[name] = self._scorer.loss_of(swept)
        if not needs_subset:
            return
        subset = _sums_within(cuts, stops.subset)
        if subset is not None:
            into.subset[name] = self._scorer.loss_of(subset)

    def _cut_of(self, window: ValidationWindow, name: str) -> ExampleSlice:
        """name's cut in a sweep's window: its slice, or every example when
        the window holds it whole.

        Private helper - single caller is swept_losses.
        Inputs: window, name (validated by it). Output: ExampleSlice.
        Side effects: none. Exceptions: none.
        """
        cut = window.slice_of(name)
        if cut is None:
            return ExampleSlice(0, self._dojos[name].example_count(Split.VALIDATION))
        return cut

    def _summed(self, phase: str, name: str, examples: int) -> LossSums | None:
        """Dojo name's resident VALIDATION examples scored, examples of
        them, with its fixed draws; None when it has none (examples 0
        included) or its scoring raised (logged).

        Private helper - consumers are resident_losses and swept_losses.
        Inputs: phase, name, examples (>= 0: the resident slice's length).
        Output: LossSums or None. Side effects: device reads; logs.
        Exceptions: none.
        """
        if examples < 1:
            return None
        draws = scoring_draws(self._settings.seed, name, Split.VALIDATION, self._device)
        try:
            return self._scorer.summed(
                self._dojos[name], Split.VALIDATION, examples, draws
            )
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


def _sums_within(cuts: list[_ScoredCut], stop: int) -> LossSums | None:
    """The sums of the cuts that end at or before stop, or None.

    Private helper - single caller is RoundValidation._combine_into.
    Inputs: cuts, stop. Output: LossSums or None. Side effects: none.
    Exceptions: none.
    """
    return sum_of(scored.sums for scored in cuts if scored.cut.stop <= stop)


def _sweep_stops_of(
    name: str, dojo: ResidentDojo[Any, Any], stage: StageManager, sweep: SweepSpec
) -> _SweepStops:
    """name's subset stop (the StageManager's subset, or every example)
    and sweep stop (sweep.examples_per_dojo, or every example when None,
    at most the count).

    Private helper - single caller is RoundValidation.__init__.
    Inputs: name, dojo, stage, sweep. Output: _SweepStops.
    Side effects: none.
    Exceptions: ValueError if the sweep stop falls before the subset stop.
    """
    count = dojo.example_count(Split.VALIDATION)
    subset = stage.validation_subset_of(name)
    subset_stop = count if subset is None else subset.stop
    cap = sweep.examples_per_dojo
    sweep_stop = count if cap is None else min(cap, count)
    if sweep_stop < subset_stop:
        raise ValueError(
            f"dojo {name!r}: the sweep's examples_per_dojo ({cap}) ends before its "
            f"VALIDATION subset ({subset_stop} examples); a sweep scores the subset"
        )
    return _SweepStops(subset_stop, sweep_stop)


def _with_next(
    windows: tuple[ValidationWindow, ...], last: TrainingWindow
) -> list[tuple[ValidationWindow, StageWindow]]:
    """Each window paired with the one entered after it (last after the
    final one).

    Private helper - single caller is RoundValidation.swept_losses.
    Inputs: windows, last. Output: list of pairs. Side effects: none.
    Exceptions: none.
    """
    following: list[StageWindow] = [*windows[1:], last]
    return list(zip(windows, following))
