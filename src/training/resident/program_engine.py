"""ProgramEngine: the step program's training steps behind the StepEngine
seam (step_engines.py; plans/archive/step_program.md, build step 4d).

Inline: each step is built when it is taken. The parts' StepComposer
fills it for the trainer's order (DojoOrderComposer: the scheduled
dojo's examples; ReservedShares: a mix over the window's active dojos),
its seeds the runway cursors' training_seeds; the StepFeeder finishes
it and copies it to its device set; the phase's StepProgram trains it over the run's head
banks, which stay in VRAM. One BankAdamW serves every phase (head state
is kept across phases, as the head optimizers are); each phase gets its
own StepProgram (its encoder optimizer and clip). Every dojo with
lessons in a step gets a ledger row; a skipped (non-finite) step is
blamed on its non-finite dojos, or on all of them when none is (a
non-finite gradient norm). Scoring is
ProgramScoring through the open phase's program, between steps only.
"""

import logging
from dataclasses import dataclass
from typing import Any, Collection, Mapping, NamedTuple

import torch

from src.dojos.resident.example_feed import DrafterFeed, FeedWindow
from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.dojos.resident.planned_dojo import DrafterView, PlannedDojo
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.loss_weighting import LossWeighting, baseline_floor_of
from src.training.diet.diet_sampler import diet_sampler_for
from src.training.plan import Phase
from src.training.resident.bank_optimizers import BankAdamW
from src.training.resident.program_probe import probe_program_step
from src.training.resident.program_scoring import ProgramScoring
from src.training.resident.runway import RunwayCounts, StepRequest, training_seeds
from src.training.resident.scoring import SplitScorer
from src.training.resident.step_composers import StepComposer
from src.training.resident.step_engines import LearningRates
from src.training.resident.step_feeder import StepFeeder
from src.training.resident.step_graph import EagerRunner, StepGraph, StepRunner
from src.training.resident.step_spec import StepMode
from src.training.resident.step_ledger import StepLedger
from src.training.resident.step_ranges import StepRange, step_range
from src.training.resident.step_orders import StepOrder
from src.training.resident.step_program import (
    ProgramAssembly,
    ProgramLearning,
    ProgramLoss,
    StepProgram,
    StepTallies,
)
from src.utils.step_planning.step_input import StepInput

logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class ProgramParts:
    """What run assembly builds for a ProgramEngine. model: on the
    device. feeder: over feeds. banks: every dojo's head row, on the
    device. assembly: the batch assembly. feeds, dojos: by dojo name, the
    same names (the views and the scoring cursors); dojos must be the
    trainer's own objects (TrainerParts.dojos), which the StageManager
    moves, so scoring views follow residency. composer: fills each
    TRAIN step (over the same feeds). mode: how each phase's program runs
    TRAIN steps (step_graph.py; graph on a GPU only)."""

    model: ChunkedCardModel
    feeder: StepFeeder
    banks: HeadBanks
    assembly: ProgramAssembly
    feeds: Mapping[str, DrafterFeed[Any, Any]]
    dojos: Mapping[str, PlannedDojo[Any, Any]]
    composer: StepComposer
    mode: StepMode = StepMode.EAGER


class _OpenPhase(NamedTuple):
    """The phase in progress: its program, its index in the plan, and
    the runner its TRAIN steps go through."""

    program: StepProgram
    phase_index: int
    runner: StepRunner


class ProgramEngine:
    """Satisfies StepEngine and ProgramScoring's ProgramGrader: steps built
    by the feeder, trained and scored by the open phase's StepProgram."""

    def __init__(
        self, parts: ProgramParts, loss_weighting: LossWeighting | None, seed: int
    ) -> None:
        """Inputs: parts, loss_weighting (the plan's; None: raw losses),
            seed (the plan's).
        Output: none. Side effects: builds the banks' BankAdamW.
        Exceptions: ValueError when a dojo has no head row in the banks,
            or as ProgramScoring.

        Example:
            >>> engine = ProgramEngine(parts, plan.loss_weighting, plan.seed)
        """
        self._parts = parts
        self._weighting = loss_weighting
        self._seed = seed
        self._rows = _bank_rows(parts.banks, parts.dojos)
        self._bank_optimizer = BankAdamW(parts.banks)
        self._open_phase: _OpenPhase | None = None
        self._taken = 0
        self._scorer = SplitScorer(
            baseline_floor_of(loss_weighting),
            ProgramScoring(parts.feeder, self, parts.feeds, parts.dojos, seed),
        )

    @property
    def mixes(self) -> bool:
        """See StepEngine: the composer's.

        Example:
            >>> engine.mixes
            True
        """
        return self._parts.composer.mixes

    @property
    def depth(self) -> int:
        """See StepEngine: 0 (inline).

        Example:
            >>> engine.depth
            0
        """
        return 0

    @property
    def scorer(self) -> SplitScorer:
        """See StepEngine: ProgramScoring's.

        Example:
            >>> engine.scorer.summed(dojo, Split.VALIDATION, 500, draws)
        """
        return self._scorer

    def open_phase(
        self, phase: Phase, phase_index: int, encoder: torch.optim.Optimizer | None
    ) -> None:
        """See StepEngine: the phase's StepProgram (encoder, the plan's
        weighting with the phase's clip, the run's BankAdamW) and its
        runner by mode (the previous phase's released); the composer gets
        the phase's diet sampler.

        Example:
            >>> engine.open_phase(phase, 0, encoder)
        """
        parts = self._parts
        learning = ProgramLearning(
            encoder,
            ProgramLoss.of(self._weighting, phase.max_grad_norm),
            self._shared_bank_optimizer,
        )
        program = StepProgram(
            parts.model,
            parts.assembly,
            parts.banks,
            parts.feeder.device_set.shape,
            learning,
            parts.feeder.scoring_set.shape,
        )
        parts.composer.open_phase(diet_sampler_for(phase.diet_rule))
        self._release_runner()
        self._open_phase = _OpenPhase(
            program, phase_index, _runner_of(parts.mode, program, parts.feeder)
        )

    def has_head(self, dojo: str) -> bool:
        """See StepEngine: whether the dojo's bank holds trained weights.

        Example:
            >>> engine.has_head("rarity.mtg")
            True
        """
        return not self._row_of(dojo).headless

    def train_heads(self) -> None:
        """See StepEngine: nothing (banks hold no mode-dependent layers:
        their graders are functional over stacked weights).

        Example:
            >>> engine.train_heads()
        """

    def head_state(self) -> Mapping[str, Any]:
        """See StepEngine: {"banks": the head banks' state_dict (every
        dojo's row, constants included), "bank_optimizer": BankAdamW's}.

        Example:
            >>> sorted(engine.head_state())
            ['bank_optimizer', 'banks']
        """
        return {
            "banks": self._parts.banks.state_dict(),
            "bank_optimizer": self._bank_optimizer.state_dict(),
        }

    def load_head_state(self, state: Mapping[str, Any]) -> None:
        """See StepEngine: the head banks' state_dict (strict: the same
        banks and rows) and BankAdamW's, both copied in place.

        Example:
            >>> engine.load_head_state(latest.head_state)
        """
        try:
            self._parts.banks.load_state_dict(state["banks"], strict=True)
        except RuntimeError as error:
            raise ValueError(f"the saved head banks do not fit the run: {error}")
        self._bank_optimizer.load_state_dict(state["bank_optimizer"])

    def request(self, request: StepRequest) -> None:
        """See StepEngine: nothing (each step is built when taken).

        Example:
            >>> engine.request(StepRequest(0, 17, "rarity.mtg", 1))
        """

    def take(
        self, order: StepOrder, step: int, rates: LearningRates, ledger: StepLedger
    ) -> Mapping[str, int]:
        """See StepEngine: the composer's step for order through the
        feeder, the program's run over its lesson dojos, each one's row
        into ledger. A step that adds nothing (nothing fit) is not taken:
        {}, logged at debug; the runway's path raises for an ended TRAIN
        cursor instead, which a training cursor never is.

        Example:
            >>> engine.take(DojoOrder("rarity.mtg"), 17, LearningRates(3e-4, 3e-3), ledger)
            {'rarity.mtg': 512}
        """
        program, phase_index, runner = self._open()
        feeder, composer = self._parts.feeder, self._parts.composer

        # The step, composed and on its way to the device set
        seeds = training_seeds(self._seed, phase_index, step)
        with step_range(StepRange.COMPOSE):
            manifest = feeder.train_step(
                lambda builder: composer.compose(order, builder, seeds),
                (rates.encoder, rates.heads),
            )
        if manifest is None:
            logger.debug("step %d added nothing for %r", step, order)
            return {}
        self._taken += 1
        with step_range(StepRange.LEDGER):
            for added in manifest.adds:
                ledger.record_fill(added.dojo, added.fill)
            for dojo, served in manifest.served.items():
                ledger.record_served(dojo, len(served))

        # Train on it, then count every lesson dojo's row
        lessons = manifest.lesson_dojos()
        runner.run(lessons)
        with step_range(StepRange.LEDGER):
            _record_rows(ledger, lessons, program.tallies())
        return manifest.drawn()

    def score(
        self, inputs: StepInput, generator: torch.Generator, dojos: Collection[str]
    ) -> StepTallies:
        """ProgramGrader: the open phase's program's score.

        Inputs: inputs, generator, dojos. Output: StepTallies.
        Side effects: as StepProgram.score.
        Exceptions: RuntimeError before open_phase.

        Example:
            >>> engine.score(feeder.device_set, draws.device, manifest.lesson_dojos())
        """
        return self._open().program.score(inputs, generator, dojos)

    def clear_gradients(self) -> None:
        """See StepEngine: the model's and the banks' (none before a phase).

        Example:
            >>> engine.clear_gradients()
        """
        if self._open_phase is not None:
            self._open_phase.program.clear_gradients()

    def leave_window(self) -> None:
        """See StepEngine: nothing (no step is drawn ahead).

        Example:
            >>> engine.leave_window()
        """

    def enter_window(self, window: int, views: Mapping[str, DrafterView]) -> None:
        """See StepEngine: the feeder's feeds start over views.

        Example:
            >>> engine.enter_window(3, {"rarity.mtg": dojo.drafter_view()})
        """
        self._parts.feeder.on_window(FeedWindow(window, views))

    def read_counts(self) -> RunwayCounts:
        """See StepEngine: the steps taken since the last read (never
        starved, nothing planned ahead).

        Example:
            >>> engine.read_counts().starved
            0
        """
        result = RunwayCounts(self._taken, 0, 0)
        self._taken = 0
        return result

    def reset_head(self, dojo: str) -> bool:
        """See StepEngine: BankAdamW.reset_head on the dojo's row; False
        for a headless bank.

        Example:
            >>> engine.reset_head("rarity.mtg")
            True
        """
        bank = self._row_of(dojo)
        if bank.headless:
            return False
        self._bank_optimizer.reset_head(bank, dojo)
        return True

    def stop(self) -> None:
        """See StepEngine: no planner thread; the open phase's runner is
        released (a graph's pool goes with the phase's program).

        Example:
            >>> engine.stop()
        """
        self._release_runner()

    def probe_step(self) -> None:
        """The step program's VRAM probe step at the run's shapes, leaving
        the run as it was (program_probe.py); before any phase opens.

        Inputs: none. Output: none.
        Side effects: as probe_program_step.
        Exceptions: RuntimeError once a phase is open (its runner holds
            the device sets); as probe_program_step.

        Example:
            >>> measured_vram(model, planning, room, margin, engine.probe_step)
        """
        if self._open_phase is not None:
            raise RuntimeError("the VRAM probe runs before any phase opens")
        probe_program_step(self._parts, self._bank_optimizer, self._weighting)

    def _release_runner(self) -> None:
        """Release the open phase's runner, if a phase is open.

        Private helper - consumers are open_phase and stop.
        Inputs: none. Output: none. Side effects: as StepRunner.release.
        Exceptions: none.
        """
        if self._open_phase is not None:
            self._open_phase.runner.release()

    def _open(self) -> _OpenPhase:
        """The open phase.

        Private helper - consumers are take and score.
        Inputs: none. Output: _OpenPhase. Side effects: none.
        Exceptions: RuntimeError before open_phase.
        """
        if self._open_phase is None:
            raise RuntimeError("no phase is open (open_phase first)")
        return self._open_phase

    def _row_of(self, dojo: str) -> HeadBank:
        """dojo's bank, for the engine's own dojos only (a bank row of a dojo
        it has no feed for is not trained by it).

        Private helper - consumers are has_head and reset_head.
        Inputs: dojo. Output: HeadBank. Side effects: none.
        Exceptions: KeyError for a dojo outside ProgramParts.dojos.
        """
        if dojo not in self._parts.dojos:
            raise KeyError(f"{dojo!r} is not the engine's")
        return self._rows[dojo]

    def _shared_bank_optimizer(self, banks: HeadBanks) -> BankAdamW:
        """ProgramLearning's bank optimizer factory: the run's one
        BankAdamW, for the run's banks only.

        Private helper - single consumer is open_phase (through
            StepProgram). Inputs: banks. Output: BankAdamW.
        Side effects: none. Exceptions: ValueError for other banks.
        """
        if banks is not self._parts.banks:
            raise ValueError("the run's bank optimizer serves the run's banks only")
        return self._bank_optimizer


def _bank_rows(
    banks: HeadBanks, dojos: Mapping[str, PlannedDojo[Any, Any]]
) -> dict[str, HeadBank]:
    """Each dojo's bank (the one holding its head row).

    Private helper - single caller is ProgramEngine.__init__.
    Inputs: banks, dojos. Output: dojo name -> HeadBank.
    Side effects: none. Exceptions: ValueError for a dojo in no bank.
    """
    result = {dojo: bank for bank in banks for dojo in bank.dojos}
    missing = sorted(set(dojos) - set(result))
    if missing:
        raise ValueError(f"dojos {missing} have no head row in the banks")
    return result


def _record_rows(
    ledger: StepLedger, dojos: Collection[str], tallies: StepTallies
) -> None:
    """Count the step's counted rows of its tallies in one ledger call:
    each one's value and normalized value; failed for the dojos a
    skipped step blames (its non-finite lesson dojos, or all of them
    when none is non-finite).

    Private helper - single caller is ProgramEngine.take.
    Inputs: ledger, dojos (the step's lesson dojos: their host step
        counts; the tallies' counted rows, those with lessons, are
        what the device sums take), tallies.
    Output: none. Side effects: the ledger (a fixed number of device
        ops, no read).
    Exceptions: ValueError for a dojo outside the tallies.
    """
    outside = set(dojos) - set(tallies.dojos)
    if outside:
        raise ValueError(f"dojos {sorted(outside)} are not in the step's tallies")

    # A dojo without lessons tallies finite, so the step's all() is its lesson dojos'
    blamed = tallies.failed & (~tallies.finite | tallies.finite.all())
    # dojos (host step counts) and tallies.counted (device sums) must name
    # the same rows: the lesson dojos are the banks graded with lessons.
    # Checking it would read the device, so it rests on StepProgram.
    ledger.record_steps(
        ledger.row_index(tallies.dojos),
        dojos,
        tallies.values,
        tallies.normalized,
        tallies.counted,
        blamed,
    )


def _runner_of(mode: StepMode, program: StepProgram, feeder: StepFeeder) -> StepRunner:
    """The phase's runner over the feeder's device set: EagerRunner, or a
    StepGraph for graph mode.

    Private helper - single caller is ProgramEngine.open_phase.
    Inputs: mode, program, feeder. Output: StepRunner.
    Side effects: none. Exceptions: as StepGraph (a device set off a GPU).
    """
    if mode is StepMode.GRAPH:
        return StepGraph(program, feeder.device_set)
    return EagerRunner(program, feeder.device_set)
