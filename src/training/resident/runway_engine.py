"""RunwayEngine: today's training steps behind the StepEngine seam
(step_engines.py).

Every dojo trains through the runway and is scored through the planner
(PlanningParts). The runway is threaded (planner_runway steps planned
ahead) or, at planner_runway 0, inline; each taken step's bay is copied
to a device set (step_copies.py) and run by TrainingStep over the dojo's
own head and its optimizer (HeadOptimizers). Scoring has its own bay
(PlannedScoring) and shares the task stager. To be deleted with the
runway once the step program has earned the user's confidence.
"""

from typing import Any, Mapping, NamedTuple

import torch

from src.dojos.resident.planned_dojo import DrafterView
from src.dojos.resident.resident_dojo import ResidentDojo
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.loss_weighting import LossWeighting, baseline_floor_of
from src.training.plan import Phase
from src.training.resident.dojo_planning import PlannedRunner, PlanningParts
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.inline_runway import InlineRunway
from src.training.resident.resident_step import (
    PlannedTraining,
    StepOptimizers,
    TrainingStep,
    clear_gradients,
)
from src.training.resident.runway import Runway, RunwayCounts, StepRequest
from src.training.resident.scoring import PlannedScoring, SplitScorer
from src.training.resident.step_copies import (
    SIDE_COPY_SETS,
    bays_pinned_for,
    step_copies_for,
)
from src.training.resident.step_engines import LearningRates
from src.training.resident.step_ledger import StepLedger
from src.training.resident.step_orders import StepOrder, as_dojo_order
from src.training.resident.threaded_runway import ThreadedRunway
from src.utils.task_staging import task_staging_for


class _OpenPhase(NamedTuple):
    """The phase in progress and its optimizers."""

    phase: Phase
    optimizers: StepOptimizers


class RunwayEngine:
    """Satisfies StepEngine: the runway plans each dojo step, TrainingStep
    trains it over the dojo's own head."""

    def __init__(
        self,
        model: ChunkedCardModel,
        dojos: Mapping[str, ResidentDojo[Any, Any]],
        planning: PlanningParts,
        heads: HeadOptimizers,
        loss_weighting: LossWeighting | None,
        seed: int,
        planner_runway: int,
    ) -> None:
        """Inputs: model (on the device), dojos (every built dojo, by
            name), planning (their planner parts), heads (their heads'
            optimizers), loss_weighting (the plan's; None: raw losses),
            seed (the plan's), planner_runway (>= 0: steps planned ahead;
            0 plans inline).
        Output: none. Side effects: seeds the training generator from
            seed; builds the runway (a planner thread when threaded), the
            task stager and the copies' device sets.
        Exceptions: as InlineRunway and ThreadedRunway.

        Example:
            >>> engine = RunwayEngine(model, dojos, planning, heads, None, 0, 2)
        """
        device = next(model.parameters()).device
        self._dojos = dojos
        self._heads = heads
        self._depth = planner_runway
        self._open_phase: _OpenPhase | None = None

        # One task stager for training and scoring: a slot per step set,
        # plus the one being written
        staging = task_staging_for(
            device, planning.limits.max_cards, SIDE_COPY_SETS + 1
        )
        runner = PlannedRunner(model, planning.assembler, staging)
        self._runway = _runway_of(planning, dojos, planner_runway, seed, device)
        copies = step_copies_for(planning.limits, planning.vector_mods, device)
        training = PlannedTraining(self._runway, copies, runner)
        self._step = TrainingStep(
            loss_weighting, _training_generator(seed, device), training
        )
        self._scorer = SplitScorer(
            baseline_floor_of(loss_weighting),
            PlannedScoring(planning, dojos, runner, seed),
        )

    @property
    def mixes(self) -> bool:
        """See StepEngine: False (one dojo a step).

        Example:
            >>> engine.mixes
            False
        """
        return False

    @property
    def depth(self) -> int:
        """See StepEngine: planner_runway.

        Example:
            >>> engine.depth
            2
        """
        return self._depth

    @property
    def scorer(self) -> SplitScorer:
        """See StepEngine: PlannedScoring's.

        Example:
            >>> engine.scorer.summed(dojo, Split.VALIDATION, 500, draws)
        """
        return self._scorer

    def open_phase(
        self, phase: Phase, phase_index: int, encoder: torch.optim.Optimizer | None
    ) -> None:
        """See StepEngine: the phase's StepOptimizers (encoder and the
        run's head optimizers).

        Example:
            >>> engine.open_phase(phase, 0, encoder)
        """
        self._open_phase = _OpenPhase(phase, StepOptimizers(encoder, self._heads))

    def has_head(self, dojo: str) -> bool:
        """See StepEngine: whether the dojo has its own head.

        Example:
            >>> engine.has_head("rarity.mtg")
            True
        """
        return self._dojos[dojo].head() is not None

    def train_heads(self) -> None:
        """See StepEngine: every dojo head in train mode.

        Example:
            >>> engine.train_heads()
        """
        for dojo in self._dojos.values():
            head = dojo.head()
            if head is not None:
                head.train()

    def head_state(self) -> Mapping[str, Any]:
        """See StepEngine: {"heads": each dojo head's state_dict (headless
        dojos absent), "head_optimizers": their optimizers' state}.

        Example:
            >>> sorted(engine.head_state())
            ['head_optimizers', 'heads']
        """
        heads = {
            name: head.state_dict()
            for name, dojo in self._dojos.items()
            if (head := dojo.head()) is not None
        }
        return {"heads": heads, "head_optimizers": self._heads.state_dict()}

    def request(self, request: StepRequest) -> None:
        """See StepEngine: the runway's queue.

        Example:
            >>> engine.request(StepRequest(0, 17, "rarity.mtg", 1))
        """
        self._runway.request(request)

    def take(
        self, order: StepOrder, step: int, rates: LearningRates, ledger: StepLedger
    ) -> Mapping[str, int]:
        """See StepEngine: the rates set on the optimizers, then
        TrainingStep.take of the runway's step of the order's dojo.

        Example:
            >>> engine.take(DojoOrder("decks.mtg"), 17, LearningRates(3e-4, 3e-3), ledger)
            {'decks.mtg': 1024}
        """
        dojo = as_dojo_order(order).dojo
        phase, optimizers = self._open()
        if optimizers.encoder is not None:
            for group in optimizers.encoder.param_groups:
                group["lr"] = rates.encoder
        optimizers.heads.set_learning_rate(rates.heads)
        examples = self._step.take(
            self._dojos[dojo], optimizers, phase.max_grad_norm, ledger, step
        )
        return {dojo: examples}

    def clear_gradients(self) -> None:
        """See StepEngine: the phase's optimizers' gradients (none before
        a phase).

        Example:
            >>> engine.clear_gradients()
        """
        if self._open_phase is not None:
            phase, optimizers = self._open_phase
            clear_gradients(optimizers, phase.dojo_names)

    def leave_window(self) -> None:
        """See StepEngine: the runway's pending requests cancelled.

        Example:
            >>> engine.leave_window()
        """
        self._runway.cancel_pending()

    def load_head_state(self, state: Mapping[str, Any]) -> None:
        """See StepEngine: not supported (resume is built for the program
        engine; the dojo heads' optimizer state follows units between
        tiers).

        Example:
            >>> engine.load_head_state(latest.head_state)
            Traceback (most recent call last):
            ValueError: ...
        """
        raise ValueError("resume needs run.engine: program")

    def enter_window(self, window: int, views: Mapping[str, DrafterView]) -> None:
        """See StepEngine: the runway's cursors over views.

        Example:
            >>> engine.enter_window(3, {"rarity.mtg": dojo.drafter_view()})
        """
        self._runway.send_views(views, window)

    def read_counts(self) -> RunwayCounts:
        """See StepEngine: the runway's.

        Example:
            >>> engine.read_counts().starved
            0
        """
        return self._runway.read_counts()

    def reset_head(self, dojo: str) -> bool:
        """See StepEngine: the dojo's head reset and its optimizer renewed.

        Example:
            >>> engine.reset_head("rarity.mtg")
            True
        """
        target = self._dojos[dojo]
        head = target.head()
        if head is None:
            return False
        target.reset_head()
        self._heads.renew(dojo, head)
        return True

    def stop(self) -> None:
        """See StepEngine: the runway stopped.

        Example:
            >>> engine.stop()
        """
        self._runway.stop()

    def _open(self) -> _OpenPhase:
        """The open phase and its optimizers.

        Private helper - single consumer is take.
        Inputs: none. Output: _OpenPhase. Side effects: none.
        Exceptions: RuntimeError before open_phase.
        """
        if self._open_phase is None:
            raise RuntimeError("no phase is open (open_phase first)")
        return self._open_phase


def _runway_of(
    planning: PlanningParts,
    dojos: Mapping[str, ResidentDojo[Any, Any]],
    planner_runway: int,
    seed: int,
    device: torch.device,
) -> Runway:
    """The run's runway: inline at planner_runway 0, else threaded with
    that depth; its bays pinned on a GPU (non-blocking copies).

    Private helper - single caller is RunwayEngine.__init__.
    Inputs: planning, dojos, planner_runway (>= 0), seed, device.
    Output: Runway. Side effects: builds the dojos' drafters and bays.
    Exceptions: as InlineRunway and ThreadedRunway.
    """
    pinned = bays_pinned_for(device)
    if planner_runway == 0:
        return InlineRunway(planning, dojos, seed, pinned)
    return ThreadedRunway(planning, dojos, seed, planner_runway, pinned)


def _training_generator(seed: int, device: torch.device) -> torch.Generator:
    """The run's training steps' device generator (the vector edits' value
    draws), seeded from seed. Host draws are the cursors' own.

    Private helper - single caller is RunwayEngine.__init__.
    Inputs: seed, device. Output: torch.Generator on device.
    Side effects: none. Exceptions: none.
    """
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator
