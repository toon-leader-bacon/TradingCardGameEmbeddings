"""Round-end scoring of resident dojos: deterministic draws and one
split's example-weighted loss, as sums that add across passes (a sweep
scores a dojo slice by slice).

Every round scores the same inputs: a dojo's scoring draws come from
(run seed, dojo name, split) through a stable hash, not Python's hash,
which is salted per process. A planned dojo (planned_dojo.py) is scored
through the step planner (plans/step_planner.md, "Dojo scoring"): one
scoring pass per split, drawn from the scoring draws' host generator,
each step's mod seeds from (that digest, the step's index in the pass),
its vector edits' value draws from their device generator; any other
dojo through its scoring orders (until slice 2h).
"""

import hashlib
from typing import Any, Iterable, Iterator, Mapping, NamedTuple

import numpy as np
import torch

from src.dojos.resident.orders import DojoLoss, StepDraws
from src.dojos.resident.planned_dojo import StepDrafter
from src.dojos.resident.resident_dojo import ResidentDojo
from src.schema.splits import Split
from src.training.recording.reports import SplitLoss
from src.training.resident.dojo_planning import (
    DojoStepPlanner,
    PlannedRunner,
    PlanningParts,
)
from src.training.resident.order_composition import OrderRunner

# The bits of a digest a torch generator seed keeps
_TORCH_SEED_MASK = 2**63 - 1


def scoring_draws(
    seed: int, dojo: str, split: Split, device: torch.device
) -> StepDraws:
    """The fixed draws a dojo's split is scored with: a numpy generator and
    a torch generator on device, both seeded from a blake2b digest of
    (seed, dojo, split).

    Inputs: seed (the run's), dojo, split, device.
    Output: StepDraws, fresh each call (the same values every call).
    Side effects: none. Exceptions: none.

    Example:
        >>> draws = scoring_draws(0, "decks.mtg", Split.VALIDATION, device)
    """
    digest = _scoring_digest(seed, dojo, split)
    host = np.random.default_rng(digest)
    generator = torch.Generator(device=device)
    # torch seeds must fit in a signed 64-bit integer
    generator.manual_seed(digest & _TORCH_SEED_MASK)
    return StepDraws(host, generator)


class LossSums(NamedTuple):
    """A scoring pass's example-weighted sums: loss and baseline summed
    over its examples (each order's mean times its examples), and the
    examples. Passes add (sum_of); the mean is SplitScorer.loss_of's."""

    loss: float
    baseline: float
    examples: int


def sum_of(passes: Iterable[LossSums]) -> LossSums | None:
    """passes added, or None when there are none.

    Inputs: passes. Output: LossSums or None. Side effects: none.
    Exceptions: none.

    Example:
        >>> sum_of([LossSums(2.0, 4.0, 2), LossSums(1.0, 1.0, 1)])
        LossSums(loss=3.0, baseline=5.0, examples=3)
    """
    result: LossSums | None = None
    for sums in passes:
        result = (
            sums
            if result is None
            else LossSums(
                result.loss + sums.loss,
                result.baseline + sums.baseline,
                result.examples + sums.examples,
            )
        )
    return result


def scoring_seeds(
    seed: int, dojo: str, split: Split, step: int
) -> np.random.SeedSequence:
    """A planned scoring step's mod seeds: (the scoring draws' digest of
    seed, dojo and split; step), the same every round.

    Inputs: seed (the run's), dojo, split, step (the step's index in its
        pass, >= 0).
    Output: SeedSequence. Side effects: none. Exceptions: none.

    Example:
        >>> scoring_seeds(0, "rarity.mtg", Split.VALIDATION, 3)
    """
    return np.random.SeedSequence((_scoring_digest(seed, dojo, split), step))


class PlannedScoring:
    """How planned dojos are scored: their drafters, one DojoStepPlanner
    of scoring's own (its own bay), the runner and the run's seed."""

    def __init__(self, parts: PlanningParts, runner: PlannedRunner, seed: int) -> None:
        """Inputs: parts, runner, seed (the run's).
        Output: none. Side effects: allocates one bay; builds every
            planned dojo's drafter. Exceptions: as PlanningParts.drafters.

        Example:
            >>> PlannedScoring(parts, PlannedRunner(model, parts.assembler), plan.seed)
        """
        self._dojos = parts.dojos
        self._drafters: Mapping[str, StepDrafter[Any, Any]] = parts.drafters(seed)
        self._planner = DojoStepPlanner(parts)
        self._runner = runner
        self._seed = seed

    def scores(self, dojo: str) -> bool:
        """Whether dojo is scored here (a planned dojo). Inputs: dojo (a name).
        Output: bool. Side effects: none. Exceptions: none."""
        return dojo in self._dojos

    def step_losses(
        self, dojo: str, split: Split, max_examples: int, draws: StepDraws
    ) -> Iterator["ScoredStep"]:
        """dojo's scoring pass on split over its residency now, step by
        step: each step's loss and examples.

        Inputs: dojo (one scores() accepts), split (not TRAIN), max_examples
            (>= 1), draws (scoring_draws').
        Output: generator of ScoredStep. Side effects: advances draws;
            the bay; device work.
        Exceptions: ValueError as StepDrafter.scoring_pass or the planner;
            whatever the model or dojo raises.

        Example:
            >>> sum(s.examples for s in scoring.step_losses(name, split, 500, draws))
            500
        """
        planned = self._dojos[dojo]
        drafter = self._drafters[dojo]
        cursor = drafter.scoring_pass(
            planned.drafter_view(), split, max_examples, draws.host
        )

        # Each step of the pass, its seeds from its place
        step = 0
        while (
            stepped := self._planner.planned(
                drafter, cursor, scoring_seeds(self._seed, dojo, split, step)
            )
        ) is not None:
            loss = self._runner.loss_of(planned, stepped, draws.device)
            yield ScoredStep(loss, stepped.fill.examples_kept)
            step += 1


class ScoredStep(NamedTuple):
    """One scoring step's loss and the examples it holds."""

    loss: DojoLoss
    examples: int


class SplitScorer:
    """Scores dojos on a split for one run, through the run's
    OrderRunner (what a training step uses, less the generators)."""

    def __init__(
        self,
        runner: OrderRunner,
        baseline_floor: float,
        planned: PlannedScoring | None = None,
    ) -> None:
        """Inputs: runner (the run's model, composer and budget),
            baseline_floor (> 0; the scored baseline is clamped to it),
            planned (how planned dojos are scored; None: every dojo by its
            scoring orders).
        Output: none (constructor). Side effects: none.
        Exceptions: ValueError for baseline_floor <= 0.

        Example:
            >>> scorer = SplitScorer(runner, baseline_floor_of(plan.loss_weighting))
        """
        if not baseline_floor > 0:
            raise ValueError(f"baseline_floor must be > 0, got {baseline_floor}")
        self._runner = runner
        self._baseline_floor = baseline_floor
        self._planned = planned

    def loss_of(self, sums: LossSums) -> SplitLoss:
        """sums' means, the baseline clamped to the floor (SplitLoss
        refuses one <= 0).

        Inputs: sums (examples >= 1). Output: SplitLoss.
        Side effects: none. Exceptions: none.

        Example:
            >>> scorer.loss_of(LossSums(3.0, 6.0, 3))
            SplitLoss(loss=1.0, baseline_loss=2.0)
        """
        return SplitLoss(
            sums.loss / sums.examples,
            max(sums.baseline / sums.examples, self._baseline_floor),
        )

    def summed(
        self,
        dojo: ResidentDojo[Any],
        split: Split,
        max_examples: int,
        draws: StepDraws,
    ) -> LossSums | None:
        """dojo's example-weighted loss and baseline sums over its scoring
        orders on split (of its resident examples). Run under
        torch.no_grad; the caller sets the model and head to eval mode.
        Sums stay on the device until one read at the end.

        Inputs: dojo, split (not TRAIN), max_examples (>= 1), draws
            (scoring_draws').
        Output: LossSums, or None when the split has no examples.
        Side effects: advances draws; one device read.
        Exceptions: ValueError if an order does not fill the budget;
            whatever the dojo, composer or model raises.

        Example:
            >>> scorer.summed(dojo, Split.VALIDATION, 2000, draws).examples
            2000
        """
        loss_sum: torch.Tensor | None = None
        baseline_sum: torch.Tensor | None = None
        examples = 0

        # Each step's loss and baseline, weighted by its examples, summed on the device
        with torch.no_grad():
            for loss, step_examples in self._scored_steps(
                dojo, split, max_examples, draws
            ):
                weighted_loss = loss.value.float() * step_examples
                weighted_baseline = loss.baseline.float() * step_examples
                loss_sum = (
                    weighted_loss if loss_sum is None else loss_sum + weighted_loss
                )
                baseline_sum = (
                    weighted_baseline
                    if baseline_sum is None
                    else baseline_sum + weighted_baseline
                )
                examples += step_examples
        if loss_sum is None or baseline_sum is None or examples == 0:
            return None

        # The one read: the sums
        loss_total, baseline_total = torch.stack([loss_sum, baseline_sum]).tolist()
        return LossSums(loss_total, baseline_total, examples)

    def _scored_steps(
        self,
        dojo: ResidentDojo[Any],
        split: Split,
        max_examples: int,
        draws: StepDraws,
    ) -> Iterator[ScoredStep]:
        """dojo's scoring steps on split: planned when it is a planned dojo,
        its scoring orders otherwise.

        Private helper - single caller is summed.
        Inputs: as summed. Output: generator of ScoredStep.
        Side effects and exceptions: as summed.
        """
        planned = self._planned
        if planned is not None and planned.scores(dojo.name):
            yield from planned.step_losses(dojo.name, split, max_examples, draws)
            return
        budget = self._runner.budget
        for order in dojo.scoring_orders(split, budget, max_examples, draws):
            yield ScoredStep(
                self._runner.loss_of(dojo, order, draws.device), order.examples
            )


def _scoring_digest(seed: int, dojo: str, split: Split) -> int:
    """A stable 64-bit digest of (seed, dojo, split): blake2b, never
    Python's salted hash.

    Private helper - consumers are scoring_draws and scoring_seeds.
    Inputs: seed, dojo, split. Output: int. Side effects: none.
    Exceptions: none.
    """
    key = f"{seed}|{dojo}|{split.value}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
