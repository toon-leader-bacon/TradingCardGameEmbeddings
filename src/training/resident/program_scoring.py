"""ProgramScoring: dojos scored through the step program
(plans/archive/step_program.md, build step 4c).

The scoring passes PlannedScoring runs, on the step program's path: the
same scoring draws (the pass's order from their host generator, each
step's mod seeds from scoring_seeds, the vector edits' value draws from
their device generator), each step built by the StepFeeder from the
dojo's feed (DrafterFeed.draw_scored over the pass's cursor) and graded
by StepProgram.score; the dojo's loss and baseline are its row of the
step's tallies. One dojo per scoring step, so its negatives are its own.

A scoring step rewrites the feeder's host slot and its device set: score
only between training steps (after a train_step's program.run), never
between a train_step and its run, as the trainer keeps nothing planned
ahead at round end.
"""

from typing import Any, Collection, Iterator, Mapping, Protocol

import torch

from src.dojos.resident.dojo_loss import DojoLoss
from src.dojos.resident.example_feed import DrafterFeed
from src.dojos.resident.planned_dojo import PlannedDojo
from src.schema.splits import Split
from src.training.resident.scoring import ScoredStep, ScoringDraws, scoring_seeds
from src.training.resident.step_feeder import StepFeeder
from src.training.resident.step_program import StepTallies
from src.utils.step_planning.step_input import StepInput


class ProgramGrader(Protocol):
    """Grades a step without training: StepProgram, or an engine's open
    phase's program."""

    def score(
        self, inputs: StepInput, generator: torch.Generator, dojos: Collection[str]
    ) -> StepTallies:
        """inputs graded, the vector edits drawing from generator; only
        dojos' banks graded (StepProgram.score).
        Inputs: inputs (a device set), generator, dojos (its manifest's
            lesson_dojos). Output: StepTallies.
        Side effects: advances generator. Exceptions: the grader's."""
        ...


class ProgramScoring:
    """Satisfies StepLosses: scoring passes through the feeder and the
    step program."""

    def __init__(
        self,
        feeder: StepFeeder,
        program: ProgramGrader,
        feeds: Mapping[str, DrafterFeed[Any, Any]],
        dojos: Mapping[str, PlannedDojo[Any, Any]],
        seed: int,
    ) -> None:
        """Inputs: feeder (the run's: its visible cards cover the scored
            splits), program (what grades the steps: the run's
            StepProgram or its engine), feeds (dojo name -> its feed),
            dojos (the same names: their views), seed (the run's).
        Output: none. Side effects: none.
        Exceptions: ValueError unless feeds and dojos name the same dojos,
            or for a feed filed under a dojo it does not draw.

        Example:
            >>> scoring = ProgramScoring(feeder, program, feeds, dojos, plan.seed)
            >>> scorer = SplitScorer(floor, scoring)
        """
        if set(feeds) != set(dojos):
            raise ValueError(f"feeds name {sorted(feeds)}, the dojos {sorted(dojos)}")
        for name, feed in feeds.items():
            if feed.dojos != frozenset({name}):
                raise ValueError(
                    f"the feed filed under {name!r} draws {sorted(feed.dojos)}"
                )
        self._feeder = feeder
        self._program = program
        self._feeds = dict(feeds)
        self._dojos = dict(dojos)
        self._seed = seed

    def step_losses(
        self, dojo: str, split: Split, max_examples: int, draws: ScoringDraws
    ) -> Iterator[ScoredStep]:
        """See StepLosses: dojo's scoring pass on split over its view now,
        step by step, until the pass ends.

        Precondition: no train_step waits for its run (each scoring step
        rewrites the feeder's slot and device set). Side effects: as
        StepLosses; the feeder's slot and device set.

        Example:
            >>> sum(s.examples for s in scoring.step_losses(name, split, 500, draws))
            500
        """
        feed = self._feeds[dojo]
        cursor = feed.scoring_cursor(
            self._dojos[dojo].drafter_view(), split, max_examples, draws.host
        )

        # Each step of the pass, its seeds from its place
        step = 0
        while True:
            seeds = scoring_seeds(self._seed, dojo, split, step)
            manifest = self._feeder.scoring_step(
                split, lambda builder: feed.draw_scored(builder, cursor, seeds)
            )
            if manifest is None:
                return
            tallies = self._program.score(
                self._feeder.scoring_set, draws.device, manifest.lesson_dojos()
            )
            row = tallies.dojos.index(dojo)
            loss = DojoLoss(tallies.values[row], tallies.baselines[row])
            yield ScoredStep(loss, manifest.drawn()[dojo])
            step += 1
