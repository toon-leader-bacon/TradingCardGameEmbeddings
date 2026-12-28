"""Step composers: what goes into a step, written through a StepBuilder
(plans/step_program.md, component 4).

So far one composer, SingleDojoComposer: today's one-dojo step (one
cursor's peek, planned whole, the dojo's task written from it) on the
step program's StepInput. It is what the golden test holds equal to
DojoStepPlanner (whose flow it repeats on purpose: DojoStepPlanner is
retired when the feeder moves to StepInput, build step 4), and the base
of the fixed scoring composer. The
pluggable StepComposer Strategy over example feeds comes with the feeds
(build step 2).
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.dojos.resident.planned_dojo import StepDrafter
from src.utils.step_planning.example_cursors import ExampleCursor
from src.utils.step_planning.step_builder import StepBuilder, StepManifest
from src.utils.step_planning.step_planner import StepPlanner


@dataclass(frozen=True, eq=False)
class ComposedStep:
    """A finished one-dojo step: manifest (its one add), draft (the dojo's
    host task data, from its drafter's write_task)."""

    manifest: StepManifest
    draft: object


class SingleDojoComposer:
    """One dojo's next examples as a whole step."""

    def __init__(self, planner: StepPlanner) -> None:
        """Inputs: planner (the run's: how many examples to peek).
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> composer = SingleDojoComposer(parts.planner)
        """
        self._planner = planner

    def composed(
        self,
        dojo: str,
        drafter: StepDrafter[Any, Any],
        cursor: ExampleCursor[Any],
        builder: StepBuilder,
        seeds: np.random.SeedSequence,
        learning_rates: tuple[float, float],
    ) -> ComposedStep | None:
        """cursor's next step, as DojoStepPlanner.planned plans it: peek,
        add the peek's examples, write the dojo's task for those kept,
        finish the step, then advance the cursor by the manifest.

        Inputs: dojo (the drafter's dojo), drafter, cursor, builder (a
            fresh one for this step), seeds (the step's), learning_rates.
        Output: ComposedStep, or None when cursor peeks no example (an
            ended pass; the builder is left unfinished).
        Side effects: finishes builder (writes its StepInput); advances
            cursor.
        Exceptions: BudgetFull or ValueError from the builder (a failure
            leaves the cursor where it was); as the drafter.

        Example:
            >>> step = composer.composed(name, drafter, cursor, builder, seeds, (3e-4, 3e-3))
        """
        # The next examples; none once a pass ended
        candidates = cursor.peek(
            self._planner.examples_to_peek(drafter.min_rows_per_example)
        )
        if candidates.example_count == 0:
            return None

        # Plan and write the task, then move past what was kept
        added = builder.add_examples(dojo, candidates, seeds)
        draft = drafter.write_task(
            candidates, added.fill.examples_kept, self._planner.limits
        )
        manifest = builder.finish(learning_rates)
        cursor.advance(manifest.drawn()[dojo])
        result = ComposedStep(manifest, draft)
        return result
