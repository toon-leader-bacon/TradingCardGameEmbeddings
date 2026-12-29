"""Lesson budgets per head shape for mixed steps (plans/archive/step_program.md,
build step 5a): fixed at run assembly, one step shape for the run.

A shape's expected card share is how often each phase's diet draws one
of its dojos (the phase's own sampler, SHARE_DRAWS seeded draws over the
diet's lesson dojos), the largest over the phases. Its budget is
ceil(lesson_slack x share x B / min_rows) lessons, min_rows the fewest
card rows an example of its dojos takes, plus serve_limit for each of
its dojos whose feed serves, clamped to [MIN_LESSONS, B]. A shape no
phase draws keeps MIN_LESSONS (its dojos may still be served or
scored). A block that fills just stops taking lessons.
"""

import math
import random
from typing import AbstractSet, Mapping

from src.training.diet.diet_member import DietMember
from src.training.diet.diet_sampler import diet_sampler_for
from src.training.plan import TrainingPlan
from src.training.resident.step_spec import ShareSettings
from src.utils.step_planning.step_input import GraderName

# Seeded diet draws per phase for the expected shares
SHARE_DRAWS = 10_000
# The smallest block a shape gets
MIN_LESSONS = 16
# Seeds phase p's share draws at seed x SHARE_SEED_STRIDE + p (one rng a phase)
SHARE_SEED_STRIDE = 1_000


def lesson_budgets_of_shares(
    plan: TrainingPlan,
    dojos: Mapping[str, DietMember],
    shapes: Mapping[str, GraderName],
    min_rows: Mapping[str, int],
    servers: AbstractSet[str],
    settings: ShareSettings,
    max_cards: int,
) -> dict[GraderName, int]:
    """Each head shape's lesson budget (module docstring).

    Inputs: plan (its phases' diets and seed), dojos (every lesson dojo,
        as the samplers draw them), shapes (dojo -> its head shape's
        name), min_rows (dojo -> its drafter's min_rows_per_example,
        >= 1), servers (the dojos whose feeds serve), settings,
        max_cards (B).
    Output: shape name -> lessons, every shape of shapes.
    Side effects: reads the dojos' TRAIN example counts (the samplers').
    Exceptions: ValueError as the samplers (a diet without TRAIN
        examples); KeyError for a dojo without a shape or min_rows.

    Example:
        >>> lesson_budgets_of_shares(plan, dojos, shapes, rows, set(), ShareSettings(), 1024)
        {'card_regression': 410, 'deck_regression': 16}
    """
    shares = _expected_shares(plan, dojos, shapes)
    result: dict[GraderName, int] = {}
    for name in sorted(set(shapes.values())):
        members = [dojo for dojo, shape in shapes.items() if shape == name]
        rows = min(min_rows[dojo] for dojo in members)
        drawn = math.ceil(
            settings.lesson_slack * shares.get(name, 0.0) * max_cards / rows
        )
        serving = sum(1 for dojo in members if dojo in servers)
        lessons = drawn + settings.serve_limit * serving
        result[name] = max(MIN_LESSONS, min(max_cards, lessons))
    return result


def _expected_shares(
    plan: TrainingPlan,
    dojos: Mapping[str, DietMember],
    shapes: Mapping[str, GraderName],
) -> dict[GraderName, float]:
    """Each shape's largest share of a phase's diet draws (module
    docstring); shapes no phase draws are absent.

    Private helper - single caller is lesson_budgets_of_shares.
    Inputs: plan, dojos, shapes. Output: shape name -> share in (0, 1].
    Side effects: the samplers' count reads. Exceptions: as the samplers.
    """
    result: dict[GraderName, float] = {}
    for index, phase in enumerate(plan.phases):
        members = [dojos[name] for name in phase.dojo_names if name in dojos]
        if not members:
            continue
        sampler = diet_sampler_for(phase.diet_rule)
        rng = random.Random(plan.seed * SHARE_SEED_STRIDE + index)
        counts: dict[GraderName, int] = {}
        for _ in range(SHARE_DRAWS):
            shape = shapes[sampler.next_dojo(members, rng).name]
            counts[shape] = counts.get(shape, 0) + 1
        for shape, count in counts.items():
            result[shape] = max(result.get(shape, 0.0), count / SHARE_DRAWS)
    return result
