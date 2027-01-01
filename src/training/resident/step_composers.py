"""Step composers: what goes into a step, written through a StepBuilder
(plans/archive/step_program.md, component 4).

SingleDojoComposer (build step 1; kept as the golden mirror, archived
with DojoStepPlanner): today's one-dojo step (one cursor's
peek, planned whole, the dojo's task written from it) on the step
program's StepInput; the golden test holds it equal to DojoStepPlanner,
whose flow it repeats on purpose.

The StepComposer Strategy over example feeds (build step 5a): a
StepEngine's take hands its composer a StepOrder (step_engines.py); the
composer fills a fresh TRAIN builder and returns the examples and
lessons it added (0: an empty step, never finished).

- DojoOrderComposer (a DojoOrder): the dojo's feed draws every example the
  step's room holds, as step 4's steps did.
- ReservedShares (a MixOrder; the user's option 2, 2026-12-28): shares
  are card shares. k = draws_per_step diet draws over the order's active
  dojos (the phase's sampler, a per-step random.Random from the step's
  seeds), each draw a ceiling of B / k cards and P / k slots; a dojo
  drawn more than once draws once with its ceilings added, in the order
  of its first draw. Then the serving pass (the double dip): every
  active dojo whose feed serves gets serve_from_step over the step's
  cards (serve_limit lessons, serve_per_card per card), in serving order
  (bank order, then config order). A draw or serve that finds no room
  adds nothing; the feeds cap at each block's lessons left (and at a
  merged bank member's quota in its block).
  Deterministic given the order, the seeds and the feeds' cursors.
"""

import logging
import random
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from src.dojos.resident.example_feed import EVERY_EXAMPLE, ExampleFeed
from src.dojos.resident.planned_dojo import StepDrafter
from src.training.diet.diet_member import DietMember
from src.training.diet.diet_sampler import DietSampler
from src.training.resident.step_spec import ShareSettings
from src.training.resident.step_orders import StepOrder, as_dojo_order, as_mix_order
from src.utils.step_planning.example_cursors import ExampleCursor
from src.utils.step_planning.step_builder import StepBuilder, StepManifest
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import StepPlanner

_LOGGER = logging.getLogger(__name__)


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


class StepComposer(Protocol):
    """Strategy: fills one TRAIN step for an order."""

    @property
    def mixes(self) -> bool:
        """Whether it takes a MixOrder (else a DojoOrder). Inputs: none.
        Output: bool. Side effects: none. Exceptions: none."""
        ...

    def open_phase(self, sampler: DietSampler) -> None:
        """The phase's diet sampler, for the phase's steps. Inputs:
        sampler. Output: none. Side effects: keeps it. Exceptions: none."""
        ...

    def compose(
        self, order: StepOrder, builder: StepBuilder, seeds: np.random.SeedSequence
    ) -> int:
        """Fill builder for order (module docstring).

        Inputs: order (of the kind it takes), builder (a fresh TRAIN
            builder), seeds (the step's).
        Output: examples and lessons added (0: nothing).
        Side effects: builder's pending step; the feeds' pending draws.
        Exceptions: TypeError for an order of the other kind; KeyError
            for a dojo without a feed; as the feeds and the builder.
        """
        ...


class DojoOrderComposer:
    """Satisfies StepComposer for DojoOrders: the dojo's feed draws every
    example the step holds (the live one-dojo path; SingleDojoComposer
    above is build step 1's golden mirror of DojoStepPlanner)."""

    def __init__(self, feeds: Mapping[str, ExampleFeed]) -> None:
        """Inputs: feeds (dojo -> its feed). Output: none.
        Side effects: none. Exceptions: none.

        Example:
            >>> composer = DojoOrderComposer(feeds)
        """
        self._feeds = dict(feeds)

    @property
    def mixes(self) -> bool:
        """See StepComposer: False."""
        return False

    def open_phase(self, sampler: DietSampler) -> None:
        """See StepComposer: unused (the trainer's schedule draws)."""

    def compose(
        self, order: StepOrder, builder: StepBuilder, seeds: np.random.SeedSequence
    ) -> int:
        """See StepComposer: the dojo's feed draws EVERY_EXAMPLE.

        Example:
            >>> composer.compose(DojoOrder("rarity.mtg"), builder, seeds)
            512
        """
        dojo = as_dojo_order(order).dojo
        return self._feeds[dojo].draw(dojo, builder, EVERY_EXAMPLE, seeds)


class ReservedShares:
    """Satisfies StepComposer for MixOrders (module docstring)."""

    def __init__(
        self,
        feeds: Mapping[str, ExampleFeed],
        members: Mapping[str, DietMember],
        serving_order: Sequence[str],
        settings: ShareSettings,
    ) -> None:
        """Inputs: feeds (dojo -> its feed), members (dojo -> the dojo,
            as the sampler draws them), serving_order (every fed dojo, in
            bank order then config order), settings.
        Output: none. Side effects: none.
        Exceptions: ValueError when feeds, members and serving_order do
            not name the same dojos (serving_order once each).

        Example:
            >>> composer = ReservedShares(feeds, dojos, order, ShareSettings())
        """
        names = set(feeds)
        if set(members) != names or sorted(serving_order) != sorted(names):
            raise ValueError("feeds, members and serving_order name other dojos")
        self._feeds = dict(feeds)
        self._members = dict(members)
        self._serving_order = tuple(serving_order)
        self._settings = settings
        self._sampler: DietSampler | None = None
        self._underfilled = 0

    @property
    def mixes(self) -> bool:
        """See StepComposer: True."""
        return True

    def open_phase(self, sampler: DietSampler) -> None:
        """See StepComposer."""
        self._sampler = sampler

    def compose(
        self, order: StepOrder, builder: StepBuilder, seeds: np.random.SeedSequence
    ) -> int:
        """See StepComposer: the draws within their ceilings, then the
        serving pass.

        Example:
            >>> composer.compose(MixOrder(("rarity.mtg", "decks.mtg")), builder, seeds)
            1830
        """
        result = 0
        mix = as_mix_order(order)
        sampler_seeds, draw_seeds, serve_seeds = seeds.spawn(3)

        # The k diet draws, merged per dojo into ceilings, each its own seeds
        ceilings = self._ceilings(mix.active, builder, sampler_seeds)
        for (dojo, ceiling), one in zip(
            ceilings.items(), draw_seeds.spawn(len(ceilings)), strict=True
        ):
            feed = self._feeds[dojo]
            result += feed.draw(dojo, builder, EVERY_EXAMPLE, one, ceiling)
        self._note_underfill(builder)

        # The serving pass over the step's cards
        result += self._lessons_served(mix.active, builder, serve_seeds)
        return result

    def _ceilings(
        self,
        active: Sequence[str],
        builder: StepBuilder,
        seeds: np.random.SeedSequence,
    ) -> dict[str, StepLimits]:
        """k sampler draws over active, the i-th drawing the i-th of k
        near-equal parts of the step's cards and slots (the first B mod k
        draws one card more, likewise slots, so the parts add up to the
        step's), added up per dojo in first-draw order.

        Private helper - single consumer is compose.
        Inputs: active (non-empty), builder (its limits), seeds.
        Output: dojo -> ceiling (one add's allowance, not step limits).
        Side effects: none.
        Exceptions: RuntimeError before open_phase; as the sampler.
        """
        if self._sampler is None:
            raise RuntimeError("ReservedShares draws only in an open phase")
        rng = _step_rng(seeds)
        members = [self._members[name] for name in active]
        draws = self._settings.draws_per_step
        limits = builder.limits
        cards: dict[str, int] = {}
        slots: dict[str, int] = {}
        for index in range(draws):
            dojo = self._sampler.next_dojo(members, rng).name
            cards[dojo] = cards.get(dojo, 0) + _part(limits.max_cards, draws, index)
            slots[dojo] = slots.get(dojo, 0) + _part(limits.max_slots, draws, index)
        return {
            dojo: StepLimits(max(1, cards[dojo]), max(1, slots[dojo])) for dojo in cards
        }

    @property
    def underfilled_steps(self) -> int:
        """Steps so far whose draws filled a lesson block with cards of
        the step left (the budgets' expected shares below the window's).
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return self._underfilled

    def _note_underfill(self, builder: StepBuilder) -> None:
        """Count a step whose draws filled a lesson block (or a member's
        quota in one) before its cards; warn at the 1st, 2nd, 4th, 8th... such step (the count so
        far, the blocks, the cards left).

        Private helper - single consumer is compose.
        Inputs: builder (after the draws). Output: none.
        Side effects: the count; logs. Exceptions: none.
        """
        room = builder.room()
        lefts = (*room.lessons.items(), *room.quotas.items())
        full = sorted(name for name, left in lefts if left == 0)
        if not full or room.cards == 0:
            return
        self._underfilled += 1
        if self._underfilled & (self._underfilled - 1) == 0:
            _LOGGER.warning(
                "mixed steps: %d so far filled a lesson block before their cards "
                "(this one: %s full, %d of %d cards left); the budgets' diet "
                "shares are below the window's",
                self._underfilled,
                full,
                room.cards,
                builder.limits.max_cards,
            )

    def _lessons_served(
        self,
        active: Sequence[str],
        builder: StepBuilder,
        seeds: np.random.SeedSequence,
    ) -> int:
        """serve_from_step for every active dojo whose feed serves, in
        serving order: the lessons added.

        Private helper - single consumer is compose.
        Inputs: active, builder, seeds. Output: int. Side effects: the
            builder's served lessons. Exceptions: as serve_from_step.
        """
        limit = self._settings.serve_limit
        if limit == 0:
            return 0
        wanted = set(active)
        servers = [
            dojo
            for dojo in self._serving_order
            if dojo in wanted and self._feeds[dojo].serves(dojo)
        ]
        result = 0
        for dojo, one in zip(servers, seeds.spawn(len(servers)), strict=True):
            result += self._feeds[dojo].serve_from_step(
                dojo, builder, limit, self._settings.serve_per_card, one
            )
        return result


def _part(total: int, parts: int, index: int) -> int:
    """The index-th of parts near-equal parts of total (the first
    total mod parts are one larger).

    Private helper - single consumer is ReservedShares._ceilings.
    Inputs: total (>= 0), parts (>= 1), index (in [0, parts)).
    Output: int. Side effects: none. Exceptions: none.
    """
    return total // parts + (1 if index < total % parts else 0)


def _step_rng(seeds: np.random.SeedSequence) -> random.Random:
    """A random.Random for the sampler's draws, from seeds.

    Private helper - single consumer is ReservedShares._ceilings.
    Inputs: seeds. Output: random.Random. Side effects: none.
    Exceptions: none.
    """
    # One 64-bit word of the sequence's state seeds the sampler's rng
    return random.Random(int(seeds.generate_state(1, dtype=np.uint64)[0]))
