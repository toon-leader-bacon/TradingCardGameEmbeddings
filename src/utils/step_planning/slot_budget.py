"""The slot budget: how one step's P_max chunk slots are spent among the
peeked examples (plans/archive/packed_slots.md, "Part 3: the budget").

A card's stage-1 slots split in two: mandatory (its base-depth pointers
plus every id a stage-1 mod adds) and optional (ExpandFields' net extra
slots; refusing them leaves the card at its base depth and changes no
other mod's count). The planner prices every peeked card (SlotDemand),
a SlotBudgetPolicy admits a prefix of the examples and some of their
expansions (Admission), and the planner writes only what was admitted.

ReservedExpansion(reserve) is the one policy: whole examples into
(1 - reserve) x P_max, expansions into what that leaves, then more whole
examples, unexpanded, into what is still left.
"""

from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np

from src.utils.step_planning.candidates import ExampleBounds
from src.utils.step_planning.step_limits import StepLimits

# Config expansion_reserve's default: a fifth of P_max kept for expansions
DEFAULT_EXPANSION_RESERVE = 0.2


class ExamplesDoNotFit(ValueError):
    """The drafter's smallest step (min_examples) does not fit the limits
    a policy was given. A ValueError, as before; StepBuilder reads it as
    the step's room being full."""


@dataclass(frozen=True, eq=False)
class SlotDemand:
    """Every peeked card's stage-1 slot demand.

    card_examples: int64 [cards], each card's example (0 to m - 1), cards
        in the planner's order: segment by segment, each segment's cards
        example-major.
    mandatory: int64 [cards], >= 0: base pointers plus stage-1 additions
        (0 for an absent card).
    optional: int64 [cards], >= 0: the net slots of its expansions.
    example_count: m, the peek's examples (some may hold no card).
    bounds: the drafter's ExampleBounds.
    """

    card_examples: np.ndarray
    mandatory: np.ndarray
    optional: np.ndarray
    example_count: int
    bounds: ExampleBounds

    def __post_init__(self) -> None:
        """Refuse arrays of other dtypes or lengths, a negative demand or a
        card outside the examples.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming every disagreement.
        """
        cards = len(self.card_examples)
        problems: list[str] = []
        for name in ("card_examples", "mandatory", "optional"):
            array = getattr(self, name)
            if array.dtype != np.int64 or array.shape != (cards,):
                problems.append(f"{name} is {array.dtype} {array.shape}")
        if not problems:
            if (self.mandatory < 0).any() or (self.optional < 0).any():
                problems.append("a demand is negative")
            if cards and not (
                0 <= self.card_examples.min()
                and self.card_examples.max() < self.example_count
            ):
                problems.append(
                    f"a card lies outside the {self.example_count} examples"
                )
        if problems:
            raise ValueError(f"the slot demand disagrees: {'; '.join(problems)}")

    @property
    def card_count(self) -> int:
        """Cards priced. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return len(self.card_examples)

    def example_cards(self) -> np.ndarray:
        """Each example's card rows (absent cards count: each takes a row).

        Inputs: none. Output: int64 [m]. Side effects: none.
        Exceptions: none.

        Example:
            >>> np.cumsum(demand.example_cards())   # rows per prefix
        """
        return np.bincount(self.card_examples, minlength=self.example_count).astype(
            np.int64
        )

    def example_mandatory(self) -> np.ndarray:
        """Each example's mandatory slots, summed over its cards.

        Inputs: none. Output: int64 [m]. Side effects: none.
        Exceptions: none.

        Example:
            >>> np.cumsum(demand.example_mandatory())   # slots per prefix
        """
        return np.bincount(
            self.card_examples, weights=self.mandatory, minlength=self.example_count
        ).astype(np.int64)

    def require_admits(self, admission: "Admission") -> None:
        """Refuse an admission that is not one of this demand's: kept past
        the examples, an expanded mask of another length, or an expanded
        card past the first pass or without optional slots (a policy bug).

        Inputs: admission. Output: none. Side effects: none.
        Exceptions: ValueError naming the problem.

        Example:
            >>> demand.require_admits(policy.admitted(demand, limits, rng))
        """
        expanded = admission.expanded
        if admission.kept_examples > self.example_count:
            raise ValueError(
                f"{admission.kept_examples} examples admitted of {self.example_count}"
            )
        if expanded.shape != (self.card_count,):
            raise ValueError(
                f"expanded holds {expanded.shape} for {self.card_count} cards"
            )
        late = self.card_examples >= admission.first_pass_examples
        if (expanded & (late | (self.optional == 0))).any():
            raise ValueError(
                "a card past the first pass or without optional slots is expanded"
            )


@dataclass(frozen=True, eq=False)
class Admission:
    """What a policy admitted.

    kept_examples: a prefix of the peeked examples (the cursor advances
        by it).
    first_pass_examples: the prefix taken before any expansion (<=
        kept_examples; the rest are the top-up, never expanded).
    expanded: bool [cards], in SlotDemand's order: the cards whose
        optional slots were admitted (False past the first pass and for a
        card with none).
    """

    kept_examples: int
    first_pass_examples: int
    expanded: np.ndarray

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless 0 <= first_pass_examples <=
            kept_examples and expanded is bool (its length and its cards
            are checked against the demand: SlotDemand.require_admits)."""
        if not 0 <= self.first_pass_examples <= self.kept_examples:
            raise ValueError(
                f"first pass {self.first_pass_examples} of "
                f"{self.kept_examples} kept examples"
            )
        if self.expanded.dtype != np.bool_ or self.expanded.ndim != 1:
            raise ValueError(f"expanded is {self.expanded.dtype} {self.expanded.shape}")


class _Room(NamedTuple):
    """What a pass may still take: card rows, slots, and the example count
    it may reach (the drafter's max_examples, or the peek)."""

    cards: int
    slots: int
    examples: int


class SlotBudgetPolicy(Protocol):
    """How a step's slots are spent; chosen in config."""

    def example_slots(self, limits: StepLimits) -> int:
        """The slots a step's whole examples are sure of before any
        expansion (the assembly check: a drafter's smallest step must fit
        them).

        Inputs: limits. Output: int, 1 to limits.max_slots.
        Side effects: none. Exceptions: none.
        """
        ...

    def admitted(
        self, demand: SlotDemand, limits: StepLimits, generator: np.random.Generator
    ) -> Admission:
        """The examples and expansions this step admits.

        Inputs: demand (the peek's), limits, generator (the step's
            admission generator).
        Output: Admission: its cards fit limits.max_cards, its mandatory
            slots plus admitted optional ones fit limits.max_slots, and it
            keeps at least min(bounds.min_examples, m) examples unless
            those alone pass a limit (then ExamplesDoNotFit).
        Side effects: advances generator.
        Exceptions: ExamplesDoNotFit (a ValueError) when bounds.min_examples
            cannot fit.
        """
        ...


@dataclass(frozen=True)
class ReservedExpansion:
    """reserve: the share of P_max kept back from the first pass of
    whole examples for expansions, in [0, 1) (config expansion_reserve).
    0 fills the step with examples and leaves expansion the crumbs."""

    reserve: float

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError outside [0, 1)."""
        if not 0 <= self.reserve < 1:
            raise ValueError(f"expansion_reserve must be in [0, 1), got {self.reserve}")

    def example_slots(self, limits: StepLimits) -> int:
        """floor((1 - reserve) x P_max), at least 1.

        Inputs: limits. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> ReservedExpansion(0.2).example_slots(StepLimits(1024, 16384))
            13107
        """
        return max(1, int((1 - self.reserve) * limits.max_slots))

    def admitted(
        self, demand: SlotDemand, limits: StepLimits, generator: np.random.Generator
    ) -> Admission:
        """Three passes, each a cumulative sum: (1) the longest prefix of
        whole examples whose cards fit B_max and whose mandatory slots fit
        example_slots, at least min_examples, at most max_examples; (2)
        the first pass's cards with optional slots in a random order,
        admitted while their optional slots fit what P_max leaves (the
        first that does not fit ends it); (3) further whole examples,
        unexpanded, while their cards fit B_max, their mandatory slots
        what is still left, and the count max_examples.

        Inputs, Output, Side effects, Exceptions: as SlotBudgetPolicy.

        Example:
            >>> admission = ReservedExpansion(0.2).admitted(demand, limits, rng)
        """
        bounds = demand.bounds
        example_cards = demand.example_cards()
        example_mandatory = demand.example_mandatory()
        reach = demand.example_count
        if bounds.max_examples is not None:
            reach = min(reach, bounds.max_examples)

        # Pass 1: whole examples into the share the reserve leaves them
        first = _longest_prefix(
            example_cards,
            example_mandatory,
            start=0,
            room=_Room(limits.max_cards, self.example_slots(limits), reach),
        )
        first = _with_minimum(first, example_cards, example_mandatory, bounds, limits)

        # Pass 2: the first pass's expansions, in a random order, into what
        # P_max leaves
        used = int(example_mandatory[:first].sum())
        expanded = _admitted_expansions(
            demand, first, limits.max_slots - used, generator
        )
        used += int(demand.optional[expanded].sum())

        # Pass 3: more whole examples, unexpanded, into what is still left
        kept = _longest_prefix(
            example_cards,
            example_mandatory,
            start=first,
            room=_Room(
                limits.max_cards - int(example_cards[:first].sum()),
                limits.max_slots - used,
                reach,
            ),
        )
        return Admission(kept, first, expanded)


def _longest_prefix(
    example_cards: np.ndarray, example_slots: np.ndarray, *, start: int, room: _Room
) -> int:
    """The end of the longest run of examples from start whose cards fit
    room.cards and whose slots fit room.slots, at most room.examples (one
    cumsum each).

    Private helper - consumers are ReservedExpansion.admitted's passes 1
    and 3. Inputs: example_cards, example_slots (int64 [m]), start (0 to
    room.examples), room. Output: int, start to room.examples.
    Side effects: none. Exceptions: none.
    """
    cards = np.cumsum(example_cards[start : room.examples])
    slots = np.cumsum(example_slots[start : room.examples])
    fits = (cards <= room.cards) & (slots <= room.slots)
    # The prefix sums only grow, so the fitting runs are a prefix
    return start + int(fits.sum())


def _with_minimum(
    first: int,
    example_cards: np.ndarray,
    example_mandatory: np.ndarray,
    bounds: ExampleBounds,
    limits: StepLimits,
) -> int:
    """first raised to min(bounds.min_examples, m): the drafter's smallest
    step goes in whole even past the reserve, so long as its cards fit
    B_max and its mandatory slots P_max.

    Private helper - single consumer is ReservedExpansion.admitted.
    Inputs: first (pass 1's prefix), example_cards, example_mandatory
        (int64 [m]), bounds, limits.
    Output: int. Side effects: none.
    Exceptions: ExamplesDoNotFit when min_examples' cards pass B_max or
        their mandatory slots P_max (assembly's check prevents it against a
        step's full limits; against a step's room left it means full).
    """
    least = min(bounds.min_examples, len(example_cards))
    if first >= least:
        return first
    cards = int(example_cards[:least].sum())
    slots = int(example_mandatory[:least].sum())
    if cards > limits.max_cards or slots > limits.max_slots:
        raise ExamplesDoNotFit(
            f"the drafter's {least} examples take {cards} cards and {slots} "
            f"slots, past B_max {limits.max_cards} or P_max {limits.max_slots}"
        )
    return least


def _admitted_expansions(
    demand: SlotDemand, first: int, room: int, generator: np.random.Generator
) -> np.ndarray:
    """The expanded mask of pass 2: the cards of the first first examples
    that hold optional slots, permuted by generator, the longest prefix of
    that order whose optional slots fit room.

    Private helper - single consumer is ReservedExpansion.admitted.
    Inputs: demand, first, room (>= 0), generator.
    Output: bool [cards]. Side effects: advances generator (the step's
        admission generator, used by nothing else). Exceptions: none.
    """
    result = np.zeros(demand.card_count, dtype=bool)
    wanting = np.flatnonzero((demand.card_examples < first) & (demand.optional > 0))
    order = wanting[generator.permutation(len(wanting))]
    fits = np.cumsum(demand.optional[order]) <= room
    result[order[: int(fits.sum())]] = True
    return result
