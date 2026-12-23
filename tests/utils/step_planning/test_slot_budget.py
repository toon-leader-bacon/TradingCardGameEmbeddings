"""Tests for the slot budget: SlotDemand, Admission and ReservedExpansion's
three passes (plans/packed_slots.md, "Part 3: the budget")."""

import numpy as np
import pytest

from src.utils.step_planning.candidates import ExampleBounds
from src.utils.step_planning.slot_budget import (
    Admission,
    ReservedExpansion,
    SlotDemand,
)
from src.utils.step_planning.step_limits import StepLimits

_ANY = ExampleBounds(1, None)


def _demand(
    examples: list[list[tuple[int, int]]], bounds: ExampleBounds = _ANY
) -> SlotDemand:
    """One segment's cards, example by example: (mandatory, optional)."""
    card_examples = [i for i, cards in enumerate(examples) for _ in cards]
    return SlotDemand(
        card_examples=np.array(card_examples, dtype=np.int64),
        mandatory=np.array([m for cards in examples for m, _ in cards], dtype=np.int64),
        optional=np.array([o for cards in examples for _, o in cards], dtype=np.int64),
        example_count=len(examples),
        bounds=bounds,
    )


def _admitted(
    demand: SlotDemand, limits: StepLimits, reserve: float = 0.0, seed: int = 0
) -> Admission:
    result = ReservedExpansion(reserve).admitted(
        demand, limits, np.random.default_rng(seed)
    )
    demand.require_admits(result)
    return result


class TestSlotDemand:
    def test_examples_sum_their_cards(self) -> None:
        demand = _demand([[(3, 0), (2, 1)], [], [(4, 0)]])

        assert demand.example_cards().tolist() == [2, 0, 1]
        assert demand.example_mandatory().tolist() == [5, 0, 4]
        assert demand.card_count == 3

    @pytest.mark.parametrize(
        "change, match",
        [
            ({"mandatory": np.array([-1], dtype=np.int64)}, "negative"),
            ({"optional": np.array([1, 2], dtype=np.int64)}, "optional is"),
            ({"card_examples": np.array([3], dtype=np.int64)}, "outside"),
            ({"mandatory": np.array([1], dtype=np.int32)}, "mandatory is"),
        ],
    )
    def test_a_demand_that_disagrees_is_refused(self, change: dict, match: str) -> None:
        fields = {
            "card_examples": np.array([0], dtype=np.int64),
            "mandatory": np.array([1], dtype=np.int64),
            "optional": np.array([0], dtype=np.int64),
            "example_count": 1,
            "bounds": _ANY,
        }
        with pytest.raises(ValueError, match=match):
            SlotDemand(**{**fields, **change})

    def test_an_admission_expanding_a_late_card_is_refused(self) -> None:
        demand = _demand([[(1, 1)], [(1, 1)]])

        with pytest.raises(ValueError, match="past the first pass"):
            demand.require_admits(Admission(2, 1, np.array([False, True])))

    def test_an_admission_of_another_length_is_refused(self) -> None:
        with pytest.raises(ValueError, match="expanded holds"):
            _demand([[(1, 1)]]).require_admits(Admission(1, 1, np.zeros(2, bool)))

    def test_an_admission_past_the_peek_is_refused(self) -> None:
        with pytest.raises(ValueError, match="admitted of"):
            _demand([[(1, 0)]]).require_admits(Admission(2, 2, np.zeros(1, bool)))

    @pytest.mark.parametrize(
        "kept, first, expanded",
        [(1, 2, np.zeros(1, bool)), (1, 1, np.zeros(1, np.int64))],
    )
    def test_an_admission_that_disagrees_is_refused(
        self, kept: int, first: int, expanded: np.ndarray
    ) -> None:
        with pytest.raises(ValueError):
            Admission(kept, first, expanded)


class TestReservedExpansion:
    @pytest.mark.parametrize("reserve", [-0.1, 1.0])
    def test_a_reserve_outside_zero_to_one_is_refused(self, reserve: float) -> None:
        with pytest.raises(ValueError, match="expansion_reserve"):
            ReservedExpansion(reserve)

    def test_example_slots_leave_the_reserve(self) -> None:
        assert ReservedExpansion(0.2).example_slots(StepLimits(1024, 16384)) == 13107
        assert ReservedExpansion(0.0).example_slots(StepLimits(4, 10)) == 10
        assert ReservedExpansion(0.9).example_slots(StepLimits(4, 1)) == 1

    def test_no_reserve_fills_with_examples_and_expands_into_the_crumbs(self) -> None:
        # 3 examples of 4 slots in 10: two fit, the crumbs (2) take card 0's 2
        demand = _demand([[(4, 2)], [(4, 0)], [(4, 0)]])

        admission = _admitted(demand, StepLimits(8, 10))

        assert (admission.first_pass_examples, admission.kept_examples) == (2, 2)
        assert admission.expanded.tolist() == [True, False, False]

    def test_the_reserve_holds_slots_back_for_expansions(self) -> None:
        # 10 slots, reserve 0.5: examples into 5, so one example and its 5
        demand = _demand([[(4, 5)], [(4, 0)], [(4, 0)]])

        admission = _admitted(demand, StepLimits(8, 10), reserve=0.5)

        assert admission.first_pass_examples == 1
        assert admission.expanded.tolist() == [True, False, False]
        assert admission.kept_examples == 1  # 9 used, no room for 4 more

    def test_the_top_up_takes_what_the_expansions_leave(self) -> None:
        # Into 5: example 0; it expands by 1 (6 used), then 2 more of 2 fit 10
        demand = _demand([[(4, 1)], [(2, 0)], [(2, 3)], [(2, 0)]])

        admission = _admitted(demand, StepLimits(8, 10), reserve=0.5)

        assert admission.first_pass_examples == 1
        assert admission.kept_examples == 3
        assert admission.expanded.tolist() == [True, False, False, False]

    def test_the_first_expansion_that_does_not_fit_ends_admission(self) -> None:
        # Room 4 after one example of 4; cards wanting 5 and 1 in random order
        demand = _demand([[(2, 5), (2, 1)]])
        outcomes = {
            tuple(_admitted(demand, StepLimits(8, 8), seed=seed).expanded.tolist())
            for seed in range(40)
        }

        # The 1 goes in only when it comes first; the 5 never fits
        assert outcomes == {(False, True), (False, False)}

    def test_cards_bind_before_slots(self) -> None:
        demand = _demand([[(1, 0), (1, 0)], [(1, 0), (1, 0)], [(1, 0)]])

        admission = _admitted(demand, StepLimits(3, 100))

        assert admission.kept_examples == 1  # two more cards would make 4 rows

    def test_max_examples_stops_every_pass(self) -> None:
        demand = _demand([[(1, 0)]] * 5, ExampleBounds(1, 2))

        admission = _admitted(demand, StepLimits(8, 100), reserve=0.5)

        assert admission.kept_examples == 2

    def test_min_examples_go_in_whole_past_the_reserve(self) -> None:
        # Examples into 5 would keep one; the drafter needs two (8 <= 10)
        demand = _demand([[(4, 2)], [(4, 0)], [(1, 0)]], ExampleBounds(2, None))

        admission = _admitted(demand, StepLimits(8, 10), reserve=0.5)

        assert admission.first_pass_examples == 2
        assert admission.expanded.tolist() == [True, False, False]
        assert admission.kept_examples == 2  # 10 used

    def test_min_examples_past_p_max_are_refused(self) -> None:
        demand = _demand([[(6, 0)], [(6, 0)]], ExampleBounds(2, None))

        with pytest.raises(ValueError, match="drafter's 2 examples"):
            _admitted(demand, StepLimits(8, 10))

    def test_a_short_peek_is_admitted_below_min_examples(self) -> None:
        demand = _demand([[(3, 0)]], ExampleBounds(4, 4))

        assert _admitted(demand, StepLimits(8, 10)).kept_examples == 1

    def test_an_empty_peek_admits_nothing(self) -> None:
        admission = _admitted(_demand([]), StepLimits(8, 10))

        assert admission.kept_examples == 0 and len(admission.expanded) == 0

    def test_the_same_generator_admits_the_same_expansions(self) -> None:
        demand = _demand([[(1, 2)] * 6])

        first = _admitted(demand, StepLimits(8, 12), seed=3)
        again = _admitted(demand, StepLimits(8, 12), seed=3)

        assert np.array_equal(first.expanded, again.expanded)
        assert first.expanded.sum() == 3
