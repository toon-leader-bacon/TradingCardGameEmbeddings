"""Tests for the staging policies over hand-made views: FixedWindow's one
window, ExhaustionRotation's packing, exhaustion, candidate changes and
queue order; and the window and spec types' refusals."""

from types import MappingProxyType

import pytest

from src.dojos.resident.stage_tier import ExampleSlice
from src.training.resident.stage_windows import (
    DojoSlice,
    TrainingWindow,
    ValidationWindow,
)
from src.training.resident.staging_policies import (
    ExhaustionRotation,
    FixedWindow,
    StagingView,
    staging_policy_of,
)
from src.training.resident.staging_spec import (
    ExhaustionRotationSpec,
    FixedWindowSpec,
    SweepSpec,
)

# Every dojo plans 10 bytes, nothing fixed; each has 100 TRAIN examples
SIZE = 10
DIET = ("a", "b", "c", "d")


def _view(
    current: TrainingWindow | None,
    drawn: dict[str, int] | None = None,
    candidates: tuple[str, ...] = DIET,
    budget: int = 2 * SIZE,
    held_out: frozenset[str] = frozenset(),
    sizes: dict[str, int] | None = None,
) -> StagingView:
    """A view over DIET where a window plans SIZE bytes per dojo (sizes:
    other bytes for some); a sliced dojo plans its share of them."""
    each = {name: SIZE for name in (*DIET, *held_out)}
    each.update(sizes or {})
    counts = {name: 0 for name in DIET}
    counts.update(drawn or {})
    return StagingView(
        budget_bytes=budget,
        current=current,
        diet=DIET,
        candidates=candidates,
        held_out=held_out,
        drawn=MappingProxyType(counts),
        train_examples=MappingProxyType({name: 100 for name in DIET}),
        planned_bytes=lambda window: _planned(window, each),
    )


def _planned(window: TrainingWindow, each: dict[str, int]) -> int:
    """Each dojo's bytes; a sliced one its slice's share of 100 examples
    (rounded up: no slice is free)."""
    total = 0
    for name in window.dojos:
        cut = window.slice_of(name) if name in window.trained else None
        total += each[name] if cut is None else -(-each[name] * cut.length // 100)
    return total


def _window(*names: str) -> TrainingWindow:
    return TrainingWindow(frozenset(names), frozenset())


def _sliced(name: str, start: int, stop: int, *whole: str) -> TrainingWindow:
    """name as [start, stop) beside whole dojos, nothing held out."""
    return TrainingWindow(
        frozenset({name, *whole}),
        frozenset(),
        frozenset({DojoSlice(name, ExampleSlice(start, stop))}),
    )


class TestFixedWindow:
    def test_the_first_window_is_the_whole_diet_and_held_out(self) -> None:
        view = _view(None, budget=5 * SIZE, held_out=frozenset({"h"}))
        assert FixedWindow().next_window(view) == TrainingWindow(
            frozenset(DIET), frozenset({"h"})
        )

    def test_it_never_changes(self) -> None:
        assert FixedWindow().next_window(_view(_window(*DIET), candidates=())) is None

    def test_a_diet_over_the_budget_is_refused(self) -> None:
        with pytest.raises(ValueError, match="plans 40 bytes, over the 20"):
            FixedWindow().next_window(_view(None))


class TestExhaustionRotation:
    def _opened(self, passes: float = 1.0) -> ExhaustionRotation:
        policy = ExhaustionRotation(ExhaustionRotationSpec(passes))
        assert policy.next_window(_view(None)) == _window("a", "b")
        return policy

    def test_packs_in_config_order_until_the_next_does_not_fit(self) -> None:
        self._opened()

    def test_held_out_dojos_count_against_the_budget(self) -> None:
        policy = ExhaustionRotation(ExhaustionRotationSpec())
        view = _view(None, held_out=frozenset({"h"}))
        assert policy.next_window(view) == TrainingWindow(
            frozenset({"a"}), frozenset({"h"})
        )

    def test_keeps_the_window_until_a_dojo_is_exhausted(self) -> None:
        policy = self._opened()
        view = _view(_window("a", "b"), drawn={"a": 99, "b": 50})
        assert policy.next_window(view) is None

    def test_an_exhausted_dojo_leaves_and_the_queue_fills_in(self) -> None:
        policy = self._opened()
        view = _view(_window("a", "b"), drawn={"a": 100, "b": 50})
        assert policy.next_window(view) == _window("b", "c")

    def test_fractional_passes(self) -> None:
        policy = self._opened(passes=0.25)
        view = _view(_window("a", "b"), drawn={"a": 10, "b": 25})
        assert policy.next_window(view) == _window("a", "c")

    def test_leavers_rejoin_the_queue_end_and_restart_their_count(self) -> None:
        policy = self._opened()
        # a leaves: the queue is c, d, a
        policy.next_window(_view(_window("a", "b"), drawn={"a": 100}))
        # b, then c leave: d enters, then a with its count restarted at 100
        assert policy.next_window(
            _view(_window("b", "c"), drawn={"a": 100, "b": 100})
        ) == _window("c", "d")
        assert policy.next_window(
            _view(_window("c", "d"), drawn={"a": 100, "b": 100, "c": 100})
        ) == _window("d", "a")
        assert (
            policy.next_window(
                _view(_window("a", "d"), drawn={"a": 199, "b": 100, "c": 100})
            )
            is None
        )

    def test_a_lone_exhausted_dojo_restarts_in_place(self) -> None:
        policy = ExhaustionRotation(ExhaustionRotationSpec())
        policy.next_window(_view(None, candidates=("a",)))
        exhausted = _view(_window("a"), drawn={"a": 100}, candidates=("a",))
        assert policy.next_window(exhausted) is None
        # Its count restarted at 100: 199 is not yet a pass
        assert (
            policy.next_window(_view(_window("a"), drawn={"a": 199}, candidates=("a",)))
            is None
        )

    def test_a_dojo_no_longer_a_candidate_leaves_at_once(self) -> None:
        policy = self._opened()
        view = _view(_window("a", "b"), candidates=("b", "c", "d"))
        assert policy.next_window(view) == _window("b", "c")

    def test_a_returning_candidate_waits_its_turn(self) -> None:
        policy = self._opened()
        policy.next_window(_view(_window("a", "b"), candidates=("b", "c", "d")))
        # a is a candidate again, but behind d in the queue; b is exhausted
        view = _view(_window("b", "c"), drawn={"b": 100})
        assert policy.next_window(view) == _window("c", "d")

    def test_a_large_dojo_waits_at_the_front_until_it_fits(self) -> None:
        # b needs the whole budget: a trains alone until it leaves, then b alone
        sizes = {"b": 2 * SIZE}
        policy = ExhaustionRotation(ExhaustionRotationSpec())
        assert policy.next_window(_view(None, sizes=sizes)) == _window("a")
        view = _view(_window("a"), drawn={"a": 100}, sizes=sizes)
        assert policy.next_window(view) == _window("b")
        view = _view(_window("b"), drawn={"a": 100, "b": 100}, sizes=sizes)
        assert policy.next_window(view) == _window("c", "d")

    def test_a_candidate_change_that_keeps_the_window_changes_nothing(self) -> None:
        policy = self._opened()
        # d saturates while waiting: a and b stay, their counts too
        view = _view(_window("a", "b"), drawn={"a": 60}, candidates=("a", "b", "c"))
        assert policy.next_window(view) is None
        exhausted = _view(
            _window("a", "b"), drawn={"a": 100}, candidates=("a", "b", "c")
        )
        assert policy.next_window(exhausted) == _window("b", "c")

    def test_no_candidate_left_keeps_the_window(self) -> None:
        policy = self._opened()
        assert policy.next_window(_view(_window("a", "b"), candidates=())) is None

    def test_a_first_window_that_cannot_fit_is_refused(self) -> None:
        policy = ExhaustionRotation(ExhaustionRotationSpec())
        with pytest.raises(ValueError, match="no candidate"):
            policy.next_window(_view(None, budget=0))


class TestSlices:
    """b plans 100 bytes whole (1 per example) against a 20 byte budget."""

    SIZES = {"b": 100}

    def _rotation(self, fill: bool = False, min_slice: int = 10) -> ExhaustionRotation:
        return ExhaustionRotation(ExhaustionRotationSpec(1.0, min_slice, fill))

    def _lone_b(self, current: TrainingWindow | None, drawn: int = 0) -> StagingView:
        return _view(current, {"b": drawn}, candidates=("b",), sizes=self.SIZES)

    def test_lone_windows(self) -> None:
        view = _view(None, sizes=self.SIZES)
        assert FixedWindow().lone_window(view, "b") == _window("b")
        assert self._rotation().lone_window(view, "b") == _sliced("b", 0, 10)

    def test_a_dojo_too_big_alone_trains_on_the_longest_slice_that_fits(self) -> None:
        assert self._rotation().next_window(self._lone_b(None)) == _sliced("b", 0, 20)

    def test_a_spent_slice_gives_way_to_the_next_and_wraps(self) -> None:
        policy = self._rotation()
        policy.next_window(self._lone_b(None))

        assert policy.next_window(self._lone_b(_sliced("b", 0, 20), 19)) is None
        assert policy.next_window(self._lone_b(_sliced("b", 0, 20), 20)) == _sliced(
            "b", 20, 40
        )
        for start in (40, 60, 80):
            current = _sliced("b", start - 20, start)
            assert policy.next_window(self._lone_b(current, start)) == _sliced(
                "b", start, start + 20
            )
        # Every example drawn: b is exhausted, re-enters, and its order wraps
        current = _sliced("b", 80, 100)
        assert policy.next_window(self._lone_b(current, 100)) == _sliced("b", 0, 20)

    def test_only_a_lone_dojo_is_sliced_unless_filling(self) -> None:
        view = _view(None, sizes=self.SIZES)
        assert self._rotation().next_window(view) == _window("a")
        assert self._rotation(fill=True).next_window(view) == _sliced("b", 0, 10, "a")

    def test_a_kept_dojo_keeps_its_slice(self) -> None:
        policy = self._rotation(fill=True)
        policy.next_window(_view(None, sizes=self.SIZES))
        # a leaves; b keeps [0, 10) beside c
        view = _view(_sliced("b", 0, 10, "a"), {"a": 100, "b": 5}, sizes=self.SIZES)
        assert policy.next_window(view) == _sliced("b", 0, 10, "c")

    def test_a_lone_dojo_goes_under_the_minimum_with_a_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        window = self._rotation(min_slice=30).next_window(self._lone_b(None))

        assert window == _sliced("b", 0, 20)
        assert "under min_slice_examples" in caplog.text

    def test_a_dojo_beside_others_never_goes_under_the_minimum(self) -> None:
        policy = self._rotation(fill=True, min_slice=11)
        assert policy.next_window(_view(None, sizes=self.SIZES)) == _window("a")


class TestUpcomingWindow:
    def test_a_fixed_window_expects_no_change(self) -> None:
        assert FixedWindow().upcoming_window(_view(_window(*DIET))) is None

    def test_the_rotation_guesses_the_nearest_dojo_leaves(self) -> None:
        policy = ExhaustionRotation(ExhaustionRotationSpec())
        policy.next_window(_view(None))
        view = _view(_window("a", "b"), drawn={"a": 30, "b": 90})

        # b has 10 draws left, a 70: b leaves, c fills in
        assert policy.upcoming_window(view) == _window("a", "c")

    def test_the_guess_leaves_the_policy_as_it_was(self) -> None:
        policy = ExhaustionRotation(ExhaustionRotationSpec())
        policy.next_window(_view(None))
        policy.upcoming_window(_view(_window("a", "b"), drawn={"b": 90}))

        # The real change: a leaves first, and the queue is still c, d
        view = _view(_window("a", "b"), drawn={"a": 100, "b": 90})
        assert policy.next_window(view) == _window("b", "c")

    def test_a_spent_slice_is_a_change(self) -> None:
        policy = ExhaustionRotation(ExhaustionRotationSpec(1.0, 10))
        view = _view(None, budget=SIZE // 2)
        first = policy.next_window(view)
        assert first == _sliced("a", 0, 50)

        later = _view(first, drawn={"a": 45}, budget=SIZE // 2)
        assert policy.upcoming_window(later) == _sliced("a", 50, 100)

    def test_the_guess_logs_no_short_slice(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Only 50 of the 60 examples min_slice_examples asks for fit
        policy = ExhaustionRotation(ExhaustionRotationSpec(1.0, 60))
        first = policy.next_window(_view(None, budget=SIZE // 2))
        assert first == _sliced("a", 0, 50)
        assert "under min_slice_examples" in caplog.text
        caplog.clear()

        view = _view(first, drawn={"a": 49}, budget=SIZE // 2)
        assert policy.upcoming_window(view) == _sliced("a", 50, 100)
        assert "under min_slice_examples" not in caplog.text


class TestStagingPolicyOf:
    def test_one_policy_per_spec_kind_and_fresh_each_call(self) -> None:
        assert isinstance(staging_policy_of(FixedWindowSpec()), FixedWindow)
        spec = ExhaustionRotationSpec(2.0)
        first, second = staging_policy_of(spec), staging_policy_of(spec)
        assert isinstance(first, ExhaustionRotation)
        assert first is not second


class TestWindowsAndSpecs:
    def test_a_training_window_trains_something(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            TrainingWindow(frozenset(), frozenset({"h"}))

    def test_a_dojo_is_not_trained_and_scored(self) -> None:
        with pytest.raises(ValueError, match="both trained and scored"):
            TrainingWindow(frozenset({"a"}), frozenset({"a"}))

    def test_slices_name_trained_dojos_once(self) -> None:
        cut = ExampleSlice(0, 5)
        with pytest.raises(ValueError, match="does not hold"):
            TrainingWindow(
                frozenset({"a"}), frozenset(), frozenset({DojoSlice("b", cut)})
            )
        twice = frozenset({DojoSlice("a", cut), DojoSlice("a", ExampleSlice(5, 9))})
        with pytest.raises(ValueError, match="more than one slice"):
            TrainingWindow(frozenset({"a"}), frozenset(), twice)
        assert _sliced("a", 0, 5).slice_of("a") == cut
        assert _sliced("a", 0, 5, "b").slice_of("b") is None

    def test_a_validation_window_validates_something(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            ValidationWindow(frozenset())

    def test_validation_slices_name_validated_dojos_once(self) -> None:
        cut = DojoSlice("a", ExampleSlice(0, 5))
        window = ValidationWindow(frozenset({"a", "b"}), frozenset({cut}))
        assert window.slice_of("a") == ExampleSlice(0, 5)
        assert window.slice_of("b") is None
        with pytest.raises(ValueError, match="does not hold"):
            ValidationWindow(frozenset({"b"}), frozenset({cut}))
        twice = frozenset({cut, DojoSlice("a", ExampleSlice(5, 9))})
        with pytest.raises(ValueError, match="more than one slice"):
            ValidationWindow(frozenset({"a"}), twice)

    def test_dojos(self) -> None:
        assert TrainingWindow(frozenset({"a"}), frozenset({"h"})).dojos == {"a", "h"}
        assert ValidationWindow(frozenset({"a"})).dojos == {"a"}

    @pytest.mark.parametrize("passes", [0.0, -1.0])
    def test_passes_must_be_positive(self, passes: float) -> None:
        with pytest.raises(ValueError, match="passes must be > 0"):
            ExhaustionRotationSpec(passes)

    def test_sweep_ranges(self) -> None:
        assert SweepSpec(1, None) == SweepSpec()
        with pytest.raises(ValueError, match="every_rounds"):
            SweepSpec(0)
        with pytest.raises(ValueError, match="examples_per_dojo"):
            SweepSpec(1, 0)
