"""Tests for the one-window StageManager: the fixed part, the window
check, entering a window (bench before load) and the unit tiers."""

from typing import Any

import pytest
from torch import nn

from src.dojos.resident.resident_dojo import ResidentDojo, ResidentFootprint
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.training.plan import Phase, SaturationSpec, Uniform
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.stage_manager import StageManager, StageUnit, StageWindow

ALL_PARTS = frozenset(DojoPart)
MOVES: list[tuple[str, StageTier, frozenset[DojoPart]]] = []


class _Dojo:
    """Records move_to calls in MOVES (a shared, ordered log)."""

    def __init__(self, name: str, footprint: ResidentFootprint) -> None:
        self.name = name
        self._footprint = footprint

    def footprint(self) -> ResidentFootprint:
        return self._footprint

    def move_to(self, tier: StageTier, parts: frozenset[DojoPart]) -> None:
        MOVES.append((self.name, tier, parts))


def _phase(*names: str) -> Phase:
    return Phase(
        name="p",
        dojo_names=names,
        diet_rule=Uniform(),
        encoder_trainable=True,
        encoder_lr=1e-4,
        head_lr=1e-3,
        steps_per_round=1,
        max_rounds=1,
        saturation=SaturationSpec(0.01, 2, 0.05, 1.0),
    )


def _manager(budget: int = 10_000, fixed: int = 100) -> StageManager:
    MOVES.clear()
    heads = HeadOptimizers()
    heads.register("a", nn.Linear(2, 2))
    heads.register("b", None)
    heads.register("held", nn.Linear(2, 2))
    dojos: dict[str, Any] = {
        "a": _Dojo("a", ResidentFootprint(1000, 200, 6)),
        "b": _Dojo("b", ResidentFootprint(2000, 300, 0)),
        "held": _Dojo("held", ResidentFootprint(5000, 400, 6)),
    }
    typed: dict[str, ResidentDojo[Any]] = dojos
    return StageManager(budget, fixed, typed, heads)


class TestConstruction:
    def test_fixed_part_over_budget_is_refused(self) -> None:
        with pytest.raises(ValueError, match="exceeds the 50 byte"):
            _manager(budget=50, fixed=100)

    def test_bad_sizes_are_refused(self) -> None:
        with pytest.raises(ValueError, match="must be > 0"):
            _manager(budget=0, fixed=0)

    def test_every_unit_starts_pinned_and_headless_has_no_head(self) -> None:
        tiers = _manager().tiers()
        assert set(tiers.values()) == {StageTier.PINNED}
        assert StageUnit("b", DojoPart.HEAD) not in tiers
        assert StageUnit("a", DojoPart.HEAD) in tiers

    def test_unregistered_dojo_is_refused(self) -> None:
        dojos: dict[str, Any] = {"a": _Dojo("a", ResidentFootprint(1, 1, 0))}
        with pytest.raises(ValueError, match="not registered"):
            StageManager(100, 0, dojos, HeadOptimizers())

    @pytest.mark.parametrize("head_parameters, head", [(0, True), (6, False)])
    def test_head_must_match_its_registration(
        self, head_parameters: int, head: bool
    ) -> None:
        heads = HeadOptimizers()
        heads.register("a", nn.Linear(2, 2) if head else None)
        dojos: dict[str, Any] = {
            "a": _Dojo("a", ResidentFootprint(1, 1, head_parameters))
        }
        with pytest.raises(ValueError, match="head parameters"):
            StageManager(100, 0, dojos, heads)


class TestWindows:
    def test_one_window_of_the_phase_and_held_out(self) -> None:
        windows = _manager().windows(_phase("a", "b"), frozenset({"held"}))
        assert windows == (StageWindow(frozenset({"a", "b"}), frozenset({"held"})),)

    def test_held_out_counts_scoring_and_head_only(self) -> None:
        # a: 1000 + 200 + 6 * 4 * 4 = 1296; b: 2300; held: 400 + 96 = 496
        needed = 100 + 1296 + 2300 + 496
        _manager(budget=needed).windows(_phase("a", "b"), frozenset({"held"}))
        with pytest.raises(ValueError, match="over the"):
            _manager(budget=needed - 1).windows(_phase("a", "b"), frozenset({"held"}))

    def test_unknown_dojo_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not built"):
            _manager().windows(_phase("a", "nobody"), frozenset())


class TestEnter:
    def test_loads_the_window(self) -> None:
        stage = _manager()
        stage.enter(StageWindow(frozenset({"a"}), frozenset({"held"})))

        assert MOVES == [
            ("a", StageTier.DEVICE, ALL_PARTS),
            (
                "held",
                StageTier.DEVICE,
                frozenset({DojoPart.SCORING_TABLES, DojoPart.HEAD}),
            ),
        ]
        tiers = stage.tiers()
        assert tiers[StageUnit("held", DojoPart.TRAIN_TABLES)] is StageTier.PINNED
        assert tiers[StageUnit("b", DojoPart.TRAIN_TABLES)] is StageTier.PINNED
        assert tiers[StageUnit("a", DojoPart.HEAD)] is StageTier.DEVICE

    def test_benches_every_dojo_before_loading_any(self) -> None:
        stage = _manager()
        stage.enter(StageWindow(frozenset({"b"}), frozenset()))
        MOVES.clear()

        stage.enter(StageWindow(frozenset({"a"}), frozenset()))

        assert MOVES == [
            (
                "b",
                StageTier.PINNED,
                frozenset({DojoPart.TRAIN_TABLES, DojoPart.SCORING_TABLES}),
            ),
            ("a", StageTier.DEVICE, ALL_PARTS),
        ]

    def test_a_held_out_dojo_trained_later_moves_only_its_train_tables(self) -> None:
        stage = _manager()
        stage.enter(StageWindow(frozenset(), frozenset({"held"})))
        MOVES.clear()

        stage.enter(StageWindow(frozenset({"held"}), frozenset()))

        assert MOVES == [("held", StageTier.DEVICE, frozenset({DojoPart.TRAIN_TABLES}))]

    def test_entering_the_same_window_moves_nothing(self) -> None:
        stage = _manager()
        window = StageWindow(frozenset({"a", "b"}), frozenset())
        stage.enter(window)
        MOVES.clear()
        stage.enter(window)
        assert MOVES == []

    def test_unknown_dojo_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not built"):
            _manager().enter(StageWindow(frozenset({"x"}), frozenset()))
