"""Tests for the StageManager: the fixed part, the phase checks, the
staging policy's windows (fixed and rotating), entering a window (keep
what fits, else bench before load), sweeps' validation windows, the unit
tiers, and deck tables as units of their own."""

from contextlib import contextmanager
from typing import Any, Iterator

import pytest
import torch
from torch import nn

from src.dojos.resident.resident_dojo import ResidentDojo, ResidentFootprint
from src.dojos.resident.stage_tier import (
    NO_SLICES,
    DojoPart,
    ExampleSlice,
    PartSlices,
    StageTier,
)
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.plan import Phase, SaturationSpec, Uniform
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.stage_manager import StageManager
from src.training.resident.staging_policies import ExhaustionRotation
from src.training.resident.stage_units import DeckTableUnit, DojoUnit
from src.training.resident.stage_windows import (
    DojoSlice,
    TrainingWindow,
    ValidationWindow,
)
from src.training.resident.staging_spec import (
    ExhaustionRotationSpec,
    FixedWindowSpec,
    StagingPolicySpec,
)
from src.training.resident.transfer_stream import TransferKind, TransferTiming

# A trained dojo's parts (TEST tables never move)
ALL_PARTS = frozenset(
    {DojoPart.TRAIN_TABLES, DojoPart.VALIDATION_TABLES, DojoPart.HEAD}
)
MOVES: list[tuple[str, StageTier, frozenset[DojoPart]]] = []
# Dojos whose move_to raises
FAILING: set[str] = set()
# The TRAIN slices moves carried, by dojo; the VALIDATION slices
SLICES: list[tuple[str, ExampleSlice]] = []
VALIDATION_SLICES: list[tuple[str, ExampleSlice]] = []
MTG = DeckSourceId.main(GameId.MTG)
GUNDAM = DeckSourceId.main(GameId.GUNDAM)


class _Dojo:
    """Records move_to calls in MOVES (a shared, ordered log)."""

    def __init__(
        self,
        name: str,
        footprint: ResidentFootprint,
        sources: frozenset[DeckSourceId] = frozenset(),
    ) -> None:
        self.name = name
        self._footprint = footprint
        self._sources = sources

    def footprint(self) -> ResidentFootprint:
        return self._footprint

    def deck_sources(self) -> frozenset[DeckSourceId]:
        return self._sources

    def slice_bytes(self, part: DojoPart, example_slice: ExampleSlice) -> int:
        return self._footprint.table_bytes(part) * example_slice.length // 10

    def move_to(
        self,
        tier: StageTier,
        parts: frozenset[DojoPart],
        slices: PartSlices = NO_SLICES,
    ) -> None:
        if self.name in FAILING:
            raise torch.OutOfMemoryError(f"no room for {self.name}")
        MOVES.append((self.name, tier, parts))
        if DojoPart.TRAIN_TABLES in slices:
            SLICES.append((self.name, slices[DojoPart.TRAIN_TABLES]))
        if DojoPart.VALIDATION_TABLES in slices:
            VALIDATION_SLICES.append((self.name, slices[DojoPart.VALIDATION_TABLES]))

    def example_count(self, split: Split) -> int:
        return 10


class _Table:
    """A deck table of a given size; records moves in MOVES as "deck:<game>"."""

    def __init__(self, source: DeckSourceId, size: int) -> None:
        self.source = source
        self._size = size

    def nbytes(self) -> int:
        return self._size

    def move_to(self, tier: StageTier) -> None:
        MOVES.append((f"deck:{self.source.label()}", tier, frozenset()))


class _Stream:
    """A TransferStream recording each batch: its kind, planned bytes and
    the moves made inside it (also when the body raised)."""

    def __init__(self) -> None:
        self.batches: list[tuple[TransferKind, int, list[Any]]] = []

    @contextmanager
    def copying(self, kind: TransferKind, planned_bytes: int) -> Iterator[None]:
        start = len(MOVES)
        try:
            yield
        finally:
            self.batches.append((kind, planned_bytes, MOVES[start:]))

    def timings(self) -> list[TransferTiming]:
        result = [
            TransferTiming(kind, size, 0.0, 0.0) for kind, size, _ in self.batches
        ]
        self.batches = []
        return result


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


def _manager(
    budget: int = 10_000,
    fixed: int = 100,
    reads: dict[str, frozenset[DeckSourceId]] | None = None,
    tables: dict[DeckSourceId, int] | None = None,
    staging: StagingPolicySpec = FixedWindowSpec(),
    subset: int = 10,
    stream: _Stream | None = None,
    ahead: bool = False,
) -> StageManager:
    """Dojos a, b (headless) and held (each with 10 TRAIN examples); reads
    gives each dojo's deck sources, tables the built deck tables and their
    sizes; subset each dojo's VALIDATION subset (10: whole); stream and
    ahead as StageManager's. Sizes: a 1296 (head 96), b 2300, held 5496
    (scoring parts 496)."""
    MOVES.clear()
    FAILING.clear()
    SLICES.clear()
    VALIDATION_SLICES.clear()
    reads = reads or {}
    heads = HeadOptimizers()
    heads.register("a", nn.Linear(2, 2))
    heads.register("b", None)
    heads.register("held", nn.Linear(2, 2))
    footprints = {
        "a": ResidentFootprint(1000, 200, 50, 6),
        "b": ResidentFootprint(2000, 300, 50, 0),
        "held": ResidentFootprint(5000, 400, 50, 6),
    }
    dojos: dict[str, Any] = {
        name: _Dojo(name, footprint, reads.get(name, frozenset()))
        for name, footprint in footprints.items()
    }
    typed: dict[str, ResidentDojo[Any, Any]] = dojos
    built: dict[DeckSourceId, Any] = {
        source: _Table(source, size) for source, size in (tables or {}).items()
    }
    deck_tables: dict[DeckSourceId, DeckTable] = built
    return StageManager(
        budget,
        fixed,
        typed,
        heads,
        deck_tables,
        staging,
        subset,
        stream=stream,
        stage_ahead=ahead,
    )


A_BYTES, B_BYTES, HELD_SCORING_BYTES = 1296, 2300, 496
HELD = frozenset({"held"})
SCORING = frozenset({DojoPart.VALIDATION_TABLES, DojoPart.HEAD})


def _training(*names: str, scored: frozenset[str] = frozenset()) -> TrainingWindow:
    return TrainingWindow(frozenset(names), scored)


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
        assert DojoUnit("b", DojoPart.HEAD) not in tiers
        assert DojoUnit("a", DojoPart.HEAD) in tiers

    def test_unregistered_dojo_is_refused(self) -> None:
        dojos: dict[str, Any] = {"a": _Dojo("a", ResidentFootprint(1, 1, 1, 0))}
        with pytest.raises(ValueError, match="not registered"):
            StageManager(100, 0, dojos, HeadOptimizers(), {}, FixedWindowSpec(), 10)

    @pytest.mark.parametrize("head_parameters, head", [(0, True), (6, False)])
    def test_head_must_match_its_registration(
        self, head_parameters: int, head: bool
    ) -> None:
        heads = HeadOptimizers()
        heads.register("a", nn.Linear(2, 2) if head else None)
        dojos: dict[str, Any] = {
            "a": _Dojo("a", ResidentFootprint(1, 1, 1, head_parameters))
        }
        with pytest.raises(ValueError, match="head parameters"):
            StageManager(100, 0, dojos, heads, {}, FixedWindowSpec(), 10)


class TestCheckPhase:
    def test_a_fixed_phase_that_fits_passes(self) -> None:
        needed = 100 + A_BYTES + B_BYTES + HELD_SCORING_BYTES
        _manager(budget=needed).check_phase(_phase("a", "b"), HELD)

    def test_a_fixed_phase_over_the_budget_is_refused(self) -> None:
        needed = 100 + A_BYTES + B_BYTES + HELD_SCORING_BYTES
        with pytest.raises(ValueError, match="over the"):
            _manager(budget=needed - 1).check_phase(_phase("a", "b"), HELD)

    def test_a_rotating_phase_needs_each_dojo_to_fit_alone(self) -> None:
        rotation = ExhaustionRotationSpec()
        budget = 100 + B_BYTES + HELD_SCORING_BYTES
        _manager(budget=budget, staging=rotation).check_phase(_phase("a", "b"), HELD)
        with pytest.raises(
            ValueError,
            match=r"phase 'p': training \['b'\] beside held-out \['held'\] alone",
        ):
            _manager(budget=budget - 1, staging=rotation).check_phase(
                _phase("a", "b"), HELD
            )

    def test_unknown_dojo_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not built"):
            _manager().check_phase(_phase("a", "nobody"), frozenset())

    def test_checking_moves_nothing(self) -> None:
        stage = _manager()
        stage.check_phase(_phase("a", "b"), HELD)
        assert MOVES == []


class TestFixedPhase:
    def test_opens_one_window_of_the_phase_and_held_out(self) -> None:
        stage = _manager()
        window = stage.open_phase(_phase("a", "b"), HELD)
        assert window == _training("a", "b", scored=HELD)
        assert stage.training_window == window
        assert stage.tiers()[DojoUnit("a", DojoPart.TRAIN_TABLES)] is StageTier.DEVICE

    def test_steps_and_candidates_never_change_it(self) -> None:
        stage = _manager()
        stage.open_phase(_phase("a", "b"), HELD)
        assert stage.record_step("a", 10**6) is None
        assert stage.set_candidates(frozenset({"b"})) is None

    def test_before_a_phase_opens_there_is_no_window(self) -> None:
        stage = _manager()
        with pytest.raises(RuntimeError, match="open_phase"):
            stage.record_step("a", 1)
        with pytest.raises(RuntimeError, match="open_phase"):
            _ = stage.training_window

    def test_counts_are_refused_outside_the_diet_or_below_zero(self) -> None:
        stage = _manager()
        stage.open_phase(_phase("a"), frozenset())
        with pytest.raises(ValueError, match="not in the phase's diet"):
            stage.record_step("b", 1)
        with pytest.raises(ValueError, match=">= 0"):
            stage.record_step("a", -1)
        with pytest.raises(ValueError, match="not in the phase's diet"):
            stage.set_candidates(frozenset({"b"}))


class TestRotatingPhase:
    def _rotating(self, passes: float = 1.0) -> StageManager:
        # Room for one of a and b at a time
        budget = 100 + B_BYTES
        return _manager(budget=budget, staging=ExhaustionRotationSpec(passes))

    def test_rotates_once_a_dojo_drew_its_examples(self) -> None:
        stage = self._rotating()
        assert stage.open_phase(_phase("a", "b"), frozenset()) == _training("a")

        assert stage.record_step("a", 9) is None
        window = stage.record_step("a", 1)
        assert window is not None
        stage.enter_training(window)

        assert window == _training("b")
        assert stage.training_window == window
        tiers = stage.tiers()
        assert tiers[DojoUnit("a", DojoPart.TRAIN_TABLES)] is StageTier.PINNED
        assert tiers[DojoUnit("b", DojoPart.TRAIN_TABLES)] is StageTier.DEVICE

    def test_a_mixed_step_counts_every_dojo_then_consults_once(self) -> None:
        stage = self._rotating()
        stage.open_phase(_phase("a", "b"), frozenset())

        window = stage.record_steps({"a": 10, "b": 3})

        assert window == _training("b")

    def test_a_refused_mixed_step_counts_nothing(self) -> None:
        stage = self._rotating()
        stage.open_phase(_phase("a", "b"), frozenset())
        with pytest.raises(ValueError, match=">= 0"):
            stage.record_steps({"a": 10, "b": -1})
        assert stage.record_steps({}) is None  # a's 10 were not counted

    def test_fractional_passes(self) -> None:
        stage = self._rotating(passes=0.5)
        stage.open_phase(_phase("a", "b"), frozenset())
        assert stage.record_step("a", 5) == _training("b")

    def test_a_candidate_leaving_rotates_at_once(self) -> None:
        stage = self._rotating()
        stage.open_phase(_phase("a", "b"), frozenset())
        assert stage.set_candidates(frozenset({"b"})) == _training("b")

    def test_a_decided_window_moves_nothing_until_entered(self) -> None:
        stage = self._rotating()
        stage.open_phase(_phase("a", "b"), frozenset())
        MOVES.clear()

        window = stage.record_step("a", 10)

        assert window == _training("b")
        assert MOVES == []
        assert stage.training_window == _training("a")

    def test_the_policy_is_not_asked_again_while_a_decision_waits(self) -> None:
        stage = self._rotating()
        stage.open_phase(_phase("a", "b"), frozenset())
        stage.record_step("a", 10)

        with pytest.raises(RuntimeError, match="not entered"):
            stage.record_step("b", 1)
        with pytest.raises(RuntimeError, match="not entered"):
            stage.set_candidates(frozenset({"b"}))

        # A refused call changed nothing: b still needs all 10 examples
        stage.enter_training(_training("b"))
        assert stage.record_step("b", 9) is None
        assert stage.record_step("b", 1) == _training("a")

    def test_a_new_phase_drops_a_waiting_decision(self) -> None:
        stage = self._rotating()
        stage.open_phase(_phase("a", "b"), frozenset())
        stage.record_step("a", 10)  # decides b, never entered

        stage.open_phase(_phase("a", "b"), frozenset())

        assert stage.record_step("a", 1) is None
        assert stage.set_candidates(frozenset({"a", "b"})) is None

    @pytest.mark.parametrize("decided", [False, True])
    def test_only_the_decided_window_is_entered(self, decided: bool) -> None:
        stage = self._rotating()
        stage.open_phase(_phase("a", "b"), frozenset())
        if decided:
            stage.record_step("a", 10)  # decides b

        with pytest.raises(RuntimeError, match="enter_training takes"):
            stage.enter_training(_training("a"))

    def test_a_failed_enter_keeps_the_decision_for_a_retry(self) -> None:
        stage = self._rotating()
        stage.open_phase(_phase("a", "b"), frozenset())
        window = stage.record_step("a", 10)
        assert window is not None
        FAILING.add("b")

        with pytest.raises(torch.OutOfMemoryError):
            stage.enter_training(window)
        assert stage.training_window == _training("a")

        FAILING.clear()
        stage.enter_training(window)
        assert stage.training_window == window
        assert stage.record_step("b", 1) is None

    def test_each_phase_starts_a_fresh_policy(self) -> None:
        stage = self._rotating()
        stage.open_phase(_phase("a", "b"), frozenset())
        stage.record_step("a", 10)
        assert stage.open_phase(_phase("a", "b"), frozenset()) == _training("a")
        assert stage.record_step("a", 9) is None


class TestSlices:
    """b: 200 bytes per TRAIN example, scoring parts 300; a budget of 1400
    holds b's scoring parts and 5 examples beside the fixed 100."""

    BUDGET = 100 + 300 + 5 * 200
    ROTATION = ExhaustionRotationSpec(1.0, min_slice_examples=2)

    def _sliced(self, name: str, start: int, stop: int) -> TrainingWindow:
        cut = DojoSlice(name, ExampleSlice(start, stop))
        return TrainingWindow(frozenset({name}), frozenset(), frozenset({cut}))

    def test_a_rotating_phase_trains_a_large_dojo_in_slices(self) -> None:
        stage = _manager(budget=self.BUDGET, staging=self.ROTATION)
        stage.check_phase(_phase("b"), frozenset())

        window = stage.open_phase(_phase("b"), frozenset())

        assert window == self._sliced("b", 0, 5)
        assert SLICES == [("b", ExampleSlice(0, 5))]
        assert stage.resident_bytes() == self.BUDGET
        assert stage.tiers()[DojoUnit("b", DojoPart.TRAIN_TABLES)] is StageTier.DEVICE

    def test_a_spent_slice_is_dropped_then_the_next_loads(self) -> None:
        stage = _manager(budget=self.BUDGET, staging=self.ROTATION)
        stage.open_phase(_phase("b"), frozenset())
        MOVES.clear()

        assert stage.record_step("b", 5) == self._sliced("b", 5, 10)
        stage.enter_training(self._sliced("b", 5, 10))

        train = frozenset({DojoPart.TRAIN_TABLES})
        assert MOVES == [
            ("b", StageTier.PINNED, train),
            ("b", StageTier.DEVICE, train),
        ]
        assert SLICES[-1] == ("b", ExampleSlice(5, 10))
        assert stage.resident_bytes() == self.BUDGET
        assert stage.tiers()[DojoUnit("b", DojoPart.TRAIN_TABLES)] is StageTier.DEVICE

    def test_a_replaced_slice_goes_before_an_earlier_dojo_loads(self) -> None:
        # a precedes b in config order; b's old slice must not stay while a loads
        stage = _manager()
        stage.enter(self._sliced("b", 0, 5))
        MOVES.clear()

        both = _training("a", "b")
        cut = DojoSlice("b", ExampleSlice(5, 10))
        stage.enter(TrainingWindow(both.trained, frozenset(), frozenset({cut})))

        assert MOVES == [
            ("b", StageTier.PINNED, frozenset({DojoPart.TRAIN_TABLES})),
            ("a", StageTier.DEVICE, ALL_PARTS),
            ("b", StageTier.DEVICE, frozenset({DojoPart.TRAIN_TABLES})),
        ]
        assert stage.resident_bytes() == 100 + A_BYTES + 300 + 5 * 200

    def test_a_sliced_dojo_goes_back_to_whole(self) -> None:
        stage = _manager()
        stage.enter(self._sliced("b", 0, 5))
        MOVES.clear()
        SLICES.clear()

        stage.enter(_training("b"))

        assert MOVES == [
            ("b", StageTier.PINNED, frozenset({DojoPart.TRAIN_TABLES})),
            ("b", StageTier.DEVICE, frozenset({DojoPart.TRAIN_TABLES})),
        ]
        assert SLICES == []
        assert stage.resident_bytes() == 100 + B_BYTES

    def test_a_sweep_benches_a_slice_and_the_window_reloads_it(self) -> None:
        stage = _manager(budget=self.BUDGET, staging=self.ROTATION)
        stage.open_phase(_phase("b"), frozenset())

        # a's scoring parts do not fit beside b's slice: b is benched
        stage.enter(ValidationWindow(frozenset({"a"})))
        assert stage.tiers()[DojoUnit("b", DojoPart.TRAIN_TABLES)] is StageTier.PINNED
        stage.enter(stage.training_window)

        assert SLICES[-1] == ("b", ExampleSlice(0, 5))
        assert stage.resident_bytes() == self.BUDGET
        assert stage.tiers()[DojoUnit("b", DojoPart.TRAIN_TABLES)] is StageTier.DEVICE

    def test_the_shortest_slice_must_fit(self) -> None:
        stage = _manager(budget=100 + 300 + 2 * 200 - 1, staging=self.ROTATION)
        with pytest.raises(ValueError, match="over the"):
            stage.check_phase(_phase("b"), frozenset())

    def test_a_fixed_phase_never_slices(self) -> None:
        with pytest.raises(ValueError, match="over the"):
            _manager(budget=self.BUDGET).check_phase(_phase("b"), frozenset())

    def test_a_slice_of_every_example_is_whole(self) -> None:
        stage = _manager()
        window = self._sliced("a", 0, 10)
        assert stage.planned_bytes(window) == stage.planned_bytes(_training("a"))

        stage.enter(window)

        assert SLICES == []
        assert stage.tiers()[DojoUnit("a", DojoPart.TRAIN_TABLES)] is StageTier.DEVICE


class TestEnter:
    def test_loads_the_window(self) -> None:
        stage = _manager()
        stage.enter(_training("a", scored=HELD))

        assert MOVES == [
            ("a", StageTier.DEVICE, ALL_PARTS),
            ("held", StageTier.DEVICE, SCORING),
        ]
        tiers = stage.tiers()
        assert tiers[DojoUnit("held", DojoPart.TRAIN_TABLES)] is StageTier.PINNED
        assert tiers[DojoUnit("b", DojoPart.TRAIN_TABLES)] is StageTier.PINNED
        assert tiers[DojoUnit("a", DojoPart.HEAD)] is StageTier.DEVICE

    def test_keeps_what_fits_beside_the_window(self) -> None:
        stage = _manager()
        stage.enter(_training("b"))
        MOVES.clear()

        stage.enter(_training("a"))

        assert MOVES == [("a", StageTier.DEVICE, ALL_PARTS)]
        assert stage.resident_bytes() == 100 + A_BYTES + B_BYTES
        assert stage.planned_bytes(_training("a")) == 100 + A_BYTES

    def test_benches_every_unit_outside_before_loading_when_it_does_not_fit(
        self,
    ) -> None:
        stage = _manager(budget=100 + B_BYTES)
        stage.enter(_training("b"))
        MOVES.clear()

        stage.enter(_training("a"))

        assert MOVES == [
            (
                "b",
                StageTier.PINNED,
                frozenset({DojoPart.TRAIN_TABLES, DojoPart.VALIDATION_TABLES}),
            ),
            ("a", StageTier.DEVICE, ALL_PARTS),
        ]
        assert stage.resident_bytes() == 100 + A_BYTES

    def test_a_validation_window_loads_scoring_parts_only(self) -> None:
        stage = _manager()
        stage.enter(ValidationWindow(frozenset({"a", "held"})))
        assert sorted(MOVES) == [
            ("a", StageTier.DEVICE, SCORING),
            ("held", StageTier.DEVICE, SCORING),
        ]

    def test_a_failed_load_leaves_the_tiers_true(self) -> None:
        stage = _manager(budget=100 + B_BYTES)
        stage.enter(_training("b"))
        FAILING.add("a")

        with pytest.raises(torch.OutOfMemoryError):
            stage.enter(_training("a"))

        # b was benched before a failed to load
        assert set(stage.tiers().values()) == {StageTier.PINNED}
        assert stage.resident_bytes() == 100
        FAILING.clear()
        stage.enter(_training("a"))
        assert stage.resident_bytes() == 100 + A_BYTES

    def test_a_sweep_and_back_reloads_only_what_it_benched(self) -> None:
        # Room for a's training units, or a's and b's scoring parts, not more
        stage = _manager(budget=100 + A_BYTES)
        stage.enter(_training("a"))
        MOVES.clear()

        stage.enter(ValidationWindow(frozenset({"a", "b"})))
        stage.enter(_training("a"))

        assert MOVES == [
            ("a", StageTier.PINNED, frozenset({DojoPart.TRAIN_TABLES})),
            ("b", StageTier.DEVICE, frozenset({DojoPart.VALIDATION_TABLES})),
            ("b", StageTier.PINNED, frozenset({DojoPart.VALIDATION_TABLES})),
            ("a", StageTier.DEVICE, frozenset({DojoPart.TRAIN_TABLES})),
        ]

    def test_entering_the_same_window_moves_nothing(self) -> None:
        stage = _manager()
        window = _training("a", "b")
        stage.enter(window)
        MOVES.clear()
        stage.enter(window)
        assert MOVES == []

    def test_unknown_dojo_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not built"):
            _manager().enter(_training("x"))

    def test_planned_bytes_are_the_fixed_part_and_the_window_units(self) -> None:
        stage = _manager(tables={MTG: 700}, reads={"a": frozenset({MTG})})
        window = _training("a", "b", scored=HELD)

        # fixed 100; a 1296 and the MTG table 700; b 2300; held 496
        assert stage.planned_bytes(window) == 100 + 1296 + 700 + 2300 + 496
        assert stage.budget_bytes == 10_000


def _whole(*names: str) -> dict[str, tuple[ExampleSlice, ...]]:
    """Each dojo's whole VALIDATION order as one range."""
    return {name: (ExampleSlice(0, 10),) for name in names}


def _cut(name: str, start: int, stop: int) -> DojoSlice:
    return DojoSlice(name, ExampleSlice(start, stop))


class TestSweepWindows:
    """VALIDATION bytes: a 20, b 30, held 40 per example (10 each);
    heads: a and held 96, b none."""

    def test_everything_that_fits_is_one_window(self) -> None:
        stage = _manager()
        assert stage.sweep_windows(_whole("a", "b", "held")) == (
            ValidationWindow(frozenset({"a", "b", "held"})),
        )

    def test_packs_first_fit_in_config_order(self) -> None:
        # a 296 and b 300 scoring bytes fit together; held's 496 does not join them
        stage = _manager(budget=100 + 296 + 300 + 100)
        assert stage.sweep_windows(_whole("a", "b", "held")) == (
            ValidationWindow(frozenset({"a", "b"})),
            ValidationWindow(frozenset({"held"})),
        )

    def test_a_range_that_does_not_fit_alone_is_cut(self) -> None:
        # held's head and 4 examples fit, not 5
        stage = _manager(budget=100 + 96 + 4 * 40)
        assert stage.sweep_windows(_whole("held")) == tuple(
            ValidationWindow(frozenset({"held"}), frozenset({_cut("held", a, b)}))
            for a, b in [(0, 4), (4, 8), (8, 10)]
        )

    def test_a_dojo_has_one_cut_per_window(self) -> None:
        ranges = {"a": (ExampleSlice(0, 4), ExampleSlice(4, 10))}
        assert _manager().sweep_windows(ranges) == (
            ValidationWindow(frozenset({"a"}), frozenset({_cut("a", 0, 4)})),
            ValidationWindow(frozenset({"a"}), frozenset({_cut("a", 4, 10)})),
        )

    def test_cuts_pack_beside_other_dojos(self) -> None:
        ranges = {"a": (ExampleSlice(0, 4), ExampleSlice(4, 10)), "b": _whole("b")["b"]}
        assert _manager().sweep_windows(ranges) == (
            ValidationWindow(frozenset({"a", "b"}), frozenset({_cut("a", 0, 4)})),
            ValidationWindow(frozenset({"a"}), frozenset({_cut("a", 4, 10)})),
        )

    def test_does_not_enter(self) -> None:
        stage = _manager()
        stage.sweep_windows(_whole("a"))
        assert MOVES == []

    def test_none_and_unknown(self) -> None:
        assert _manager().sweep_windows({}) == ()
        with pytest.raises(ValueError, match="not built"):
            _manager().sweep_windows(_whole("x"))

    def test_a_range_outside_the_examples_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not a non-empty range"):
            _manager().sweep_windows({"a": (ExampleSlice(5, 11),)})

    def test_a_dojo_whose_one_example_cannot_validate_alone_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"validating \['held'\] alone"):
            _manager(budget=100 + 96 + 39).sweep_windows(_whole("held"))


class TestValidationSubset:
    """subset 4: each dojo keeps 4 of its 10 VALIDATION examples beside
    training (a: 4 x 20 bytes)."""

    def test_the_subset_is_the_first_examples_or_whole(self) -> None:
        assert _manager(subset=4).validation_subset_of("a") == ExampleSlice(0, 4)
        assert _manager(subset=10).validation_subset_of("a") is None

    def test_a_training_window_keeps_only_the_subset(self) -> None:
        stage = _manager(subset=4)

        stage.enter(_training("a", scored=HELD))

        assert sorted(VALIDATION_SLICES) == [
            ("a", ExampleSlice(0, 4)),
            ("held", ExampleSlice(0, 4)),
        ]
        a_bytes = 1000 + 4 * 20 + 96
        assert stage.resident_bytes() == 100 + a_bytes + 4 * 40 + 96

    def test_a_sweep_swaps_the_subset_for_its_cut_and_back(self) -> None:
        stage = _manager(subset=4)
        stage.enter(_training("a"))
        MOVES.clear()

        stage.enter(ValidationWindow(frozenset({"a"})))
        stage.enter(_training("a"))

        validation = frozenset({DojoPart.VALIDATION_TABLES})
        assert MOVES == [
            ("a", StageTier.PINNED, validation),
            ("a", StageTier.DEVICE, validation),
            ("a", StageTier.PINNED, validation),
            ("a", StageTier.DEVICE, validation),
        ]
        assert VALIDATION_SLICES[-1] == ("a", ExampleSlice(0, 4))

    def test_test_tables_are_never_units(self) -> None:
        assert all(
            not isinstance(unit, DojoUnit) or unit.part is not DojoPart.TEST_TABLES
            for unit in _manager().tiers()
        )


class TestTransfers:
    def test_each_enter_is_one_boundary_batch_even_with_nothing_to_load(
        self,
    ) -> None:
        stream = _Stream()
        stage = _manager(stream=stream)
        stage.enter(_training("a"))
        stage.enter(_training("a"))

        kinds = [(kind, size) for kind, size, _ in stream.batches]
        assert kinds == [(TransferKind.BOUNDARY, A_BYTES), (TransferKind.BOUNDARY, 0)]

    def test_a_failed_enter_still_ends_its_batch(self) -> None:
        stream = _Stream()
        stage = _manager(stream=stream)
        FAILING.add("a")
        with pytest.raises(torch.OutOfMemoryError):
            stage.enter(_training("a"))
        assert [kind for kind, _, _ in stream.batches] == [TransferKind.BOUNDARY]

    def test_transfers_drains_the_streams_timings(self) -> None:
        stage = _manager(stream=_Stream())
        stage.enter(_training("a"))
        assert [timing.kind for timing in stage.transfers()] == [TransferKind.BOUNDARY]
        assert stage.transfers() == []


class TestStageAhead:
    def _rotating(self, stream: _Stream, ahead: bool = True) -> StageManager:
        # Room for one of a and b at a time
        return _manager(
            budget=100 + B_BYTES,
            staging=ExhaustionRotationSpec(),
            stream=stream,
            ahead=ahead,
        )

    def test_off_it_stages_nothing(self) -> None:
        stream = _Stream()
        stage = self._rotating(stream, ahead=False)
        stage.open_phase(_phase("a", "b"), frozenset())
        stage.stage_ahead(_training("b"))
        assert [kind for kind, _, _ in stream.batches] == [TransferKind.BOUNDARY]

    def test_a_phase_stages_what_fits_of_the_upcoming_window(self) -> None:
        stream = _Stream()
        stage = self._rotating(stream)

        stage.open_phase(_phase("a", "b"), frozenset())

        # b's TRAIN tables do not fit beside a; its VALIDATION ones do, loaded only
        kind, size, moves = stream.batches[-1]
        assert (kind, size) == (TransferKind.AHEAD, 300)
        assert moves == [
            ("b", StageTier.DEVICE, frozenset({DojoPart.VALIDATION_TABLES}))
        ]

    def test_entering_the_staged_window_loads_only_the_rest(self) -> None:
        stream = _Stream()
        stage = self._rotating(stream)
        stage.open_phase(_phase("a", "b"), frozenset())

        assert stage.record_step("a", 10) == _training("b")
        stage.enter_training(_training("b"))

        kind, size, _ = stream.batches[-1]
        assert (kind, size) == (TransferKind.BOUNDARY, 2000)
        tiers = stage.tiers()
        assert tiers[DojoUnit("b", DojoPart.VALIDATION_TABLES)] is StageTier.DEVICE
        assert tiers[DojoUnit("a", DojoPart.TRAIN_TABLES)] is StageTier.PINNED

    def test_a_failed_guess_stages_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing(*_: Any) -> None:
            raise ValueError("no candidate fits")

        monkeypatch.setattr(ExhaustionRotation, "upcoming_window", failing)
        stream = _Stream()
        self._rotating(stream).open_phase(_phase("a", "b"), frozenset())
        assert [kind for kind, _, _ in stream.batches] == [TransferKind.BOUNDARY]

    def test_units_that_fit_are_taken_past_one_that_does_not(self) -> None:
        stream = _Stream()
        # Spare 1100 beside a: b's TRAIN (2000) skipped, its VALIDATION
        # (300) and the deck table (500, last) taken
        stage = _manager(
            budget=100 + A_BYTES + 1100,
            reads={"b": frozenset({MTG})},
            tables={MTG: 500},
            stream=stream,
            ahead=True,
        )
        stage.enter(_training("a"))
        stage.stage_ahead(_training("b"))

        _, size, moves = stream.batches[-1]
        assert size == 800
        assert moves == [
            ("b", StageTier.DEVICE, frozenset({DojoPart.VALIDATION_TABLES})),
            ("deck:" + MTG.label(), StageTier.DEVICE, frozenset()),
        ]

    def test_a_resident_place_waits_for_its_boundary(self) -> None:
        stream = _Stream()
        stage = _manager(stream=stream, ahead=True)
        stage.enter(_training("a"))

        # a's TRAIN tables are resident whole: its slice is not staged ahead
        sliced = TrainingWindow(
            frozenset({"a"}),
            frozenset(),
            frozenset({DojoSlice("a", ExampleSlice(0, 5))}),
        )
        stage.stage_ahead(sliced)
        assert [kind for kind, _, _ in stream.batches] == [TransferKind.BOUNDARY]


class TestDeckTables:
    def test_a_table_is_resident_while_a_reading_dojo_is(self) -> None:
        # Room for one dojo at a time, so b's window benches a and its table
        stage = _manager(
            budget=100 + B_BYTES, reads={"a": frozenset({MTG})}, tables={MTG: 10}
        )

        stage.enter(_training("a"))
        assert stage.tiers()[DeckTableUnit(MTG)] is StageTier.DEVICE
        MOVES.clear()

        stage.enter(_training("b"))
        assert stage.tiers()[DeckTableUnit(MTG)] is StageTier.PINNED
        # Benched with the dojos, before anything loads
        assert MOVES[:2] == [
            ("a", StageTier.PINNED, ALL_PARTS),
            ("deck:mtg", StageTier.PINNED, frozenset()),
        ]

    def test_a_validation_window_brings_its_tables(self) -> None:
        stage = _manager(reads={"a": frozenset({MTG})}, tables={MTG: 10})
        stage.enter(ValidationWindow(frozenset({"a"})))
        assert stage.tiers()[DeckTableUnit(MTG)] is StageTier.DEVICE

    def test_a_held_out_reader_keeps_its_table_resident(self) -> None:
        stage = _manager(reads={"held": frozenset({MTG})}, tables={MTG: 10})

        stage.enter(_training("a", scored=HELD))

        assert stage.tiers()[DeckTableUnit(MTG)] is StageTier.DEVICE

    def test_a_table_read_by_two_dojos_counts_once(self) -> None:
        reads = {"a": frozenset({MTG}), "b": frozenset({MTG})}
        # a: 1296; b: 2300; the table: 500
        needed = 100 + 1296 + 2300 + 500
        _manager(needed, reads=reads, tables={MTG: 500}).check_phase(
            _phase("a", "b"), frozenset()
        )
        with pytest.raises(ValueError, match="over the"):
            _manager(needed - 1, reads=reads, tables={MTG: 500}).check_phase(
                _phase("a", "b"), frozenset()
            )

    def test_a_dojo_reading_a_table_not_built_is_refused(self) -> None:
        reads = {"a": frozenset({GUNDAM, MTG})}
        with pytest.raises(ValueError, match="not built.*'gundam'"):
            _manager(reads=reads, tables={MTG: 10})

    def test_a_built_table_no_dojo_reads_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no dojo reports reading"):
            _manager(reads={"a": frozenset({MTG})}, tables={MTG: 10, GUNDAM: 10})


class TestResume:
    def test_a_reopened_phase_decides_as_the_saved_one_would(self) -> None:
        stage = _manager(budget=100 + B_BYTES, staging=ExhaustionRotationSpec(1.0))
        stage.open_phase(_phase("a", "b"), frozenset())
        assert stage.record_step("a", 6) is None
        saved = stage.phase_state()

        resumed = _manager(budget=100 + B_BYTES, staging=ExhaustionRotationSpec(1.0))
        window = resumed.reopen_phase(_phase("a", "b"), frozenset(), saved)

        assert window == _training("a") and resumed.training_window == window
        assert resumed.record_step("a", 3) is None
        assert resumed.record_step("a", 1) == _training("b")

    def test_a_saved_phase_of_other_dojos_is_refused(self) -> None:
        stage = _manager()
        stage.open_phase(_phase("a"), frozenset())
        saved = stage.phase_state()

        with pytest.raises(ValueError, match="not the diet"):
            _manager().reopen_phase(_phase("a", "b"), frozenset(), saved)

    def test_a_saved_policy_of_another_kind_is_refused(self) -> None:
        stage = _manager()
        stage.open_phase(_phase("a"), frozenset())
        saved = stage.phase_state()

        rotating = _manager(staging=ExhaustionRotationSpec(1.0))
        with pytest.raises(ValueError, match="staging policy"):
            rotating.reopen_phase(_phase("a"), frozenset(), saved)
