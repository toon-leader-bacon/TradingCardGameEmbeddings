"""Tests for the one-window StageManager: the fixed part, the window
check, entering a window (bench before load), the unit tiers, and deck
tables as units of their own."""

from typing import Any

import pytest
from torch import nn

from src.dojos.resident.resident_dojo import ResidentDojo, ResidentFootprint
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable
from src.schema.game_id import GameId
from src.training.plan import Phase, SaturationSpec, Uniform
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.stage_manager import (
    DeckTableUnit,
    DojoUnit,
    StageManager,
    StageWindow,
)

ALL_PARTS = frozenset(DojoPart)
MOVES: list[tuple[str, StageTier, frozenset[DojoPart]]] = []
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

    def move_to(self, tier: StageTier, parts: frozenset[DojoPart]) -> None:
        MOVES.append((self.name, tier, parts))


class _Table:
    """A deck table of a given size; records moves in MOVES as "deck:<game>"."""

    def __init__(self, source: DeckSourceId, size: int) -> None:
        self.source = source
        self._size = size

    def nbytes(self) -> int:
        return self._size

    def move_to(self, tier: StageTier) -> None:
        MOVES.append((f"deck:{self.source.label()}", tier, frozenset()))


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
) -> StageManager:
    """Dojos a, b (headless) and held; reads gives each dojo's deck
    sources, tables the built deck tables and their sizes."""
    MOVES.clear()
    reads = reads or {}
    heads = HeadOptimizers()
    heads.register("a", nn.Linear(2, 2))
    heads.register("b", None)
    heads.register("held", nn.Linear(2, 2))
    footprints = {
        "a": ResidentFootprint(1000, 200, 6),
        "b": ResidentFootprint(2000, 300, 0),
        "held": ResidentFootprint(5000, 400, 6),
    }
    dojos: dict[str, Any] = {
        name: _Dojo(name, footprint, reads.get(name, frozenset()))
        for name, footprint in footprints.items()
    }
    typed: dict[str, ResidentDojo[Any]] = dojos
    built: dict[DeckSourceId, Any] = {
        source: _Table(source, size) for source, size in (tables or {}).items()
    }
    deck_tables: dict[DeckSourceId, DeckTable] = built
    return StageManager(budget, fixed, typed, heads, deck_tables)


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
        dojos: dict[str, Any] = {"a": _Dojo("a", ResidentFootprint(1, 1, 0))}
        with pytest.raises(ValueError, match="not registered"):
            StageManager(100, 0, dojos, HeadOptimizers(), {})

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
            StageManager(100, 0, dojos, heads, {})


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

    def test_planned_bytes_are_the_fixed_part_and_the_window_units(self) -> None:
        stage = _manager(tables={MTG: 700}, reads={"a": frozenset({MTG})})
        window = StageWindow(frozenset({"a", "b"}), frozenset({"held"}))

        # fixed 100; a 1296 and the MTG table 700; b 2300; held 496
        assert stage.planned_bytes(window) == 100 + 1296 + 700 + 2300 + 496
        assert stage.planned_bytes(StageWindow(frozenset(), frozenset())) == 100
        assert stage.budget_bytes == 10_000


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
        assert tiers[DojoUnit("held", DojoPart.TRAIN_TABLES)] is StageTier.PINNED
        assert tiers[DojoUnit("b", DojoPart.TRAIN_TABLES)] is StageTier.PINNED
        assert tiers[DojoUnit("a", DojoPart.HEAD)] is StageTier.DEVICE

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


class TestDeckTables:
    def test_a_table_is_resident_while_a_reading_dojo_is(self) -> None:
        stage = _manager(reads={"a": frozenset({MTG})}, tables={MTG: 10})

        stage.enter(StageWindow(frozenset({"a"}), frozenset()))
        assert stage.tiers()[DeckTableUnit(MTG)] is StageTier.DEVICE
        MOVES.clear()

        stage.enter(StageWindow(frozenset({"b"}), frozenset()))
        assert stage.tiers()[DeckTableUnit(MTG)] is StageTier.PINNED
        # Benched with the dojos, before anything loads
        assert MOVES[:2] == [
            ("a", StageTier.PINNED, ALL_PARTS),
            ("deck:mtg", StageTier.PINNED, frozenset()),
        ]

    def test_switching_tables_benches_the_old_before_loading_the_new(
        self,
    ) -> None:
        reads = {"a": frozenset({MTG}), "b": frozenset({GUNDAM})}
        stage = _manager(reads=reads, tables={MTG: 10, GUNDAM: 10})
        stage.enter(StageWindow(frozenset({"a"}), frozenset()))
        MOVES.clear()

        stage.enter(StageWindow(frozenset({"b"}), frozenset()))

        benched = [move for move in MOVES if move[1] is StageTier.PINNED]
        assert MOVES[: len(benched)] == benched
        assert ("deck:mtg", StageTier.PINNED, frozenset()) in benched
        assert ("deck:gundam", StageTier.DEVICE, frozenset()) in MOVES
        tiers = stage.tiers()
        assert tiers[DeckTableUnit(MTG)] is StageTier.PINNED
        assert tiers[DeckTableUnit(GUNDAM)] is StageTier.DEVICE

    def test_a_held_out_reader_keeps_its_table_resident(self) -> None:
        stage = _manager(reads={"held": frozenset({MTG})}, tables={MTG: 10})

        stage.enter(StageWindow(frozenset({"a"}), frozenset({"held"})))

        assert stage.tiers()[DeckTableUnit(MTG)] is StageTier.DEVICE

    def test_a_table_read_by_two_dojos_counts_once(self) -> None:
        reads = {"a": frozenset({MTG}), "b": frozenset({MTG})}
        # a: 1296; b: 2300; the table: 500
        needed = 100 + 1296 + 2300 + 500
        _manager(needed, reads=reads, tables={MTG: 500}).windows(
            _phase("a", "b"), frozenset()
        )
        with pytest.raises(ValueError, match="deck tables"):
            _manager(needed - 1, reads=reads, tables={MTG: 500}).windows(
                _phase("a", "b"), frozenset()
            )

    def test_a_dojo_reading_a_table_not_built_is_refused(self) -> None:
        reads = {"a": frozenset({GUNDAM, MTG})}
        with pytest.raises(ValueError, match="not built.*'gundam'"):
            _manager(reads=reads, tables={MTG: 10})

    def test_a_built_table_no_dojo_reads_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no dojo reports reading"):
            _manager(reads={"a": frozenset({MTG})}, tables={MTG: 10, GUNDAM: 10})
