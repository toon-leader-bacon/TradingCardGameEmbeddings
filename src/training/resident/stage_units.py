"""The StageManager's units, their sizes, and which units a window makes
resident.

Units, per dojo (DojoPart): its TRAIN tables, its scoring tables
(VALIDATION and TEST) and its head with its optimizer state (headless
dojos have no head unit); sizes from ResidentDojo.footprint, never
measured. Each shared deck table is a unit of its own (DeckTable.nbytes),
resident whenever a dojo of the window reads it (deck_sources).

A trained dojo's TRAIN tables may be resident as a slice: a
SlicedTrainUnit, sized by ResidentDojo.train_slice_bytes (a slice of
every example is the whole DojoUnit). Every unit has a place (place()):
a sliced unit's is its dojo's whole TRAIN unit, so two slices of one
dojo's tables share it and one replaces the other on the device.
"""

from typing import Any, Iterable, Mapping, NamedTuple

from src.dojos.resident.resident_dojo import ResidentDojo, ResidentFootprint
from src.dojos.resident.stage_tier import DojoPart, ExampleSlice
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable
from src.schema.splits import Split
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.stage_windows import (
    StageWindow,
    TrainingWindow,
    ValidationWindow,
)

# A head parameter's own fp32 bytes and its gradient's, beside its
# optimizer state
_PARAMETER_BYTES = 4
_PARAMETER_COPIES = 2

# The parts resident for a dojo that is validated but not trained
_SCORING_PARTS = frozenset({DojoPart.SCORING_TABLES, DojoPart.HEAD})


class DojoUnit(NamedTuple):
    """One unit: a dojo's part, whole."""

    dojo: str
    part: DojoPart

    def place(self) -> "DojoUnit":
        """Its place on the device: itself.
        Inputs: none. Output: DojoUnit. Side effects: none.
        Exceptions: none.

        Example:
            >>> DojoUnit("a", DojoPart.HEAD).place()
            DojoUnit(dojo='a', part=<DojoPart.HEAD: 'head'>)
        """
        return self


class SlicedTrainUnit(NamedTuple):
    """One unit: a dojo's TRAIN tables as train_slice of their examples."""

    dojo: str
    train_slice: ExampleSlice

    def place(self) -> DojoUnit:
        """Its place on the device: the dojo's whole TRAIN unit.
        Inputs: none. Output: DojoUnit. Side effects: none.
        Exceptions: none.

        Example:
            >>> SlicedTrainUnit("a", ExampleSlice(0, 8)).place()
            DojoUnit(dojo='a', part=<DojoPart.TRAIN_TABLES: 'train_tables'>)
        """
        return DojoUnit(self.dojo, DojoPart.TRAIN_TABLES)


class DeckTableUnit(NamedTuple):
    """One unit: a shared deck table."""

    source: DeckSourceId

    def place(self) -> "DeckTableUnit":
        """Its place on the device: itself.
        Inputs: none. Output: DeckTableUnit. Side effects: none.
        Exceptions: none.

        Example:
            >>> DeckTableUnit(source).place() == DeckTableUnit(source)
            True
        """
        return self


StageUnit = DojoUnit | SlicedTrainUnit | DeckTableUnit


class UnitCatalog:
    """Every unit of a run, its bytes, and the units each window needs."""

    def __init__(
        self,
        dojos: Mapping[str, ResidentDojo[Any]],
        heads: HeadOptimizers,
        deck_tables: Mapping[DeckSourceId, DeckTable],
    ) -> None:
        """Inputs: dojos (every built dojo, by name), heads (their
            optimizers: the state multiplier), deck_tables (every table
            the dojos read).
        Output: none (constructor). Side effects: reads each dojo's
            footprint and deck sources.
        Exceptions: ValueError if a dojo is not registered with heads, its
            footprint's head parameters disagree with its registration, it
            reads a deck source deck_tables lacks, or a table in
            deck_tables has no reader.

        Example:
            >>> catalog = UnitCatalog(dojos, heads, deck_tables.built())
        """
        self._dojos = dojos
        self._train_examples = {
            name: dojo.example_count(Split.TRAIN) for name, dojo in dojos.items()
        }
        # Each unit's size, and which dojos read each deck table
        self._sizes: dict[StageUnit, int] = {}
        self._readers: dict[DeckSourceId, set[str]] = {s: set() for s in deck_tables}
        for name, dojo in dojos.items():
            footprint = dojo.footprint()
            _require_registered_head(name, footprint, heads)
            self._sizes.update(_unit_sizes(name, footprint, heads.state_multiplier()))
            for source in _checked_deck_sources(name, dojo, deck_tables):
                self._readers[source].add(name)

        # Every table is read by some dojo; each table's size
        _require_every_table_read(self._readers)
        for source, table in deck_tables.items():
            self._sizes[DeckTableUnit(source)] = table.nbytes()

    def units(self) -> frozenset[StageUnit]:
        """Every place: every unit, whole. Inputs: none. Output: frozenset.
        Side effects: none. Exceptions: none.

        Example:
            >>> DojoUnit("decks.mtg", DojoPart.HEAD) in catalog.units()
            True
        """
        return frozenset(self._sizes)

    def train_examples(self) -> Mapping[str, int]:
        """Each dojo's TRAIN examples, whole (read once, at construction).
        Inputs: none. Output: Mapping (read-only use). Side effects: none.
        Exceptions: none.

        Example:
            >>> catalog.train_examples()["decks.mtg"]
            7800
        """
        return self._train_examples

    def units_of(self, window: StageWindow) -> frozenset[StageUnit]:
        """The units window makes resident: every unit of a trained dojo
        (its TRAIN tables as the window's slice, whole when the slice
        covers every example); the scoring tables and head of a scored or
        validated dojo; every deck table a dojo of the window reads.

        Inputs: window. Output: frozenset. Side effects: none.
        Exceptions: ValueError naming the dojos window names that were
            not built.

        Example:
            >>> catalog.units_of(ValidationWindow(frozenset({"decks.mtg"})))
            frozenset({DojoUnit('decks.mtg', <DojoPart.SCORING_TABLES: ...>), ...})
        """
        result: set[StageUnit] = set()
        self._require_known(window)

        # Each dojo's parts: all when trained, the scoring parts otherwise
        match window:
            case TrainingWindow(trained, scored):
                result |= self._dojo_units(trained, frozenset(DojoPart))
                result |= self._dojo_units(scored, _SCORING_PARTS)
                result = self._sliced(result, window)
            case ValidationWindow(validated):
                result |= self._dojo_units(validated, _SCORING_PARTS)

        # The deck tables any of them reads
        for source, readers in self._readers.items():
            if readers & window.dojos:
                result.add(DeckTableUnit(source))
        return frozenset(result)

    def bytes_of(self, units: Iterable[StageUnit]) -> int:
        """The units' summed bytes (a sliced unit from its dojo's
        train_slice_bytes). Inputs: units (of this catalog; slices within
        their dojo's TRAIN examples). Output: int. Side effects: none.
        Exceptions: KeyError for a unit not in the catalog; ValueError for
        a slice outside its dojo's examples.

        Example:
            >>> catalog.bytes_of(catalog.units_of(window))
            1200
        """
        return sum(self._size_of(unit) for unit in units)

    def _dojo_units(
        self, names: frozenset[str], parts: frozenset[DojoPart]
    ) -> set[StageUnit]:
        """The units of names' parts that exist (a headless dojo has no
        HEAD unit).

        Private helper - single caller is units_of.
        Inputs: names, parts. Output: set. Side effects: none.
        Exceptions: none.
        """
        candidates = (DojoUnit(name, part) for name in names for part in parts)
        return {unit for unit in candidates if unit in self._sizes}

    def _sliced(self, units: set[StageUnit], window: TrainingWindow) -> set[StageUnit]:
        """units with each sliced dojo's TRAIN unit carrying its window
        slice (whole when the slice covers every TRAIN example).

        Private helper - single caller is units_of.
        Inputs: units, window. Output: set. Side effects: none.
        Exceptions: none.
        """
        result = set(units)
        for named in window.train_slices:
            if named.train_slice == ExampleSlice(0, self._train_examples[named.dojo]):
                continue
            result.discard(DojoUnit(named.dojo, DojoPart.TRAIN_TABLES))
            result.add(SlicedTrainUnit(named.dojo, named.train_slice))
        return result

    def _size_of(self, unit: StageUnit) -> int:
        """unit's bytes: the catalog's for a whole unit, the dojo's
        train_slice_bytes for a sliced one.

        Private helper - single caller is bytes_of.
        Inputs: unit. Output: int. Side effects: none.
        Exceptions: KeyError for an unknown unit; ValueError for a slice
            outside the dojo's examples.
        """
        if isinstance(unit, SlicedTrainUnit):
            return self._dojos[unit.dojo].train_slice_bytes(unit.train_slice)
        return self._sizes[unit]

    def _require_known(self, window: StageWindow) -> None:
        """Raise unless every dojo window names was given at construction.

        Private helper - single caller is units_of.
        Inputs: window. Output: none. Side effects: none.
        Exceptions: ValueError naming the unknown dojos.
        """
        unknown = sorted(window.dojos - set(self._dojos))
        if unknown:
            raise ValueError(f"the window names dojos that were not built: {unknown}")


def _require_registered_head(
    name: str, footprint: ResidentFootprint, heads: HeadOptimizers
) -> None:
    """Raise unless name is registered with heads and its footprint counts
    head parameters exactly when it was registered with a head (the HEAD
    unit exists exactly then).

    Private helper - single caller is UnitCatalog.__init__.
    Inputs: name, footprint, heads. Output: none. Side effects: none.
    Exceptions: ValueError naming the dojo.
    """
    try:
        headed = heads.optimizer_of(name) is not None
    except KeyError:
        raise ValueError(
            f"dojo {name!r} is not registered with the head optimizers"
        ) from None
    if headed != (footprint.head_parameters > 0):
        raise ValueError(
            f"dojo {name!r} reports {footprint.head_parameters} head parameters "
            f"but was registered {'with' if headed else 'without'} a head"
        )


def _checked_deck_sources(
    name: str,
    dojo: ResidentDojo[Any],
    deck_tables: Mapping[DeckSourceId, DeckTable],
) -> frozenset[DeckSourceId]:
    """dojo's deck sources, each refused unless deck_tables has it.

    Private helper - single caller is UnitCatalog.__init__.
    Inputs: name, dojo, deck_tables. Output: frozenset.
    Side effects: none.
    Exceptions: ValueError naming the dojo and the missing sources.
    """
    result = dojo.deck_sources()
    missing = sorted(source.label() for source in result - set(deck_tables))
    if missing:
        raise ValueError(
            f"dojo {name!r} reads deck tables that were not built: {missing}; a "
            "dojo asks DojoBuildContext.deck_tables for every table it reads"
        )
    return result


def _require_every_table_read(readers: Mapping[DeckSourceId, set[str]]) -> None:
    """Raise unless every deck table has at least one reading dojo.

    Private helper - single caller is UnitCatalog.__init__.
    Inputs: readers (by source, the dojos naming it in deck_sources()).
    Output: none. Side effects: none.
    Exceptions: ValueError naming the unread sources.
    """
    unread = sorted(source.label() for source, names in readers.items() if not names)
    if unread:
        raise ValueError(
            f"deck tables {unread} were built but no dojo reports reading them in "
            "deck_sources(), so they would never be made resident"
        )


def _unit_sizes(
    name: str, footprint: ResidentFootprint, state_multiplier: int
) -> dict[StageUnit, int]:
    """A dojo's units and their bytes: its tables as given; its head (if
    it has one) as parameters times 4 bytes times (parameter, gradient
    and state_multiplier optimizer tensors).

    Private helper - single caller is UnitCatalog.__init__.
    Inputs: name, footprint, state_multiplier.
    Output: dict of 2 or 3 units. Side effects: none. Exceptions: none.
    """
    result: dict[StageUnit, int] = {
        DojoUnit(name, DojoPart.TRAIN_TABLES): footprint.train_table_bytes,
        DojoUnit(name, DojoPart.SCORING_TABLES): footprint.scoring_table_bytes,
    }
    if footprint.head_parameters:
        copies = _PARAMETER_COPIES + state_multiplier
        result[DojoUnit(name, DojoPart.HEAD)] = (
            footprint.head_parameters * _PARAMETER_BYTES * copies
        )
    return result
