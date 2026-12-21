"""The StageManager's units, their sizes, and which units a window makes
resident.

Units, per dojo (DojoPart): its TRAIN tables, its VALIDATION tables and
its head with its optimizer state (headless dojos have no head unit);
sizes from ResidentDojo.footprint, never measured. TEST tables are no
unit: the trainer never scores TEST, so they stay pinned. Each shared
deck table is a unit of its own (DeckTable.nbytes), resident whenever a
dojo of the window reads it (deck_sources).

A table part may be resident as a slice: a SlicedUnit, sized by
ResidentDojo.slice_bytes (a slice of every example is the whole
DojoUnit). A trained dojo's TRAIN slice is its window's; a validated
dojo's VALIDATION slice is its validation window's; beside training,
every dojo's VALIDATION tables are its fixed scoring subset (the first
validation_subset examples of its VALIDATION order). Every unit has a
place (place()): a sliced unit's is its dojo's whole part, so two slices
of one part share it and one replaces the other on the device.
"""

from typing import Any, Iterable, Mapping, NamedTuple

from src.dojos.resident.resident_dojo import ResidentDojo, ResidentFootprint
from src.dojos.resident.stage_tier import DojoPart, ExampleSlice
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable
from src.schema.splits import Split
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.stage_windows import (
    DojoSlice,
    StageWindow,
    TrainingWindow,
    ValidationWindow,
)

# A head parameter's own fp32 bytes and its gradient's, beside its
# optimizer state
_PARAMETER_BYTES = 4
_PARAMETER_COPIES = 2

# The splits whose tables move (TEST's stay pinned), as table parts
_MOVED_SPLITS = (Split.TRAIN, Split.VALIDATION)
_MOVED_TABLES = (DojoPart.TRAIN_TABLES, DojoPart.VALIDATION_TABLES)

# The parts resident for a trained dojo, and for one validated but not trained
_TRAINED_PARTS = frozenset(
    {DojoPart.TRAIN_TABLES, DojoPart.VALIDATION_TABLES, DojoPart.HEAD}
)
_SCORING_PARTS = frozenset({DojoPart.VALIDATION_TABLES, DojoPart.HEAD})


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


class SlicedUnit(NamedTuple):
    """One unit: a dojo's table part as example_slice of its examples."""

    dojo: str
    part: DojoPart
    example_slice: ExampleSlice

    def place(self) -> DojoUnit:
        """Its place on the device: the dojo's whole part.
        Inputs: none. Output: DojoUnit. Side effects: none.
        Exceptions: none.

        Example:
            >>> SlicedUnit("a", DojoPart.TRAIN_TABLES, ExampleSlice(0, 8)).place()
            DojoUnit(dojo='a', part=<DojoPart.TRAIN_TABLES: 'train_tables'>)
        """
        return DojoUnit(self.dojo, self.part)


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


StageUnit = DojoUnit | SlicedUnit | DeckTableUnit


class UnitCatalog:
    """Every unit of a run, its bytes, and the units each window needs."""

    def __init__(
        self,
        dojos: Mapping[str, ResidentDojo[Any, Any]],
        heads: HeadOptimizers,
        deck_tables: Mapping[DeckSourceId, DeckTable],
        validation_subset: int,
    ) -> None:
        """Inputs: dojos (every built dojo, by name), heads (their
            optimizers: the state multiplier), deck_tables (every table
            the dojos read), validation_subset (>= 1: the VALIDATION
            examples per dojo kept beside training).
        Output: none (constructor). Side effects: reads each dojo's
            footprint, deck sources and TRAIN and VALIDATION counts.
        Exceptions: ValueError if validation_subset < 1, a dojo is not
            registered with heads, its footprint's head parameters
            disagree with its registration, it reads a deck source
            deck_tables lacks, or a table in deck_tables has no reader.

        Example:
            >>> catalog = UnitCatalog(dojos, heads, deck_tables.built(), 2000)
        """
        if validation_subset < 1:
            raise ValueError(f"validation_subset must be >= 1, got {validation_subset}")
        self._dojos = dojos
        self._validation_subset = validation_subset
        # Each moved split's examples, by dojo (whole, read once)
        self._examples = {
            split: {name: dojo.example_count(split) for name, dojo in dojos.items()}
            for split in _MOVED_SPLITS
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
        return self._examples[Split.TRAIN]

    def example_count(self, dojo: str, part: DojoPart) -> int:
        """dojo's examples of a moved table part's split, whole (read once,
        at construction).

        Inputs: dojo (built), part (TRAIN_TABLES or VALIDATION_TABLES).
        Output: int. Side effects: none.
        Exceptions: KeyError for an unknown dojo or another part.

        Example:
            >>> catalog.example_count("decks.mtg", DojoPart.VALIDATION_TABLES)
            812
        """
        return self._examples[_moved_split(part)][dojo]

    def validation_subset_of(self, dojo: str) -> ExampleSlice | None:
        """dojo's fixed scoring subset: the first validation_subset
        examples of its VALIDATION order, or None when that is every
        example (whole).

        Inputs: dojo (built). Output: ExampleSlice or None.
        Side effects: none. Exceptions: KeyError for an unknown dojo.

        Example:
            >>> catalog.validation_subset_of("decks.mtg")
            ExampleSlice(start=0, stop=2000)
        """
        count = self._examples[Split.VALIDATION][dojo]
        if count <= self._validation_subset:
            return None
        return ExampleSlice(0, self._validation_subset)

    def units_of(self, window: StageWindow) -> frozenset[StageUnit]:
        """The units window makes resident: a trained dojo's TRAIN tables
        (as the window's slice), VALIDATION subset and head; a scored
        dojo's VALIDATION subset and head; a validated dojo's VALIDATION
        tables (as the window's slice) and head; every deck table a dojo
        of the window reads. A slice of every example is whole.

        Inputs: window. Output: frozenset. Side effects: none.
        Exceptions: ValueError naming the dojos window names that were
            not built.

        Example:
            >>> catalog.units_of(ValidationWindow(frozenset({"decks.mtg"})))
            frozenset({DojoUnit('decks.mtg', <DojoPart.VALIDATION_TABLES: ...>), ...})
        """
        result: set[StageUnit] = set()
        self._require_known(window)

        # Each dojo's parts, its sliced tables as their slices
        match window:
            case TrainingWindow(trained, scored, train_slices):
                result |= self._dojo_units(trained, _TRAINED_PARTS)
                result |= self._dojo_units(scored, _SCORING_PARTS)
                result = self._sliced(result, DojoPart.TRAIN_TABLES, train_slices)
                result = self._sliced(
                    result, DojoPart.VALIDATION_TABLES, self._subsets(window.dojos)
                )
            case ValidationWindow(validated, validation_slices):
                result |= self._dojo_units(validated, _SCORING_PARTS)
                result = self._sliced(
                    result, DojoPart.VALIDATION_TABLES, validation_slices
                )

        # The deck tables any of them reads
        for source, readers in self._readers.items():
            if readers & window.dojos:
                result.add(DeckTableUnit(source))
        return frozenset(result)

    def bytes_of(self, units: Iterable[StageUnit]) -> int:
        """The units' summed bytes (a sliced unit from its dojo's
        slice_bytes). Inputs: units (of this catalog; slices within their
        split's examples). Output: int. Side effects: none.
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

    def _sliced(
        self, units: set[StageUnit], part: DojoPart, slices: Iterable[DojoSlice]
    ) -> set[StageUnit]:
        """units with each sliced dojo's part carrying its slice (whole
        when the slice covers every example of the part's split).

        Private helper - single caller is units_of.
        Inputs: units, part (a table part), slices. Output: set.
        Side effects: none. Exceptions: none.
        """
        result = set(units)
        for named in slices:
            if named.example_slice == ExampleSlice(
                0, self.example_count(named.dojo, part)
            ):
                continue
            result.discard(DojoUnit(named.dojo, part))
            result.add(SlicedUnit(named.dojo, part, named.example_slice))
        return result

    def _subsets(self, dojos: frozenset[str]) -> list[DojoSlice]:
        """The fixed scoring subsets of dojos that are slices.

        Private helper - single caller is units_of.
        Inputs: dojos (built). Output: list of DojoSlice.
        Side effects: none. Exceptions: none.
        """
        result: list[DojoSlice] = []
        for name in dojos:
            subset = self.validation_subset_of(name)
            if subset is not None:
                result.append(DojoSlice(name, subset))
        return result

    def _size_of(self, unit: StageUnit) -> int:
        """unit's bytes: the catalog's for a whole unit, the dojo's
        slice_bytes for a sliced one.

        Private helper - single caller is bytes_of.
        Inputs: unit. Output: int. Side effects: none.
        Exceptions: KeyError for an unknown unit; ValueError for a slice
            outside the dojo's examples.
        """
        if isinstance(unit, SlicedUnit):
            return self._dojos[unit.dojo].slice_bytes(unit.part, unit.example_slice)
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
    dojo: ResidentDojo[Any, Any],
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
    """A dojo's units and their bytes: its TRAIN and VALIDATION tables as
    given (TEST is no unit); its head (if it has one) as parameters times
    4 bytes times (parameter, gradient and state_multiplier optimizer
    tensors).

    Private helper - single caller is UnitCatalog.__init__.
    Inputs: name, footprint, state_multiplier.
    Output: dict of 2 or 3 units. Side effects: none. Exceptions: none.
    """
    result: dict[StageUnit, int] = {
        DojoUnit(name, part): footprint.table_bytes(part) for part in _MOVED_TABLES
    }
    if footprint.head_parameters:
        copies = _PARAMETER_COPIES + state_multiplier
        result[DojoUnit(name, DojoPart.HEAD)] = (
            footprint.head_parameters * _PARAMETER_BYTES * copies
        )
    return result


def _moved_split(part: DojoPart) -> Split:
    """The split of a table part whose tables move.

    Private helper - single caller is UnitCatalog.example_count.
    Inputs: part. Output: Split.
    Side effects: none. Exceptions: KeyError for TEST_TABLES or HEAD.
    """
    split = part.table_split
    if split is None or split not in _MOVED_SPLITS:
        raise KeyError(f"{part.value} tables never move")
    return split
