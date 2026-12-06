"""StageManager: keeps the device within a VRAM budget and decides what
is resident.

Always resident, never units: X, the model, the encoder optimizer and an
activation reserve (the run's fixed bytes). Units, per dojo (DojoPart):
its TRAIN tables, its scoring tables (VALIDATION and TEST) and its head
with its optimizer state (headless dojos have no head unit); sizes from
ResidentDojo.footprint, never measured. Each shared deck table is a unit
of its own (DeckTable.nbytes), resident whenever a dojo of the window
reads it (deck_sources). A window is the set of dojos resident together:
its diet dojos (every unit) and the run's held-out dojos (scoring tables
and head: scored every round, never trained).

This version plans one window per phase and refuses a phase whose window
does not fit. Several windows and staging the next on a side stream
come later behind the same interface.
"""

from typing import Any, Mapping, NamedTuple

from src.dojos.resident.resident_dojo import ResidentDojo, ResidentFootprint
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable
from src.training.plan import Phase
from src.training.resident.head_optimizers import HeadOptimizers

# A head parameter's own fp32 bytes and its gradient's, beside its
# optimizer state
_PARAMETER_BYTES = 4
_PARAMETER_COPIES = 2

# The parts resident for a dojo that is scored but never trained
_SCORED_PARTS = frozenset({DojoPart.SCORING_TABLES, DojoPart.HEAD})


class DojoUnit(NamedTuple):
    """One unit: a dojo's part."""

    dojo: str
    part: DojoPart


class DeckTableUnit(NamedTuple):
    """One unit: a shared deck table."""

    source: DeckSourceId


StageUnit = DojoUnit | DeckTableUnit


class StageWindow(NamedTuple):
    """The dojos resident together.

    trained: the phase's diet dojos in this window (every part resident).
    scored: the held-out dojos (scoring tables and head resident).
    """

    trained: frozenset[str]
    scored: frozenset[str]


class StageManager:
    """Plans each phase's windows and moves units between tiers."""

    def __init__(
        self,
        budget_bytes: int,
        fixed_bytes: int,
        dojos: Mapping[str, ResidentDojo[Any]],
        heads: HeadOptimizers,
        deck_tables: Mapping[DeckSourceId, DeckTable],
    ) -> None:
        """Inputs: budget_bytes (> 0, the VRAM budget), fixed_bytes (>= 0,
            the always-resident part), dojos (every built dojo, by name,
            all in PINNED, registered with heads), heads (their
            optimizers: the state multiplier, and the state that follows
            a moved head), deck_tables (every table the dojos read,
            DeckTables.built(), all PINNED).
        Output: none (constructor). Side effects: reads each dojo's
            footprint and deck sources.
        Exceptions: ValueError if budget_bytes <= 0, fixed_bytes < 0,
            fixed_bytes exceeds budget_bytes (the run cannot start), a
            dojo is not registered with heads, its footprint's head
            parameters disagree with its registration (a head counted but
            registered headless, or the reverse), it reads a deck source
            deck_tables lacks, or a table in deck_tables has no reader (a
            dojo asked for it but left it out of deck_sources(), so it
            would never be made resident).

        Example:
            >>> stage = StageManager(14 * 2**30, fixed, dojos, heads, deck_tables.built())
        """
        # Validate inputs: the fixed part alone must fit
        _require_fixed_fits(budget_bytes, fixed_bytes)
        self._budget = budget_bytes
        self._fixed = fixed_bytes
        self._dojos = dojos
        self._heads = heads
        self._deck_tables = deck_tables

        # Each dojo unit's size, and which dojos read each deck table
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
        self._tiers = {unit: StageTier.PINNED for unit in self._sizes}

    def windows(
        self, phase: Phase, held_out: frozenset[str]
    ) -> tuple[StageWindow, ...]:
        """phase's windows: here exactly one, the phase's diet dojos and
        the held-out dojos, refused unless it fits the budget beside the
        fixed part.

        Inputs: phase, held_out (the plan's held_out_dojos).
        Output: tuple of one StageWindow.
        Side effects: none.
        Exceptions: ValueError if a name is not a built dojo, or the
            window's units and the fixed part exceed the budget (naming
            the sizes).

        Example:
            >>> stage.windows(plan.phases[0], plan.held_out_dojos)
            (StageWindow(trained=frozenset({'decks.mtg'}), scored=frozenset()),)
        """
        result = StageWindow(frozenset(phase.dojo_names), held_out)

        # Validate: known dojos, and the window fits
        self._require_known(result)
        planned = self.planned_bytes(result)
        if planned > self._budget:
            raise ValueError(
                f"phase {phase.name!r} needs {planned - self._fixed} bytes of units "
                f"(dojo parts and deck tables) beside {self._fixed} fixed, over the "
                f"{self._budget} byte budget; several windows per phase are not "
                "built yet"
            )
        return (result,)

    @property
    def budget_bytes(self) -> int:
        """The VRAM budget. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return self._budget

    def planned_bytes(self, window: StageWindow) -> int:
        """The device bytes window plans for: the fixed part plus every
        unit it makes resident (from shapes; what the budget is checked
        against).

        Inputs: window (of built dojos).
        Output: int bytes.
        Side effects: none.
        Exceptions: ValueError if window names a dojo that is not built.

        Example:
            >>> stage.planned_bytes(window) <= stage.budget_bytes
            True
        """
        self._require_known(window)
        resident = sum(
            self._sizes[unit]
            for unit, tier in self._target_tiers(window).items()
            if tier is StageTier.DEVICE
        )
        return self._fixed + resident

    def enter(self, window: StageWindow) -> None:
        """Make window resident and bench every other unit: every bench
        first, across all dojos (freeing the device), then every load; a
        moved head's optimizer state follows it.

        Inputs: window (one windows() returned).
        Output: none.
        Side effects: moves dojos' parts (ResidentDojo.move_to) and deck
            tables (DeckTable.move_to) on the current stream; updates
            tiers.
        Exceptions: ValueError if window names an unknown dojo;
            torch.OutOfMemoryError from a move.

        Example:
            >>> stage.enter(stage.windows(phase, plan.held_out_dojos)[0])

        If a move raises, tiers keeps the previous window; since move_to
        is idempotent, entering again redoes only what is left.
        """
        self._require_known(window)
        targets = self._target_tiers(window)

        # Bench before load, so the device never holds both windows
        for tier in (StageTier.PINNED, StageTier.DEVICE):
            moving = _moving_units(self._tiers, targets, tier)
            for name, dojo in self._dojos.items():
                parts = frozenset(
                    unit.part
                    for unit in moving
                    if isinstance(unit, DojoUnit) and unit.dojo == name
                )
                if not parts:
                    continue
                dojo.move_to(tier, parts)
                if DojoPart.HEAD in parts:
                    self._heads.move_state_with_head(name)
            for unit in moving:
                if isinstance(unit, DeckTableUnit):
                    self._deck_tables[unit.source].move_to(tier)
        self._tiers = targets

    def tiers(self) -> Mapping[StageUnit, StageTier]:
        """Where every unit is now (for the round record).

        Inputs: none. Output: Mapping (a copy). Side effects: none.
        Exceptions: none.

        Example:
            >>> stage.tiers()[DojoUnit("decks.mtg", DojoPart.TRAIN_TABLES)]
            <StageTier.DEVICE: 'device'>
        """
        return dict(self._tiers)

    def _target_tiers(self, window: StageWindow) -> dict[StageUnit, StageTier]:
        """Every unit's tier inside window: a trained dojo's units on the
        device, a scored dojo's scoring tables and head on the device, a
        deck table on the device when a dojo of either set reads it, the
        rest pinned.

        Private helper - consumers are windows and enter.
        Inputs: window. Output: dict over every unit. Side effects: none.
        Exceptions: none.
        """
        result: dict[StageUnit, StageTier] = {}
        for unit in self._sizes:
            match unit:
                case DojoUnit(dojo, part):
                    resident = dojo in window.trained or (
                        dojo in window.scored and part in _SCORED_PARTS
                    )
                case DeckTableUnit(source):
                    resident = bool(
                        self._readers[source] & (window.trained | window.scored)
                    )
            result[unit] = StageTier.DEVICE if resident else StageTier.PINNED
        return result

    def _require_known(self, window: StageWindow) -> None:
        """Raise unless every dojo window names was given at construction.

        Private helper - consumers are windows and enter.
        Inputs: window. Output: none. Side effects: none.
        Exceptions: ValueError naming the unknown dojos.
        """
        unknown = sorted((window.trained | window.scored) - set(self._dojos))
        if unknown:
            raise ValueError(f"the window names dojos that were not built: {unknown}")


def _require_fixed_fits(budget_bytes: int, fixed_bytes: int) -> None:
    """Raise unless budget_bytes > 0 and 0 <= fixed_bytes <= budget_bytes.

    Private helper - single caller is StageManager.__init__.
    Inputs: budget_bytes, fixed_bytes. Output: none. Side effects: none.
    Exceptions: ValueError naming both sizes.
    """
    if budget_bytes <= 0 or fixed_bytes < 0:
        raise ValueError(
            f"the budget must be > 0 and the fixed part >= 0 bytes, got "
            f"{budget_bytes} and {fixed_bytes}"
        )
    if fixed_bytes > budget_bytes:
        raise ValueError(
            f"the always-resident part ({fixed_bytes} bytes: X, the model, its "
            f"optimizer, the activation reserve) exceeds the {budget_bytes} byte "
            "VRAM budget"
        )


def _require_registered_head(
    name: str, footprint: ResidentFootprint, heads: HeadOptimizers
) -> None:
    """Raise unless name is registered with heads and its footprint counts
    head parameters exactly when it was registered with a head (the HEAD
    unit exists exactly then).

    Private helper - single caller is StageManager.__init__.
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

    Private helper - single caller is StageManager.__init__.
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

    Private helper - single caller is StageManager.__init__.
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

    Private helper - single caller is StageManager.__init__.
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


def _moving_units(
    current: Mapping[StageUnit, StageTier],
    targets: Mapping[StageUnit, StageTier],
    tier: StageTier,
) -> list[StageUnit]:
    """The units that move to tier: their target is tier, they are not
    there now.

    Private helper - single caller is StageManager.enter.
    Inputs: current, targets (both over every unit), tier.
    Output: list of units (empty: nothing moves).
    Side effects: none. Exceptions: none.
    """
    return [
        unit
        for unit, target in targets.items()
        if target is tier and current[unit] is not tier
    ]
