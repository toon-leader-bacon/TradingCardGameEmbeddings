"""StageManager: keeps the device within a VRAM budget and decides what
is resident.

Always resident, never units: X, the model, the encoder optimizer and an
activation reserve (the run's fixed bytes). Units, per dojo (DojoPart):
its TRAIN tables, its scoring tables (VALIDATION and TEST) and its head
with its optimizer state (headless dojos have no head unit); sizes from
ResidentDojo.footprint, never measured. A window is the set of dojos
resident together: its diet dojos (every unit) and the run's held-out
dojos (scoring tables and head: scored every round, never trained).

This version plans one window per phase and refuses a phase whose window
does not fit. Several windows, staging the next on a side stream, and
deck tables as units of their own come later behind the same interface.
"""

from typing import Any, Mapping, NamedTuple

from src.dojos.resident.resident_dojo import ResidentDojo, ResidentFootprint
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.training.plan import Phase
from src.training.resident.head_optimizers import HeadOptimizers

# A head parameter's own fp32 bytes and its gradient's, beside its
# optimizer state
_PARAMETER_BYTES = 4
_PARAMETER_COPIES = 2

# The parts resident for a dojo that is scored but never trained
_SCORED_PARTS = frozenset({DojoPart.SCORING_TABLES, DojoPart.HEAD})


class StageUnit(NamedTuple):
    """One unit: a dojo's part."""

    dojo: str
    part: DojoPart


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
    ) -> None:
        """Inputs: budget_bytes (> 0, the VRAM budget), fixed_bytes (>= 0,
            the always-resident part), dojos (every built dojo, by name,
            all in PINNED, registered with heads), heads (their
            optimizers: the state multiplier, and the state that follows
            a moved head).
        Output: none (constructor). Side effects: reads each dojo's
            footprint.
        Exceptions: ValueError if budget_bytes <= 0, fixed_bytes < 0,
            fixed_bytes exceeds budget_bytes (the run cannot start), a
            dojo is not registered with heads, or its footprint's head
            parameters disagree with its registration (a head counted but
            registered headless, or the reverse).

        Example:
            >>> stage = StageManager(14 * 2**30, fixed, dojos, heads)
        """
        # Validate inputs: the fixed part alone must fit
        _require_fixed_fits(budget_bytes, fixed_bytes)
        self._budget = budget_bytes
        self._fixed = fixed_bytes
        self._dojos = dojos
        self._heads = heads

        # Each unit's size, and where it is: every unit starts pinned
        self._sizes: dict[StageUnit, int] = {}
        for name, dojo in dojos.items():
            footprint = dojo.footprint()
            _require_registered_head(name, footprint, heads)
            self._sizes.update(_unit_sizes(name, footprint, heads.state_multiplier()))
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
        resident = sum(
            self._sizes[unit]
            for unit, tier in self._target_tiers(result).items()
            if tier is StageTier.DEVICE
        )
        if self._fixed + resident > self._budget:
            raise ValueError(
                f"phase {phase.name!r} needs {resident} bytes of dojo units beside "
                f"{self._fixed} fixed, over the {self._budget} byte budget; "
                "several windows per phase are not built yet"
            )
        return (result,)

    def enter(self, window: StageWindow) -> None:
        """Make window resident and bench every other unit: every bench
        first, across all dojos (freeing the device), then every load; a
        moved head's optimizer state follows it.

        Inputs: window (one windows() returned).
        Output: none.
        Side effects: moves dojos' parts (ResidentDojo.move_to) on the
            current stream; updates tiers.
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
            for name, dojo in self._dojos.items():
                parts = _changed_parts(name, self._tiers, targets, tier)
                if not parts:
                    continue
                dojo.move_to(tier, parts)
                if DojoPart.HEAD in parts:
                    self._heads.move_state_with_head(name)
        self._tiers = targets

    def tiers(self) -> Mapping[StageUnit, StageTier]:
        """Where every unit is now (for the round record).

        Inputs: none. Output: Mapping (a copy). Side effects: none.
        Exceptions: none.

        Example:
            >>> stage.tiers()[StageUnit("decks.mtg", DojoPart.TRAIN_TABLES)]
            <StageTier.DEVICE: 'device'>
        """
        return dict(self._tiers)

    def _target_tiers(self, window: StageWindow) -> dict[StageUnit, StageTier]:
        """Every unit's tier inside window: a trained dojo's units on the
        device, a scored dojo's scoring tables and head on the device, the
        rest pinned.

        Private helper - consumers are windows and enter.
        Inputs: window. Output: dict over every unit. Side effects: none.
        Exceptions: none.
        """
        result: dict[StageUnit, StageTier] = {}
        for unit in self._sizes:
            resident = unit.dojo in window.trained or (
                unit.dojo in window.scored and unit.part in _SCORED_PARTS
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
    result = {
        StageUnit(name, DojoPart.TRAIN_TABLES): footprint.train_table_bytes,
        StageUnit(name, DojoPart.SCORING_TABLES): footprint.scoring_table_bytes,
    }
    if footprint.head_parameters:
        copies = _PARAMETER_COPIES + state_multiplier
        result[StageUnit(name, DojoPart.HEAD)] = (
            footprint.head_parameters * _PARAMETER_BYTES * copies
        )
    return result


def _changed_parts(
    name: str,
    current: Mapping[StageUnit, StageTier],
    targets: Mapping[StageUnit, StageTier],
    tier: StageTier,
) -> frozenset[DojoPart]:
    """name's parts that move to tier: target tier, not there now.

    Private helper - single caller is StageManager.enter.
    Inputs: name, current, targets (both over every unit), tier.
    Output: frozenset of DojoPart (empty: nothing moves).
    Side effects: none. Exceptions: none.
    """
    return frozenset(
        unit.part
        for unit, target in targets.items()
        if unit.dojo == name and target is tier and current[unit] is not tier
    )
