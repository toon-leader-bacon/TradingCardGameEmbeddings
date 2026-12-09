"""The two kinds of window: spans of steps in which no unit moves.

A training window trains its diet dojos and keeps the held-out dojos'
scoring parts beside them; a validation window holds scoring parts only
(eval mode, no training step). Their examples never share a batch:
training batches run in train mode, with dropout, and validation must
not. Shared by the StageManager and its staging policies.

A trained dojo may train on a slice of its TRAIN examples (DojoSlice:
an ExampleSlice of its fixed TRAIN order), and a validated dojo may be
scored on a slice of its VALIDATION examples (of its fixed VALIDATION
order). A window names the slices of its sliced dojos; every other dojo
of it is whole. The VALIDATION tables kept beside training are each
dojo's fixed scoring subset (the StageManager's, not the window's).
Policies never name a slice of every example (they try whole first);
the StageManager treats one as whole.
"""

from dataclasses import dataclass
from typing import NamedTuple

from src.dojos.resident.stage_tier import ExampleSlice


class DojoSlice(NamedTuple):
    """A dojo resident as example_slice of a split's examples (the
    window's kind says which split: TRAIN for a training window,
    VALIDATION for a validation window)."""

    dojo: str
    example_slice: ExampleSlice


@dataclass(frozen=True)
class TrainingWindow:
    """Dojos resident for training.

    trained: diet dojos (TRAIN tables, the VALIDATION subset and head
        resident).
    scored: held-out dojos (the VALIDATION subset and head resident;
        validated at round end, never trained).
    train_slices: the trained dojos resident as a TRAIN slice (at most
        one each); the rest are whole.
    """

    trained: frozenset[str]
    scored: frozenset[str]
    train_slices: frozenset[DojoSlice] = frozenset()

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if trained is empty, a dojo is in both
            sets, or a slice names a dojo not trained or twice."""
        if not self.trained:
            raise ValueError("a training window trains at least one dojo")
        both = sorted(self.trained & self.scored)
        if both:
            raise ValueError(f"dojos {both} are both trained and scored")
        _require_slices_of(self.train_slices, self.trained)

    def slice_of(self, dojo: str) -> ExampleSlice | None:
        """dojo's TRAIN slice in this window, or None when whole.

        Inputs: dojo. Output: ExampleSlice or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> window.slice_of("decks.mtg")
            ExampleSlice(start=0, stop=4096)
        """
        return _slice_in(self.train_slices, dojo)

    @property
    def dojos(self) -> frozenset[str]:
        """Every dojo of the window, trained or scored. Inputs: none.
        Output: frozenset. Side effects: none. Exceptions: none."""
        return self.trained | self.scored


@dataclass(frozen=True)
class ValidationWindow:
    """Dojos resident for validation only.

    validated: dojos whose VALIDATION tables and head are resident.
    validation_slices: the validated dojos resident as a VALIDATION
        slice (at most one each); the rest are whole.
    """

    validated: frozenset[str]
    validation_slices: frozenset[DojoSlice] = frozenset()

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if validated is empty, or a slice names a
            dojo not validated or twice."""
        if not self.validated:
            raise ValueError("a validation window validates at least one dojo")
        _require_slices_of(self.validation_slices, self.validated)

    def slice_of(self, dojo: str) -> ExampleSlice | None:
        """dojo's VALIDATION slice in this window, or None when whole.

        Inputs: dojo. Output: ExampleSlice or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> window.slice_of("decks.mtg")
            ExampleSlice(start=0, stop=2000)
        """
        return _slice_in(self.validation_slices, dojo)

    @property
    def dojos(self) -> frozenset[str]:
        """validated. Inputs: none. Output: frozenset. Side effects: none.
        Exceptions: none."""
        return self.validated


StageWindow = TrainingWindow | ValidationWindow


def _slice_in(slices: frozenset[DojoSlice], dojo: str) -> ExampleSlice | None:
    """dojo's slice among slices, or None.

    Private helper - consumers are TrainingWindow.slice_of and
    ValidationWindow.slice_of.
    Inputs: slices, dojo. Output: ExampleSlice or None.
    Side effects: none. Exceptions: none.
    """
    for named in slices:
        if named.dojo == dojo:
            return named.example_slice
    return None


def _require_slices_of(slices: frozenset[DojoSlice], dojos: frozenset[str]) -> None:
    """Raise unless every slice names one of dojos (the window's trained
    or validated), each at most once.

    Private helper - consumers are TrainingWindow.__post_init__ and
    ValidationWindow.__post_init__.
    Inputs: slices, dojos. Output: none. Side effects: none.
    Exceptions: ValueError naming the dojos.
    """
    names = [named.dojo for named in slices]
    outside = sorted(set(names) - dojos)
    if outside:
        raise ValueError(f"slices name dojos the window does not hold: {outside}")
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"dojos {repeated} have more than one slice")
