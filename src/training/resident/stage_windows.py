"""The two kinds of window: spans of steps in which no unit moves.

A training window trains its diet dojos and keeps the held-out dojos'
scoring parts beside them; a validation window holds scoring parts only
(eval mode, no training step). Their examples never share a batch:
training batches run in train mode, with dropout, and validation must
not. Shared by the StageManager and its staging policies.

A trained dojo may train on a slice of its TRAIN examples (DojoSlice:
an ExampleSlice of its fixed TRAIN order); its scoring tables and head
stay whole. A window names the slices of its sliced dojos; every other
trained dojo is whole. Policies never name a slice of every example
(they try whole first); the StageManager treats one as whole.
"""

from dataclasses import dataclass
from typing import NamedTuple

from src.dojos.resident.stage_tier import ExampleSlice


class DojoSlice(NamedTuple):
    """A trained dojo resident as train_slice of its TRAIN examples."""

    dojo: str
    train_slice: ExampleSlice


@dataclass(frozen=True)
class TrainingWindow:
    """Dojos resident for training.

    trained: diet dojos (TRAIN tables, scoring tables and head resident).
    scored: held-out dojos (scoring tables and head resident; validated at
        round end, never trained).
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
        _require_slices_of_trained(self.train_slices, self.trained)

    def slice_of(self, dojo: str) -> ExampleSlice | None:
        """dojo's TRAIN slice in this window, or None when whole.

        Inputs: dojo. Output: ExampleSlice or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> window.slice_of("decks.mtg")
            ExampleSlice(start=0, stop=4096)
        """
        for named in self.train_slices:
            if named.dojo == dojo:
                return named.train_slice
        return None

    @property
    def dojos(self) -> frozenset[str]:
        """Every dojo of the window, trained or scored. Inputs: none.
        Output: frozenset. Side effects: none. Exceptions: none."""
        return self.trained | self.scored


@dataclass(frozen=True)
class ValidationWindow:
    """Dojos resident for validation only.

    validated: dojos whose scoring tables and head are resident.
    """

    validated: frozenset[str]

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if validated is empty."""
        if not self.validated:
            raise ValueError("a validation window validates at least one dojo")

    @property
    def dojos(self) -> frozenset[str]:
        """validated. Inputs: none. Output: frozenset. Side effects: none.
        Exceptions: none."""
        return self.validated


StageWindow = TrainingWindow | ValidationWindow


def _require_slices_of_trained(
    train_slices: frozenset[DojoSlice], trained: frozenset[str]
) -> None:
    """Raise unless every slice names a trained dojo, each at most once.

    Private helper - single caller is TrainingWindow.__post_init__.
    Inputs: train_slices, trained. Output: none. Side effects: none.
    Exceptions: ValueError naming the dojos.
    """
    names = [named.dojo for named in train_slices]
    untrained = sorted(set(names) - trained)
    if untrained:
        raise ValueError(f"slices name dojos the window does not train: {untrained}")
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"dojos {repeated} have more than one slice")
