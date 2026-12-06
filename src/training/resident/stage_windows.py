"""The two kinds of window: spans of steps in which no unit moves.

A training window trains its diet dojos and keeps the held-out dojos'
scoring parts beside them; a validation window holds scoring parts only
(eval mode, no training step). Their examples never share a batch:
training batches run in train mode, with dropout, and validation must
not. Shared by the StageManager and its staging policies.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingWindow:
    """Dojos resident for training.

    trained: diet dojos (TRAIN tables, scoring tables and head resident).
    scored: held-out dojos (scoring tables and head resident; validated at
        round end, never trained).
    """

    trained: frozenset[str]
    scored: frozenset[str]

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if trained is empty or a dojo is in both
            sets."""
        if not self.trained:
            raise ValueError("a training window trains at least one dojo")
        both = sorted(self.trained & self.scored)
        if both:
            raise ValueError(f"dojos {both} are both trained and scored")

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
