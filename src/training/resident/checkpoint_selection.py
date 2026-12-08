"""Checkpoint selection: which swept round becomes a phase's best/.

CheckpointSelection is a Strategy over SelectionEntry (a swept round's
report and its round scores), parsed once from the config's
scoring.selection (selection_of):

- DietLossSelection ("diet_loss", the default): the mean normalized
  VALIDATION loss over the phase's diet dojos (is_new_best), as before.
- ScalarSelection ("mean.<scalar>" or "<game>.<scalar>", a selectable
  scalar: deck AUC, label nearest centroid, effective rank): higher is
  better; a round without a finite value of it never becomes the best,
  so a phase whose every swept round lacks it saves no best/ (logged by
  the trainer).
"""

import math
from typing import Collection, Mapping, NamedTuple, Protocol

from src.evaluation.device_scoring.game_scores import (
    MEAN_PREFIX,
    SelectionScalar,
    selectable_scalar_names,
)
from src.schema.game_id import GameId
from src.training.recording.reports import RoundReport, is_new_best

# The selection name of DietLossSelection
DIET_LOSS = "diet_loss"


class SelectionEntry(NamedTuple):
    """A swept round's report and round scores (empty without scorers)."""

    report: RoundReport
    scores: Mapping[str, float]


class CheckpointSelection(Protocol):
    """Strategy: whether a candidate swept round beats the phase's best."""

    @property
    def name(self) -> str:
        """Its config name (DIET_LOSS or the scalar's).
        Inputs: none. Output: str. Side effects: none. Exceptions: none."""
        ...

    @property
    def scalar(self) -> str | None:
        """The round scalar it reads (None: it reads only the report): the
        run's scorers must be able to give it.
        Inputs: none. Output: str or None. Side effects: none.
        Exceptions: none."""
        ...

    def is_new_best(
        self,
        candidate: SelectionEntry,
        best: SelectionEntry | None,
        dojo_names: tuple[str, ...],
    ) -> bool:
        """Inputs: candidate, best (the phase's so far, or None),
            dojo_names (the phase's diet dojos).
        Output: bool. Side effects: none. Exceptions: none."""
        ...


class DietLossSelection:
    """Satisfies CheckpointSelection: is_new_best over the diet dojos."""

    @property
    def name(self) -> str:
        """See CheckpointSelection: DIET_LOSS.
        Inputs: none. Output: str. Side effects: none. Exceptions: none."""
        return DIET_LOSS

    @property
    def scalar(self) -> str | None:
        """See CheckpointSelection: None.
        Inputs: none. Output: None. Side effects: none. Exceptions: none."""
        return None

    def is_new_best(
        self,
        candidate: SelectionEntry,
        best: SelectionEntry | None,
        dojo_names: tuple[str, ...],
    ) -> bool:
        """See CheckpointSelection: reports.is_new_best on the reports.

        Inputs and output as the protocol. Side effects: none.
        Exceptions: none.

        Example:
            >>> DietLossSelection().is_new_best(entry, None, ("decks",))
            True
        """
        return is_new_best(
            candidate.report, None if best is None else best.report, dojo_names
        )


class ScalarSelection:
    """Satisfies CheckpointSelection: a round scalar, higher is better."""

    def __init__(self, selected: SelectionScalar) -> None:
        """Inputs: selected (a parsed selectable scalar). Output: none.
        Side effects: none. Exceptions: none."""
        self._selected = selected

    @property
    def name(self) -> str:
        """See CheckpointSelection: the scalar's name.
        Inputs: none. Output: str. Side effects: none. Exceptions: none."""
        return self._selected.name

    @property
    def scalar(self) -> str | None:
        """See CheckpointSelection: the scalar's name.
        Inputs: none. Output: str. Side effects: none. Exceptions: none."""
        return self._selected.name

    def is_new_best(
        self,
        candidate: SelectionEntry,
        best: SelectionEntry | None,
        dojo_names: tuple[str, ...],
    ) -> bool:
        """See CheckpointSelection: the candidate has a finite value and
        best has none, or the candidate's is strictly higher.

        Inputs and output as the protocol. Side effects: none.
        Exceptions: none.

        Example:
            >>> ScalarSelection(SelectionScalar(None, "deck_auc.all")).is_new_best(entry, None, ())
            True
        """
        value = self._value_in(candidate)
        if value is None:
            return False
        incumbent = None if best is None else self._value_in(best)
        return incumbent is None or value > incumbent

    def _value_in(self, entry: SelectionEntry) -> float | None:
        """entry's finite value of the scalar, or None.

        Private helper - single caller is is_new_best.
        Inputs: entry. Output: float or None. Side effects: none.
        Exceptions: none.
        """
        value = entry.scores.get(self._selected.name)
        return value if value is not None and math.isfinite(value) else None


def selection_of(
    name: str, games: Collection[GameId], groupings: Collection[str]
) -> CheckpointSelection:
    """A config name -> its selection: DIET_LOSS, or "mean.<scalar>" /
    "<game>.<scalar>" with a selectable scalar of a scored game.

    Inputs: name; games (the scored games); groupings (their label
        groupings).
    Output: CheckpointSelection. Side effects: none.
    Exceptions: ValueError for any other name, listing the choices.

    Example:
        >>> selection_of("mean.deck_auc.all", {GameId.MTG}, ()).name
        'mean.deck_auc.all'
    """
    if name == DIET_LOSS:
        return DietLossSelection()
    selectable = selectable_scalar_names(groupings)
    prefix, _, scalar = name.partition(".")
    game: GameId | None = None
    if name.startswith(MEAN_PREFIX):
        scalar = name[len(MEAN_PREFIX) :]
    else:
        game = next((g for g in games if g.value == prefix), None)
    if scalar not in selectable or (game is None and not name.startswith(MEAN_PREFIX)):
        raise ValueError(
            f"selection {name!r} is neither {DIET_LOSS!r} nor 'mean.' or a scored game "
            f"({sorted(g.value for g in games)}) followed by one of {sorted(selectable)}"
        )
    return ScalarSelection(SelectionScalar(game, scalar))
