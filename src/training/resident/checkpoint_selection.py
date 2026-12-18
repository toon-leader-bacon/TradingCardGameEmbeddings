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

from dataclasses import dataclass
from typing import Collection, Mapping, NamedTuple, Protocol

from src.evaluation.device_scoring.game_scores import (
    SelectionScalar,
    selectable_scalar_names,
)
from src.schema.game_id import GameId
from src.training.recording.reports import RoundReport, is_new_best

# The selection name of DietLossSelection
DIET_LOSS = "diet_loss"


class SelectionEntry(NamedTuple):
    """A swept round's report and round scores (empty without scorers).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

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


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class ScalarSelection:
    """Satisfies CheckpointSelection: a round scalar, higher is better.

    selected: the parsed selectable scalar.
    """

    selected: SelectionScalar

    @property
    def name(self) -> str:
        """See CheckpointSelection: the scalar's name.
        Inputs: none. Output: str. Side effects: none. Exceptions: none."""
        return self.selected.name

    @property
    def scalar(self) -> str | None:
        """See CheckpointSelection: the scalar's name.
        Inputs: none. Output: str. Side effects: none. Exceptions: none."""
        return self.selected.name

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
        value = self.selected.value_in(candidate.scores)
        if value is None:
            return False
        incumbent = None if best is None else self.selected.value_in(best.scores)
        return incumbent is None or value > incumbent


def selection_of(
    name: str, groupings: Mapping[GameId, Collection[str]]
) -> CheckpointSelection:
    """A config name -> its selection: DIET_LOSS, "<game>.<scalar>" with a
    selectable scalar of that scored game (its own label groupings), or
    "mean.<scalar>" with one of any scored game.

    Inputs: name; groupings (every scored game -> its label groupings).
    Output: CheckpointSelection. Side effects: none.
    Exceptions: ValueError for any other name, listing the choices.

    Example:
        >>> selection_of("mean.deck_auc.all", {GameId.MTG: ()}).name
        'mean.deck_auc.all'
    """
    if name == DIET_LOSS:
        return DietLossSelection()
    try:
        selected = SelectionScalar.parsed(name, groupings)
    except ValueError as error:
        raise ValueError(f"selection: {error}, or {DIET_LOSS!r}") from None

    # The scalar: selectable for the named game, or for some game
    if selected.game is None:
        own: Collection[str] = {g for game in groupings for g in groupings[game]}
    else:
        own = groupings[selected.game]
    selectable = selectable_scalar_names(own)
    if selected.scalar not in selectable:
        raise ValueError(
            f"selection {name!r}: {selected.scalar!r} is not one of {sorted(selectable)}"
        )
    return ScalarSelection(selected)
