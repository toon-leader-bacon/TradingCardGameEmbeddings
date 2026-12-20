"""The host forms of the chunk selections (HostSelection,
../step_planning/host_selections.py): PlannedRateSelection,
PlannedCountSelection and PlannedKeySelection (fixed keys, exact: no
subtree widening). Each draws on numpy from the caller's generator; its
distribution matches the device selection's (chunk_selections.py), not
its draws. Deck key groups and subtree widening come with stage 2
(plans/step_planner.md, slice 2d).
"""

from dataclasses import dataclass
from typing import Mapping, Protocol

import numpy as np

from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.host_selections import HostSelection


class PlannedSelectionSpec(Protocol):
    """A selection spec with a host form."""

    def planned(self, tables: ChunkTables) -> HostSelection:
        """Its host form over the run's tables (built once per run).

        Inputs: tables. Output: HostSelection. Side effects: none.
        Exceptions: ValueError if it cannot select in tables' run.
        """
        ...


@dataclass(frozen=True)
class PlannedRateSelection:
    """Each slot independently, with chance rate (RateSelection's form).

    rate: in [0, 1] (RateSelection checks it).
    """

    rate: float

    @property
    def draws_randomly(self) -> bool:
        """As HostSelection: a rate of 0 or 1 chooses nothing or all."""
        return 0.0 < self.rate < 1.0

    def chosen(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> np.ndarray:
        """As HostSelection.chosen.

        Example:
            >>> PlannedRateSelection(0.5).chosen(cards, shapes, generator).mean()
        """
        return generator.random(len(cards.pointers.ids)) < self.rate


@dataclass(frozen=True)
class PlannedCountSelection:
    """Per card, a count uniform in [low, high], then that many of its
    slots at random, all of them when it has fewer (CountSelection's
    form; drawn for every card, absent ones included).

    low, high: 0 <= low <= high (CountSelection checks them).
    """

    low: int
    high: int

    @property
    def draws_randomly(self) -> bool:
        """As HostSelection: a count of 0 chooses nothing."""
        return self.high > 0

    def chosen(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> np.ndarray:
        """As HostSelection.chosen: each slot's rank in a random order of
        its card's slots, kept below the card's count.

        Example:
            >>> PlannedCountSelection(1, 1).chosen(cards, shapes, generator).sum()
        """
        pointers = cards.pointers
        counts = generator.integers(self.low, self.high + 1, cards.card_count)
        ranks = _random_ranks(pointers.owners(), pointers.offsets, generator)
        return ranks < counts[pointers.owners()]


@dataclass(frozen=True, eq=False)
class PlannedKeySelection:
    """Per game, the slots whose key is one of its fixed keys, exactly
    (FixedKeysSpec's form, unwidened: a descendant key is not chosen).
    A game it does not name has nothing chosen.

    keys: game -> bool [K], registry ids chosen (NO_KEY, id 0, never).
    """

    keys: Mapping[GameId, np.ndarray]

    @property
    def draws_randomly(self) -> bool:
        """As HostSelection: False (a fixed choice)."""
        return False

    def chosen(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> np.ndarray:
        """As HostSelection.chosen (draws nothing).

        Example:
            >>> selection.chosen(cards, shapes, generator).any()
        """
        ids = cards.pointers.ids
        keys = self.keys.get(cards.game)
        if keys is None:
            return np.zeros(len(ids), dtype=bool)
        return keys[shapes.chunk_key_ids[ids]]


def _random_ranks(
    owners: np.ndarray, offsets: np.ndarray, generator: np.random.Generator
) -> np.ndarray:
    """Each slot's rank (0 first) in a random order of its card's slots.

    Private helper - single consumer is PlannedCountSelection.chosen.
    Inputs: owners (int64 [slots], each slot's card, non-decreasing),
        offsets (int64 [cards + 1]), generator.
    Output: int64 [slots]. Side effects: advances generator.
    Exceptions: none.
    """
    scores = generator.random(len(owners))

    # Sort by card, then score; a slot's rank is its place in its card
    order = np.lexsort((scores, owners))
    result = np.empty(len(owners), dtype=np.int64)
    result[order] = np.arange(len(owners)) - offsets[owners[order]]
    return result
