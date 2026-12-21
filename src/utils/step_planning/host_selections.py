"""HostSelection: which of a segment's cards' real slots (weight > 0) a
host mod touches, in numpy. The protocol the planner's host forms choose
slots with: stage-1 ExpandFields, every stage-2 edit and every stage-3
vector mod. The selections themselves (rate, count, one chunk by
chance, key groups, exact fixed keys) live in ../chunk_mods/
(planned_selections.py), built by their specs (chunk_selections.py).
"""

from typing import Protocol

import numpy as np

from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks


class HostSelection(Protocol):
    """Strategy: which real slots of a segment's cards are chosen."""

    @property
    def draws_randomly(self) -> bool:
        """False when chosen() gives the same result for any generator.
        Inputs: none. Output: bool. Side effects: none. Exceptions: none."""
        ...

    def chosen(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> np.ndarray:
        """Inputs: cards (absent cards have no slots), shapes (key ids by
            chunk), generator.
        Output: bool [len(cards.pointers.ids)], one per slot in CSR order,
            never True on a slot of weight 0.
        Side effects: advances generator. Exceptions: none."""
        ...
