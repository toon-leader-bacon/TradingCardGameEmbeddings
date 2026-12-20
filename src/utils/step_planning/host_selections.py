"""HostSelection: which of a segment's cards' slots a host mod touches,
in numpy. The protocol the planner's host forms choose slots with; the
selections themselves (rate, count, fixed keys) live in ../chunk_mods/
(planned_selections.py), beside the device forms they match.
"""

from typing import Protocol

import numpy as np

from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks


class HostSelection(Protocol):
    """Strategy: which slots of a segment's cards are chosen."""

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
        """Inputs: cards (every pointer a real slot; absent cards have
            none), shapes (key ids by chunk), generator.
        Output: bool [len(cards.pointers.ids)], one per slot in CSR order.
        Side effects: advances generator. Exceptions: none."""
        ...
