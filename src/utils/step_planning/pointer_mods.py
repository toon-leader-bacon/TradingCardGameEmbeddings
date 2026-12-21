"""HostPointerMod: a stage-2 mod's host form, the protocol the step
planner runs after stage 1 and the cut. It edits ids and weights and
keeps each card's slots; the forms (mask, drop, subtree mask, shuffle)
live in ../chunk_mods/ (planned_pointer_mods.py), beside their device
mods.
"""

from typing import Protocol

import numpy as np

from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks


class HostPointerMod(Protocol):
    """Strategy: one stage-2 edit of a segment's cards."""

    @property
    def draws_randomly(self) -> bool:
        """False when applied_to() gives the same result for any
        generator.
        Inputs: none. Output: bool. Side effects: none. Exceptions: none."""
        ...

    def applied_to(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> HostCardChunks:
        """Inputs: cards (after stage 1 and any earlier stage-2 mod),
            shapes, generator.
        Output: a new HostCardChunks, every card keeping its slot count
            (the planner refuses another).
        Side effects: advances generator. Exceptions: none."""
        ...
