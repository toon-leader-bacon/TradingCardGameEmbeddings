"""VisibleCards: which run-wide cards a step's lessons may read
(plans/archive/step_program.md, component 2: the holdout is checked per grading
dojo). A step holds one split's examples (TRAIN and VALIDATION never
share a step), so one mask per step: every card whose holdout tier the
split may see. StepBuilder.add_lessons refuses a lesson reading any
other present card (HoldoutRefused); an absent card (the Unknown row,
padding) reads nothing and passes.
"""

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.step_planning.forest_shapes import ForestShapes


class HoldoutRefused(ValueError):
    """A lesson reads a card hidden from its step's split."""


@dataclass(frozen=True, eq=False)
class VisibleCards:
    """split: the step's. mask: bool [run cards], run-wide card indices
    (ForestShapes'), True where split may see the card.

    Example:
        >>> VisibleCards.of_games(Split.TRAIN, masks, shapes).split
        <Split.TRAIN: 'train'>
    """

    split: Split
    mask: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for a mask that is not bool [n]."""
        if self.mask.dtype != np.bool_ or self.mask.ndim != 1:
            raise ValueError(f"a visibility mask is bool [n], got {self.mask.dtype}")

    @classmethod
    def of_games(
        cls, split: Split, masks: Mapping[GameId, np.ndarray], shapes: ForestShapes
    ) -> "VisibleCards":
        """Per game masks (each over its card snapshot rows, as
        CardSnapshot.tier_mask gives for holdout.visible_tiers(split))
        joined in the forest's run-wide card order.

        Inputs: split, masks (one per game of the forest, each bool of
            the game's card count), shapes (the run's forest).
        Output: VisibleCards. Side effects: none.
        Exceptions: ValueError for a missing game, an extra one, or a
            mask of another length.

        Example:
            >>> masks = {g: snapshot.tier_mask(holdout, holdout.visible_tiers(s))}
            >>> VisibleCards.of_games(s, masks, planner.shapes)
        """
        counts = shapes.card_counts
        if set(masks) != set(counts):
            raise ValueError(
                f"visibility masks for {sorted(g.value for g in masks)}, the run's "
                f"games are {sorted(g.value for g in counts)}"
            )
        result = np.zeros(shapes.card_total, dtype=bool)
        for game, count in counts.items():
            mask = masks[game]
            if mask.shape != (count,):
                raise ValueError(
                    f"{game.value}'s visibility mask is {mask.shape}, its cards {count}"
                )
            start = shapes.card_starts[game]
            result[start : start + count] = mask
        return cls(split, result)

    @classmethod
    def every_card(cls, split: Split, shapes: ForestShapes) -> "VisibleCards":
        """Every card visible (a run without a holdout, and tests).

        Inputs: split, shapes. Output: VisibleCards. Side effects: none.
        Exceptions: none.

        Example:
            >>> VisibleCards.every_card(Split.TRAIN, planner.shapes).mask.all()
            True
        """
        return cls(split, np.ones(shapes.card_total, dtype=bool))

    def hidden(self, card_ids: np.ndarray) -> np.ndarray:
        """Which of card_ids are present and hidden (-1, absent, passes).

        Inputs: card_ids (int64 [n], run-wide or -1).
        Output: bool [n]. Side effects: none.
        Exceptions: IndexError for an id past the mask.

        Example:
            >>> visible.hidden(np.array([-1, 7]))
            array([False,  True])
        """
        present = card_ids >= 0
        result = np.zeros(len(card_ids), dtype=bool)
        result[present] = ~self.mask[card_ids[present]]
        return result
