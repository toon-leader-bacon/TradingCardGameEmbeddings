"""ContrastiveSettings: the run-wide settings of every contrastive dojo's
loss (the run config's top-level `contrastive:` section).

    contrastive:                     # optional; every key optional
      temperature: 0.07              # the starting softmax temperature
      learnable_temperature: false   # true: learn it, CLIP's logit_scale
      min_temperature: 0.01          # a learned one's floor (scale <= 100)

Each dojo builds its own modules from these, so a learned temperature is
per dojo and trains, moves and resets as that dojo's head.
"""

import math
from dataclasses import dataclass

from src.dojos.contrastive.contrastive_loss import ContrastiveTemperature


@dataclass(frozen=True)
class ContrastiveSettings:
    """How every contrastive dojo's loss scores its batches.

    temperature: the softmax temperature (fixed), or a learned one's
        starting value. 0.07, CLIP's, by default: today's behaviour.
    learnable_temperature: learn the temperature as the dojo's head (see
        ContrastiveTemperature). The head's learning rate and AdamW weight
        decay apply to its log scale.
    min_temperature: the floor a learned temperature is clamped to.
    """

    temperature: float = 0.07
    learnable_temperature: bool = False
    min_temperature: float = 0.01

    def __post_init__(self) -> None:
        """Validate: 0 < min_temperature <= temperature, both finite.

        Inputs: the fields. Output: none. Side effects: none.
        Exceptions: ValueError otherwise.
        """
        if not (0.0 < self.min_temperature <= self.temperature < math.inf):
            raise ValueError(
                "contrastive needs 0 < min_temperature <= temperature, got "
                f"{self.min_temperature} and {self.temperature}"
            )

    def build_temperature(self) -> ContrastiveTemperature:
        """A fresh temperature module for one dojo.

        Inputs: none. Output: ContrastiveTemperature (a new one per call,
            so no two dojos share a learned temperature).
        Side effects: none. Exceptions: none.

        Example:
            >>> ContrastiveSettings().build_temperature().current()
            0.07
        """
        return ContrastiveTemperature(
            self.temperature, self.learnable_temperature, self.min_temperature
        )
