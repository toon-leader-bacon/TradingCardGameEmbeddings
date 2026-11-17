"""GameTensors: one game's X and one source's TRAIN and TEST positive
structures, checked to share a row space and a device.

A game's sources share its one CardInputs; each source has its own
GameTensors around it. Building them from a config is assembly.py's job.
"""

from dataclasses import dataclass
from typing import Generic

import torch

from src.schema.splits import Split
from src.training.resident_training.card_inputs import CardInputs
from src.training.resident_training.positive_groups import P


@dataclass(frozen=True, eq=False)
class SplitPositives(Generic[P]):
    """A source's TRAIN and TEST structures of one kind.

    train: built from TRAIN decks or the TRAIN teacher (split TRAIN).
    test: built from TEST decks or the TEST teacher (split TEST).
    """

    train: P
    test: P

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if train.split is not TRAIN, test.split is
            not TEST, either has no group, the two were built against
            different row spaces, or they sit on different devices."""
        train, test = self.train, self.test
        if train.split is not Split.TRAIN or test.split is not Split.TEST:
            raise ValueError(
                f"want TRAIN and TEST structures, got {train.split} and {test.split}"
            )
        for structures in (train, test):
            if structures.group_count == 0:
                raise ValueError(
                    f"the {structures.split} structures have no group left "
                    f"({structures.dropped} dropped as too small)"
                )
        train.rows.require_same_rows(test.rows, "the TEST structures")
        if train.device != test.device:
            raise ValueError(
                f"TRAIN structures on {train.device}, TEST on {test.device}"
            )

    def moved_to(self, device: torch.device) -> "SplitPositives[P]":
        """Both splits' structures on device. Inputs: device.
        Output: SplitPositives. Side effects: copies the tensors.
        Exceptions: none.

        Example:
            >>> positives.moved_to(torch.device("cuda")).train.device.type
            'cuda'
        """
        return SplitPositives(self.train.moved_to(device), self.test.moved_to(device))


@dataclass(frozen=True, eq=False)
class GameTensors(Generic[P]):
    """Everything a sampler reads for one source: the game's X and the
    source's structures.

    inputs: the game's CardInputs (shared by every source of the game).
    positives: the source's TRAIN and TEST structures.
    """

    inputs: CardInputs
    positives: SplitPositives[P]

    def __post_init__(self) -> None:
        """Rule 2: checked once, here, never per step.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if positives were built against another row
            space than inputs.rows, or sit on another device than
            inputs.features.
        """
        rows, features = self.inputs.rows, self.inputs.features
        rows.require_same_rows(self.positives.train.rows, "the positive structures")
        if self.positives.train.device != features.device:
            raise ValueError(
                f"the positive structures are on {self.positives.train.device}, "
                f"X on {features.device}"
            )

    def positives_for(self, split: Split) -> P:
        """The structures a split's batches draw from.

        Inputs: split (TRAIN or TEST).
        Output: P.
        Side effects: none.
        Exceptions: ValueError for any other split.

        Example:
            >>> tensors.positives_for(Split.TEST).split
            <Split.TEST: 'test'>
        """
        if split is Split.TRAIN:
            return self.positives.train
        if split is Split.TEST:
            return self.positives.test
        raise ValueError(f"a source draws TRAIN or TEST batches, not {split}")
