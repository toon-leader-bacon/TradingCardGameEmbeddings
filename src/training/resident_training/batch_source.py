"""BatchSource: all the trainer sees of one diet entry, a (game, positive
kind) pair named "<game>.<kind>".

GroupSource[P] pairs one game's tensors with the sampler and loss of
one positive kind; mypy checks the pairing where P is known (assembly's
match on the source's kind). Past that point the trainer holds sources
of both kinds as BatchSource, three calls per step (draw, features_of,
loss).
"""

import math
from dataclasses import dataclass
from typing import Generic, Protocol

import torch

from src.schema.splits import Split
from src.training.resident_training.game_tensors import GameTensors
from src.training.resident_training.losses import BatchLoss, LossValue
from src.training.resident_training.positive_groups import (
    DeckGroups,
    NeighbourLists,
    P,
)
from src.training.resident_training.sampling import Sampler, SamplerSpec, TrainingBatch


class BatchSource(Protocol):
    """One diet entry, as the trainer uses it."""

    @property
    def name(self) -> str:
        """ "<game>.<kind>", e.g. "mtg.decks". Inputs: none. Output: str.
        Side effects: none. Exceptions: none."""
        ...

    @property
    def weight(self) -> float:
        """The diet weight (>= 0). Inputs: none. Output: float.
        Side effects: none. Exceptions: none."""
        ...

    def draw(self, split: Split, generator: torch.Generator) -> TrainingBatch:
        """One batch of split. Inputs: split (TRAIN or TEST), generator
        (on the source's device). Output: TrainingBatch.
        Side effects: advances generator. Exceptions: none per step."""
        ...

    def features_of(self, batch: TrainingBatch) -> torch.Tensor:
        """The head's input for one of this source's batches: X's row and
        slot for each batch row. Inputs: batch. Output: [B, d] in X's
        storage dtype. Side effects: one gather on the device.
        Exceptions: none per step."""
        ...

    def loss(self, embeddings: torch.Tensor, batch: TrainingBatch) -> LossValue:
        """Score one of this source's batches. Inputs: embeddings [B, D],
        batch. Output: LossValue. Side effects: none beyond autograd.
        Exceptions: none per step."""
        ...


@dataclass(frozen=True, eq=False)
class GroupSource(Generic[P]):
    """Satisfies BatchSource.

    name: "<game>.<kind>". weight: the diet weight, >= 0.
    tensors: the game's X and this source's structures.
    sampler: draws batches from tensors' structures (the same P).
    batch_loss: scores them; bound to tensors' game or game-agnostic.
    """

    name: str
    weight: float
    tensors: GameTensors[P]
    sampler: Sampler[P]
    batch_loss: BatchLoss

    def __post_init__(self) -> None:
        """Refuse a pairing mypy cannot see (rule 2: once, here).

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if weight is negative or not finite; the
            TRAIN or TEST structure has a group of fewer cards than
            sampler.spec.cards_per_group (min_cards_per_group; any group
            count serves any G, groups are drawn with replacement); batch_loss
            is bound to another game's rows (rows.require_same_rows) or
            holds tensors on another device than tensors (X and the
            structures already share one: GameTensors' check).
        """
        name, spec = self.name, self.sampler.spec
        if not 0 <= self.weight < math.inf:
            raise ValueError(
                f"{name}: weight must be finite and >= 0, got {self.weight}"
            )
        # Every split's groups hold at least the sampler's k cards
        for structures in (self.tensors.positives.train, self.tensors.positives.test):
            _require_fits_sampler(name, structures, spec)
        # The loss is bound to this game's rows and device, or to none
        rows = self.tensors.inputs.rows
        bound_rows, bound_device = self.batch_loss.rows, self.batch_loss.device
        if bound_rows is not None:
            rows.require_same_rows(bound_rows, f"{name}'s loss targets")
        features_device = self.tensors.inputs.features.device
        if bound_device is not None and bound_device != features_device:
            raise ValueError(
                f"{name}'s loss holds tensors on {bound_device}, X is on "
                f"{features_device}"
            )

    def draw(self, split: Split, generator: torch.Generator) -> TrainingBatch:
        """See BatchSource: sampler.draw(tensors, split, generator).

        Example:
            >>> source.draw(Split.TRAIN, generator).rows.shape
            torch.Size([512])
        """
        return self.sampler.draw(self.tensors, split, generator)

    def features_of(self, batch: TrainingBatch) -> torch.Tensor:
        """See BatchSource: tensors.inputs.features[rows, variants].

        Example:
            >>> source.features_of(batch).shape
            torch.Size([512, 768])
        """
        return self.tensors.inputs.features[batch.rows, batch.variants]

    def loss(self, embeddings: torch.Tensor, batch: TrainingBatch) -> LossValue:
        """See BatchLoss: batch_loss(embeddings, batch).

        Example:
            >>> source.loss(head(x), batch).loss.backward()
        """
        return self.batch_loss(embeddings, batch)


def _require_fits_sampler(
    name: str, structures: DeckGroups | NeighbourLists, spec: SamplerSpec
) -> None:
    """Private helper - single consumer is GroupSource.__post_init__.

    Inputs: name (the source's), structures (one split's), spec.
    Output: none. Side effects: none.
    Exceptions: ValueError if structures has a group of fewer cards than
        spec.cards_per_group.
    """
    split = structures.split
    if structures.min_cards_per_group < spec.cards_per_group:
        raise ValueError(
            f"{name}: a {split} group holds {structures.min_cards_per_group} "
            f"cards, fewer than cards_per_group {spec.cards_per_group} (built "
            "for another k)"
        )
