"""The resident dojo contract: what the resident trainer and the
StageManager ask of a dojo.

A dojo decides which cards a step needs (an order); the trainer decides
when and how many, assembles them, runs the model and hands the dojo its
slice of the embeddings back for its loss. A dojo never sees another
dojo's cards, and the trainer never sees a dojo's task data.

Card visibility, every dojo: per split, only card rows whose tier is in
holdout.visible_tiers(split); anchors from the split's own tier. Nothing
leaks from a higher tier into a lower one.

Residency: a built dojo's parts (DojoPart) start in host memory
(StageTier.PINNED); the StageManager moves them with move_to. Its head
keeps its Parameter objects for life (moves and resets change their
data in place), so an optimizer registered over them stays bound. Any
of its table parts may be resident as a slice of their examples
(ExampleSlice, in the split's fixed order); that split's orders (TRAIN
and scoring alike) then draw from the slice alone, and slice_bytes
sizes it.
"""

from typing import Iterator, Mapping, NamedTuple, Protocol

import numpy as np
from torch import Tensor, nn

from src.dojos.resident.chain_sources import DojoChains
from src.dojos.resident.orders import (
    CardOrder,
    DojoLoss,
    StepDraws,
    TaskT,
)
from src.dojos.resident.stage_tier import (
    NO_SLICES,
    DojoPart,
    ExampleSlice,
    PartSlices,
    StageTier,
)
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split


class ResidentFootprint(NamedTuple):
    """A built dojo's sizes, from shapes (never measured).

    train_table_bytes, validation_table_bytes, test_table_bytes: each
        split's tables, whole.
    head_parameters: its head's parameter count (0 for no head).
    """

    train_table_bytes: int
    validation_table_bytes: int
    test_table_bytes: int
    head_parameters: int

    def table_bytes(self, part: DojoPart) -> int:
        """A table part's bytes, whole (0 for HEAD: head_parameters
        counts it).

        Inputs: part. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> ResidentFootprint(8, 4, 2, 0).table_bytes(DojoPart.TEST_TABLES)
            2
        """
        match part.table_split:
            case Split.TRAIN:
                return self.train_table_bytes
            case Split.VALIDATION:
                return self.validation_table_bytes
            case Split.TEST:
                return self.test_table_bytes
        return 0


class ResidentDojo(Protocol[TaskT]):
    """A dojo whose every step is device tensors. TaskT is the dojo's own
    per-order task data (CardOrder.task)."""

    @property
    def name(self) -> str:
        """The dojo's unique run name. Inputs: none. Output: str.
        Side effects: none. Exceptions: none."""
        ...

    @property
    def holdout(self) -> HoldoutSpec:
        """The holdout it was built under. Inputs: none.
        Output: HoldoutSpec. Side effects: none. Exceptions: none."""
        ...

    def train_order(self, budget: int, draws: StepDraws) -> CardOrder[TaskT]:
        """One TRAIN step's order (augmentation chain included).

        Inputs: budget (rows the order fills exactly), draws.
        Output: CardOrder with size == budget.
        Side effects: advances draws' generators; host-to-device copies.
        Exceptions: ValueError if the budget cannot hold one example.

        Example:
            >>> dojo.train_order(1024, draws).size
            1024
        """
        ...

    def scoring_orders(
        self, split: Split, budget: int, max_examples: int, draws: StepDraws
    ) -> Iterator[CardOrder[TaskT]]:
        """A split's scoring orders, at most max_examples examples in all,
        each of size budget; task chain only; from the split's resident
        examples (its slice when one is). draws are fixed per (run seed,
        dojo, split), so every round scores the same inputs of the same
        resident examples.

        Inputs: split (not TRAIN), budget, max_examples (>= 1), draws.
        Output: iterator of CardOrder (none if the split has no examples).
        Side effects: advances draws' generators.
        Exceptions: ValueError for TRAIN.

        Example:
            >>> sum(o.examples for o in dojo.scoring_orders(Split.VALIDATION, 1024, 500, draws))
            500
        """
        ...

    def loss(self, embeddings: Tensor, order: CardOrder[TaskT]) -> DojoLoss:
        """The order's loss and baseline.

        Inputs: embeddings (float32 [order.size, D], the order's slice of
            the batch, in its rows' order), order.
        Output: DojoLoss. Side effects: none. Exceptions: none.

        Example:
            >>> dojo.loss(embeddings[start:stop], order).value.shape
            torch.Size([])
        """
        ...

    def head(self) -> nn.Module | None:
        """Its trained head, the same module for life (None for a
        headless dojo). Inputs: none. Output: nn.Module | None.
        Side effects: none. Exceptions: none.

        Example:
            >>> dojo.head() is None
            True
        """
        ...

    def reset_head(self) -> None:
        """Reinitialize its head's parameters in place (same Parameter
        objects, same device); nothing for a headless dojo. The trainer
        then renews the head's optimizer.

        Inputs: none. Output: none. Side effects: overwrites head weights.
        Exceptions: none.

        Example:
            >>> dojo.reset_head()
        """
        ...

    def chains(self) -> DojoChains:
        """The chains its orders' segments use, per segment game and split
        (assembly refuses a TRAIN chain that adds more chunks to a card
        than the run's extra_slots). Inputs: none. Output: DojoChains.
        Side effects: none. Exceptions: none.

        Example:
            >>> dojo.chains().chain_for(GameId.MTG, Split.TRAIN).flat
            (mask, dropout)
        """
        ...

    def deck_sources(self) -> frozenset[DeckSourceId]:
        """The shared deck tables it reads (DojoBuildContext.deck_tables),
        a fact about the built dojo: each is a StageManager unit of its own,
        resident whenever the dojo is, and never in its footprint.
        Inputs: none. Output: frozenset (empty: it reads no decks).
        Side effects: none. Exceptions: none.

        Example:
            >>> dojo.deck_sources()
            frozenset({DeckSourceId(game=<GameId.MTG: 'mtg'>, box='main')})
        """
        ...

    def footprint(self) -> ResidentFootprint:
        """Its sizes (its own tables only; deck tables are units of
        their own). Inputs: none. Output: ResidentFootprint.
        Side effects: none. Exceptions: none.

        Example:
            >>> dojo.footprint().head_parameters
            0
        """
        ...

    def slice_bytes(self, part: DojoPart, example_slice: ExampleSlice) -> int:
        """The bytes a table part holds as example_slice (from shapes).

        Inputs: part (a table part), example_slice (within
            example_count(part.table_split)). Output: int. Side effects: none.
        Exceptions: ValueError for HEAD or a slice outside the split's
            examples.

        Example:
            >>> dojo.slice_bytes(DojoPart.TRAIN_TABLES, ExampleSlice(0, 1000))
            48000
        """
        ...

    def move_to(
        self,
        tier: StageTier,
        parts: frozenset[DojoPart],
        slices: PartSlices = NO_SLICES,
    ) -> None:
        """Move parts to tier. Idempotent (a part already there, as the
        same slice, stays); a table part moving to DEVICE as its slice in
        slices (absent: whole) replaces another resident slice. A head
        moves its parameters' data in place (Module.to), keeping their
        identity. A headless dojo ignores HEAD. The caller sets the
        stream and moves the head's optimizer state.

        Inputs: tier, parts, slices (table parts of parts, to DEVICE).
        Output: none.
        Side effects: copies tensors between host and device.
        Exceptions: ValueError for a slice outside its split's examples,
            or one the move cannot use (tier PINNED, HEAD, or a part not
            in parts); torch.OutOfMemoryError if the device is full.

        Example:
            >>> dojo.move_to(StageTier.DEVICE, frozenset(DojoPart))
        """
        ...

    def example_count(self, split: Split) -> int:
        """Examples on split, whole whatever slice is resident (the diet's
        weights use TRAIN's; slice bounds are checked against it).
        Inputs: split. Output: int >= 0. Side effects: none.
        Exceptions: none.

        Example:
            >>> dojo.example_count(Split.TRAIN)
            48213
        """
        ...

    def card_rows_used(self, split: Split) -> Mapping[GameId, np.ndarray]:
        """Per game it reads, which card snapshot rows its task data
        covers on split (host bool [rows of the game's card snapshot]);
        what derived dojos (misfits) leave out.
        Inputs: split. Output: Mapping game -> bool array.
        Side effects: none. Exceptions: none.

        Example:
            >>> dojo.card_rows_used(Split.TRAIN)[GameId.MTG].sum()
            8021
        """
        ...


def require_scoring_request(split: Split, max_examples: int) -> None:
    """Raise unless a scoring_orders request is valid: split VALIDATION or
    TEST, max_examples >= 1 (every dojo checks before its first order).

    Inputs: split, max_examples. Output: none. Side effects: none.
    Exceptions: ValueError naming the bad input.

    Example:
        >>> require_scoring_request(Split.TRAIN, 10)
        Traceback (most recent call last):
        ValueError: scoring orders are for VALIDATION or TEST, not TRAIN
    """
    if split is Split.TRAIN:
        raise ValueError("scoring orders are for VALIDATION or TEST, not TRAIN")
    if max_examples < 1:
        raise ValueError(f"max_examples must be >= 1, got {max_examples}")
