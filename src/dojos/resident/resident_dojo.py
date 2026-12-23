"""The resident dojo contract: what the resident trainer and the
StageManager ask of a dojo.

A dojo decides which cards a step needs (its drafter's candidates); the
planner decides how many fit, the trainer assembles them, runs the model
and hands the dojo the step's embeddings back for its task loss. A dojo never sees another
dojo's cards, and the trainer never sees a dojo's task data.

Card visibility, every dojo: per split, only card rows whose tier is in
holdout.visible_tiers(split); anchors from the split's own tier. Nothing
leaks from a higher tier into a lower one.

Residency: a built dojo's parts (DojoPart) start in host memory
(StageTier.PINNED); the StageManager moves them with move_to. Its head
keeps its Parameter objects for life (moves and resets change their
data in place), so an optimizer registered over them stays bound. Any
of its table parts may be resident as a slice of their examples
(ExampleSlice, in the split's fixed order); that split's passes (TRAIN
and scoring alike, through drafter_view) then draw from the slice
alone, and slice_bytes sizes it.
"""

from typing import Mapping, NamedTuple, Protocol

import numpy as np
from torch import nn

from src.dojos.resident.dojo_chains import DojoChains
from src.dojos.resident.planned_dojo import DraftT, PlannedDojo, TaskT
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


class ResidentDojo(PlannedDojo[TaskT, DraftT], Protocol):
    """A dojo the resident trainer runs: planned by the step planner
    (PlannedDojo: its drafter, view, device task and task loss; TaskT its
    device task data, DraftT its host draft) and staged by the
    StageManager (the members below)."""

    @property
    def holdout(self) -> HoldoutSpec:
        """The holdout it was built under. Inputs: none.
        Output: HoldoutSpec. Side effects: none. Exceptions: none."""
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
        """The chains its steps' segments use, per segment game and split
        (assembly refuses a dojo whose smallest step's cards, at its
        chains' widest, cannot fit the run's slot budget). Inputs: none. Output: DojoChains.
        Side effects: none. Exceptions: none.

        Example:
            >>> dojo.chains().chain_for(GameId.MTG, Split.TRAIN).pointer_mods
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
