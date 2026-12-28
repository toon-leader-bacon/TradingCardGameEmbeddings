"""What a contrastive dojo's positives come from (PositiveSource) and what
one host draw gives (HostBlock).

Every source's host half (HostPositives, from host_positives()) draws
the same shape, a [n, k] block of one game's card rows, each block row
one example, for given example ids from a numpy Generator
(host_draws.py), so a style never branches on its source. Which pairs inside a block row are
positive comes from the source's layout (PositiveLayout): a clique
(decks, self pairs: every pair of a block row) or a star (teacher
neighbours: column 0 is the anchor, only anchor-neighbour pairs). k is
fixed when the source is built (a deck source drops decks with fewer
than k visible entries then); the spec requires k >= 2. A block may
carry per-row positive weights and the source's membership ids (decks:
the deck ids) for a source that answers ExampleMembership (odd one
out's intruder check). Teacher-KL's target vectors stay on the device
(device_targets), gathered by card row.

Sources hold their own per-split tables (SplitTensors, split_tensors.py)
and report the shared deck tables they read; neither the style nor the
trainer sees them.
"""

from enum import StrEnum
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np
from torch import Tensor

from src.dojos.resident.resident_dojo import ResidentFootprint
from src.dojos.resident.stage_tier import (
    NO_SLICES,
    DojoPart,
    ExampleSlice,
    PartSlices,
    StageTier,
)
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.splits import Split


class PositiveLayout(StrEnum):
    """Which pairs of a block row are positive.

    CLIQUE: every pair (decks, self pairs).
    STAR: column 0 is the anchor; only anchor-neighbour pairs (both
        directions); neighbour-neighbour pairs are neither positive nor
        negative (teacher neighbours).
    """

    CLIQUE = "clique"
    STAR = "star"


class HostBlock(NamedTuple):
    """One host draw: a block row per example, in the order asked.

    rows: int64 [n, k], card snapshot rows of the source's game (never
        the Unknown sentinel).
    weights: float32 [n, k] or None (all 1): each row's positive weight.
    membership_ids: int64 [n] or None: each example's id in its
        source's HostMembership numbering (decks: DeckTable deck ids;
        set exactly when the source is an ExampleMembership).
    """

    rows: np.ndarray
    weights: np.ndarray | None = None
    membership_ids: np.ndarray | None = None


class HostPositives(Protocol):
    """A positive source's host half: host arrays only (picklable; never
    a device tensor or generator)."""

    @property
    def game(self) -> GameId:
        """As PositiveSource.game. Inputs: none. Output: GameId.
        Side effects: none. Exceptions: none.

        Example:
            >>> host.game
            <GameId.MTG: 'mtg'>
        """
        ...

    @property
    def layout(self) -> PositiveLayout:
        """As PositiveSource.layout. Inputs: none. Output: PositiveLayout.
        Side effects: none. Exceptions: none.

        Example:
            >>> host.layout
            <PositiveLayout.CLIQUE: 'clique'>
        """
        ...

    @property
    def per_group(self) -> int:
        """k. Inputs: none. Output: int. Side effects: none.
        Exceptions: none.

        Example:
            >>> host.per_group
            2
        """
        ...

    def example_count(self, split: Split) -> int:
        """split's examples, whole (as PositiveSource.example_count).
        Inputs: split. Output: int >= 0. Side effects: none.
        Exceptions: none.

        Example:
            >>> host.example_count(Split.TRAIN)
            48213
        """
        ...

    def host_targets(self, split: Split) -> np.ndarray | None:
        """split's teacher vectors on the host, by card row (float32
        [card rows, D_t], whole: lesson answers, S1), or None for a
        source without them. Inputs: split. Output: array or None.
        Side effects: none. Exceptions: none.

        Example:
            >>> host.host_targets(Split.TRAIN).shape
            (13, 4)
        """
        ...

    def block_of(
        self, split: Split, example_ids: np.ndarray, generator: np.random.Generator
    ) -> HostBlock:
        """One block row for each of example_ids (in their order, repeats
        allowed), drawn by the source's rule (its class docstring).

        Inputs: split, example_ids (int64 [n], in [0, example_count(split)):
            the source's own numbering, whole whatever slice is resident),
            generator.
        Output: HostBlock with rows [n, per_group].
        Side effects: advances generator. Exceptions: none.

        Example:
            >>> rng = np.random.default_rng(0)
            >>> host.block_of(Split.TRAIN, np.array([3, 3, 0]), rng).rows.shape
            (3, 2)
        """
        ...


class HostMembership(Protocol):
    """Which card rows an example holds, on the host (odd one out's
    intruder check): an ExampleMembership source's host_membership()."""

    def holds(self, membership_ids: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Whether membership_ids[g] holds rows[g, c] in any entry (every
        tier), for every (g, c).

        Inputs: membership_ids (int64 [n], HostBlock.membership_ids of
            this source), rows (int64 [n, C] card rows).
        Output: bool [n, C]. Side effects: none. Exceptions: none.

        Example:
            >>> host.holds(block.membership_ids, candidates).shape
            (512, 4)
        """
        ...


class PositiveSource(Protocol):
    """Strategy: what belongs together on each split."""

    @property
    def game(self) -> GameId:
        """The game whose card rows it draws. Inputs: none.
        Output: GameId. Side effects: none. Exceptions: none.

        Example:
            >>> source.game
            <GameId.MTG: 'mtg'>
        """
        ...

    @property
    def layout(self) -> PositiveLayout:
        """Which pairs of a block row are positive. Inputs: none.
        Output: PositiveLayout. Side effects: none. Exceptions: none.

        Example:
            >>> source.layout
            <PositiveLayout.CLIQUE: 'clique'>
        """
        ...

    @property
    def per_group(self) -> int:
        """k, the rows of each block row (fixed at build). Inputs: none.
        Output: int >= 1. Side effects: none. Exceptions: none.

        Example:
            >>> source.per_group
            2
        """
        ...

    def host_positives(self) -> HostPositives:
        """Its host half, over host copies of its tables (built once,
        shared by every drafter; no device tensor).
        Inputs: none. Output: HostPositives. Side effects: none.
        Exceptions: none.

        Example:
            >>> source.host_positives().per_group
            2
        """
        ...

    def device_targets(self, split: Split) -> Tensor | None:
        """split's teacher vectors per card row on their current tier
        (teacher-KL tables), or None for a source without them.
        Inputs: split. Output: float32 [card rows, D] or None.
        Side effects: none. Exceptions: none.

        Example:
            >>> source.device_targets(Split.TRAIN) is None
            True
        """
        ...

    def resident_ids(self, split: Split) -> np.ndarray | None:
        """The example ids split's resident table holds, ascending, when
        it is a slice; None when whole or not on the device
        (SplitTensors.resident_ids). Inputs: split.
        Output: int64 array or None. Side effects: none. Exceptions: none.

        Example:
            >>> source.resident_ids(Split.TRAIN)[:3]
            array([2, 9, 11])
        """
        ...

    def example_count(self, split: Split) -> int:
        """split's examples (usable decks, anchor cards), whole whatever
        slice is resident, from the host. A slice's example ids are
        positions in this list (for decks: in the usable-deck table, not
        DeckTable deck ids, which HostBlock.membership_ids hold).
        Inputs: split. Output: int >= 0. Side effects: none.
        Exceptions: none.

        Example:
            >>> source.example_count(Split.TRAIN)
            48213
        """
        ...

    def card_rows_used(self, split: Split) -> np.ndarray:
        """Which of the game's card rows its task data covers on split
        (host bool [card rows]); all False for a source that covers
        nothing (self pairs). Inputs: split. Output: bool array.
        Side effects: none. Exceptions: none.

        Example:
            >>> source.card_rows_used(Split.TRAIN).sum()
            8021
        """
        ...

    def deck_sources(self) -> frozenset[DeckSourceId]:
        """The shared deck tables it reads. Inputs: none.
        Output: frozenset. Side effects: none. Exceptions: none.

        Example:
            >>> source.deck_sources()
            frozenset({DeckSourceId(game=<GameId.MTG: 'mtg'>, box='main')})
        """
        ...

    def footprint(self) -> ResidentFootprint:
        """Its own tables' sizes (head_parameters 0). Inputs: none.
        Output: ResidentFootprint. Side effects: none. Exceptions: none.

        Example:
            >>> source.footprint().head_parameters
            0
        """
        ...

    def slice_bytes(self, part: DojoPart, example_slice: ExampleSlice) -> int:
        """A table part's bytes as example_slice (from shapes;
        ResidentDojo.slice_bytes). Inputs: part, example_slice.
        Output: int. Side effects: none.
        Exceptions: ValueError for HEAD or a slice outside the split's
            examples.

        Example:
            >>> source.slice_bytes(DojoPart.TRAIN_TABLES, ExampleSlice(0, 1000))
            8000
        """
        ...

    def move_to(
        self,
        tier: StageTier,
        parts: frozenset[DojoPart],
        slices: PartSlices = NO_SLICES,
    ) -> None:
        """Move its own tables' parts to tier (HEAD ignored), a part in
        slices as its slice (ResidentDojo.move_to). Inputs: tier, parts,
        slices. Output: none. Side effects: host/device copies.
        Exceptions: ValueError for a slice outside its split's examples,
            or one the move cannot use (tier PINNED, HEAD, or a part not in
            parts); torch.OutOfMemoryError.

        Example:
            >>> source.move_to(StageTier.DEVICE, frozenset(DojoPart))
        """
        ...


@runtime_checkable
class ExampleMembership(Protocol):
    """A source that can say which card rows an example holds (all of
    them, whatever their tier): odd one out's check that an intruder is
    not in its host deck. Its host blocks always carry membership_ids."""

    def host_membership(self) -> HostMembership:
        """The test on the host, over its HostBlock.membership_ids
        (built on first request, then shared).
        Inputs: none. Output: HostMembership. Side effects: builds it
        once. Exceptions: none.

        Example:
            >>> source.host_membership().holds(block.membership_ids, rows).shape
            (512, 4)
        """
        ...
