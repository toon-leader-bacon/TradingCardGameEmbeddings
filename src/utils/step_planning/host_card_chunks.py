"""HostCardChunks: one segment's cards' current chunk ids and weights,
host only, in run-wide ids. What the step planner lays out and every
stage-1 and stage-2 host form reads and returns (mods never mutate it).
Stage 1 writes weight 1 for every id; stage 2 edits ids and weights
but keeps each card's slots.
"""

from dataclasses import dataclass

import numpy as np

from src.schema.game_id import GameId
from src.utils.step_planning.csr_ids import CsrIds


@dataclass(frozen=True, eq=False)
class HostCardChunks:
    """game: the segment's game. pointers: one row per card, run-wide ids.
    weights: float32 [len(pointers.ids)], one per slot in CSR order (a
    slot of weight 0 is no longer real: selections skip it).
    absent: bool [cards], cards with no pointers (Unknown, padding)."""

    game: GameId
    pointers: CsrIds
    weights: np.ndarray
    absent: np.ndarray

    def __post_init__(self) -> None:
        """Refuse weights not one float32 per slot, absent not one bool per
        card, or an absent card with pointers.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the problem.
        """
        slots = len(self.pointers.ids)
        if self.weights.dtype != np.float32 or self.weights.shape != (slots,):
            raise ValueError(
                f"weights are {self.weights.dtype} {self.weights.shape} "
                f"for {slots} slots"
            )
        if self.absent.dtype != np.bool_ or self.absent.shape != (
            self.pointers.row_count,
        ):
            raise ValueError(
                f"absent is {self.absent.dtype} {self.absent.shape} "
                f"for {self.pointers.row_count} cards"
            )
        if (self.pointers.lengths[self.absent] > 0).any():
            raise ValueError(f"an absent {self.game.value} card has pointers")

    @classmethod
    def unit_weighted(
        cls, game: GameId, pointers: CsrIds, absent: np.ndarray
    ) -> "HostCardChunks":
        """Cards whose every slot has weight 1 (what stage 1 builds).

        Inputs: as the fields. Output: HostCardChunks.
        Side effects: none. Exceptions: ValueError as __post_init__.

        Example:
            >>> HostCardChunks.unit_weighted(GameId.MTG, pointers, absent).weights
        """
        return cls(game, pointers, np.ones(len(pointers.ids), np.float32), absent)

    @property
    def card_count(self) -> int:
        """Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return self.pointers.row_count

    @property
    def real(self) -> np.ndarray:
        """bool [slots]: weight > 0. Inputs: none. Output: np.ndarray.
        Side effects: none. Exceptions: none."""
        return self.weights > 0

    def with_added(self, added: CsrIds) -> "HostCardChunks":
        """These cards with each card's added ids after its own, at
        weight 1 (a new value).

        Inputs: added (one row per card). Output: HostCardChunks.
        Side effects: none. Exceptions: ValueError for another row count,
            or ids added to an absent card.

        Example:
            >>> cards.with_added(decisions.added)
        """
        pointers = self.pointers.joined(added)

        # Own slots keep their weights (at the places joined puts them)
        weights = np.ones(len(pointers.ids), dtype=np.float32)
        own = np.arange(len(self.pointers.ids)) + np.repeat(
            added.offsets[:-1], self.pointers.lengths
        )
        weights[own] = self.weights
        return HostCardChunks(self.game, pointers, weights, self.absent)

    def prefix(self, cards: int) -> "HostCardChunks":
        """The first cards cards, their slots and weights (an admitted
        prefix of a priced segment).

        Inputs: cards (0 to card_count). Output: HostCardChunks.
        Side effects: none. Exceptions: ValueError outside that range.

        Example:
            >>> admitted = priced_cards.prefix(len(segment.rows))
        """
        pointers = self.pointers.prefix(cards)
        return HostCardChunks(
            self.game, pointers, self.weights[: len(pointers.ids)], self.absent[:cards]
        )

    def kept(self, mask: np.ndarray) -> "HostCardChunks":
        """These cards with only the slots mask selects, each with its
        weight, in order (a new value; cards keep their places).

        Inputs: mask (bool [slots]). Output: HostCardChunks.
        Side effects: none. Exceptions: ValueError for another length.

        Example:
            >>> cards.kept(cards.real)
        """
        return HostCardChunks(
            self.game, self.pointers.kept(mask), self.weights[mask], self.absent
        )

    def with_slots(self, ids: np.ndarray, weights: np.ndarray) -> "HostCardChunks":
        """These cards with every slot's id and weight replaced, each card
        keeping its slot count (a stage-2 mod's output; a new value).

        Inputs: ids (int32 [slots]), weights (float32 [slots]).
        Output: HostCardChunks. Side effects: none.
        Exceptions: ValueError if either is not one per slot.

        Example:
            >>> cards.with_slots(ids, np.where(chosen, 0.0, cards.weights))
        """
        if ids.shape != self.pointers.ids.shape:
            raise ValueError(f"{ids.shape} ids for {len(self.pointers.ids)} slots")
        pointers = CsrIds(self.pointers.offsets, ids.astype(np.int32, copy=False))
        return HostCardChunks(
            self.game, pointers, weights.astype(np.float32, copy=False), self.absent
        )
