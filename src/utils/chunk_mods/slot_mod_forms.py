"""The host forms of the device's chunk slot mods that change a card's
size: BorrowChunks (BorrowSpec) and AbsentKeyFill
(AbsentKeysSpec). Each draws on numpy from the caller's generator.
"""

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from src.data_refinement.card_chunking.frontier_depth import FIELD_DEPTH, FrontierDepth
from src.schema.game_id import GameId
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.size_mods import ModDecisions


@dataclass(frozen=True, eq=False)
class BorrowChunks:
    """Borrowing (BorrowSpec's form): per present card, a count uniform in
    [low, high]; per borrowed slot, a lending game (of its lenders,
    uniformly), a card of its lending rows and
    one of that card's depth-1 chunks, uniformly; a card with no chunk
    lends nothing.

    low, high: BorrowSpec's counts. lenders: game -> the
        games its cards borrow from (BorrowSpec.lenders_of, non-empty);
        a game missing lends nothing. lending_rows: game -> its lending
        card snapshot rows (int64; ChunkModContext.lending_rows).
    """

    low: int
    high: int
    lenders: Mapping[GameId, tuple[GameId, ...]]
    lending_rows: Mapping[GameId, np.ndarray]

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for low > high, an empty lender tuple or a
        lender without lending rows."""
        if not 0 <= self.low <= self.high:
            raise ValueError(f"borrow counts [{self.low}, {self.high}] are not a range")
        for game, found in self.lenders.items():
            if not found:
                raise ValueError(f"{game.value} has an empty lender list")
            missing = [g.value for g in found if g not in self.lending_rows]
            if missing:
                raise ValueError(f"{game.value}'s lenders {missing} have no rows")

    @property
    def draws_randomly(self) -> bool:
        """As SizeMod: always (the lent chunks are drawn)."""
        return True

    @property
    def depths_read(self) -> frozenset[FrontierDepth]:
        """As SizeMod: lent chunks are depth-1 nodes."""
        return frozenset({FIELD_DEPTH})

    def max_added(self, game: GameId) -> int:
        """As SizeMod: high."""
        return self.high

    def decided(
        self,
        cards: HostCardChunks,
        earlier: tuple[ModDecisions, ...],
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> ModDecisions:
        """As SizeMod.decided: the lent ids, drawn now (counts are drawn
        for every card, absent ones zeroed, so a card's draw does not
        depend on its neighbours' absence).

        Exceptions: ValueError if cards' game has no lenders.

        Example:
            >>> borrow.decided(cards, (), shapes, generator).added.lengths
        """
        lenders = self.lenders.get(cards.game, ())
        if not lenders:
            raise ValueError(
                f"{cards.game.value} lends no chunks (no TRAIN-tier cards)"
            )

        # A count per present card, a lender per borrowed slot
        drawn = generator.integers(self.low, self.high + 1, cards.card_count)
        counts = np.where(cards.absent, 0, drawn)
        picks = generator.integers(0, len(lenders), int(counts.sum()))

        # Each lender's slots: a card of its rows, one of that card's chunks
        lent = np.full(len(picks), -1, dtype=np.int64)
        for index, game in enumerate(lenders):
            here = np.flatnonzero(picks == index)
            lent[here] = _lent_ids(
                shapes, game, self.lending_rows[game], len(here), generator
            )

        # Keep the slots that got a chunk, in slot order
        slots = CsrIds.of_lengths(counts, lent)
        return ModDecisions.adding(slots.kept(lent >= 0))

    def written(
        self,
        cards: HostCardChunks,
        decisions: ModDecisions,
        expanded: np.ndarray,
        shapes: ForestShapes,
    ) -> HostCardChunks:
        """As SizeMod.written: the lent ids after each card's own."""
        return cards.with_added(decisions.added)


@dataclass(frozen=True)
class FillKeys:
    """One game's fixed keys for AbsentKeyFill, in key order.

    covered: bool [n, K]: [j, k] when registry key k is the game's fixed
        key j or one of its descendants.
    masked_ids: int32 [n]: each fixed key's masked chunk, run-wide.
    """

    covered: np.ndarray
    masked_ids: np.ndarray

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless covered is bool [n, K] and masked_ids
            int32 [n], n >= 1."""
        n = len(self.masked_ids)
        if (
            n < 1
            or self.masked_ids.dtype != np.int32
            or self.covered.dtype != np.bool_
            or self.covered.ndim != 2
            or self.covered.shape[0] != n
        ):
            raise ValueError(
                f"fill keys of covered {self.covered.dtype} {self.covered.shape} "
                f"and masked ids {self.masked_ids.dtype} {self.masked_ids.shape}"
            )


@dataclass(frozen=True, eq=False)
class AbsentKeyFill:
    """The absent key fill (AbsentKeysSpec's form): per present card, each fixed key of its
    game that it lacks gets the key's masked chunk, in key order. A key
    counts as present when the key or one of its descendant keys is on
    the card, among its own pointers and the ids earlier mods add (so a
    field expanded into its children is not filled again; an unexpanded
    ancestor does not count, AbsentKeysSpec.staged).

    keys: game -> its FillKeys; a game not here is left as it is.
    """

    keys: Mapping[GameId, FillKeys]

    @property
    def draws_randomly(self) -> bool:
        """As SizeMod: never (a fixed fill)."""
        return False

    @property
    def depths_read(self) -> frozenset[FrontierDepth]:
        """As SizeMod: none."""
        return frozenset()

    def max_added(self, game: GameId) -> int:
        """As SizeMod: game's fixed key count."""
        keys = self.keys.get(game)
        return 0 if keys is None else len(keys.masked_ids)

    def decided(
        self,
        cards: HostCardChunks,
        earlier: tuple[ModDecisions, ...],
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> ModDecisions:
        """As SizeMod.decided: a fixed edit (no draws).

        Example:
            >>> fill.decided(cards, (), shapes, generator).added.ids
        """
        keys = self.keys.get(cards.game)
        if keys is None:
            return ModDecisions.adding(CsrIds.empty(cards.card_count))

        # Which fixed keys each card holds, among its ids and earlier adds
        held = cards.pointers
        for decisions in earlier:
            held = held.joined(decisions.added)
        present = np.zeros((cards.card_count, len(keys.masked_ids)), dtype=bool)
        entries, key_rows = np.nonzero(
            keys.covered[:, shapes.chunk_key_ids[held.ids]].T
        )
        present[held.owners()[entries], key_rows] = True

        # Each present card's missing keys, in key order, as masked chunks
        missing = ~present & ~cards.absent[:, None]
        _, missing_keys = np.nonzero(missing)
        added = CsrIds.of_lengths(missing.sum(axis=1), keys.masked_ids[missing_keys])
        return ModDecisions.adding(added)

    def written(
        self,
        cards: HostCardChunks,
        decisions: ModDecisions,
        expanded: np.ndarray,
        shapes: ForestShapes,
    ) -> HostCardChunks:
        """As SizeMod.written: the masked chunks after each card's own."""
        return cards.with_added(decisions.added)


def _lent_ids(
    shapes: ForestShapes,
    game: GameId,
    rows: np.ndarray,
    count: int,
    generator: np.random.Generator,
) -> np.ndarray:
    """count draws of a random card of rows, then one of its depth-1
    chunks (run-wide id; -1 for a card with none).

    Private helper - single consumer is BorrowChunks.decided.
    Inputs: shapes, game, rows (non-empty), count, generator.
    Output: int64 [count]. Side effects: advances generator.
    Exceptions: none.
    """
    picked = rows[generator.integers(0, len(rows), count)]
    pointers = shapes.pointers_at(FIELD_DEPTH, shapes.cards_of(game, picked))
    lengths = pointers.lengths
    within = np.floor(generator.random(count) * lengths).astype(np.int64)
    has = lengths > 0
    result = np.full(count, -1, dtype=np.int64)
    result[has] = pointers.ids[pointers.offsets[:-1][has] + within[has]]
    return result
