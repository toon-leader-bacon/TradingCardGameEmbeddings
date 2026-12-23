"""Chunk mod specs that move chunks between slots: ShuffleChunksSpec (a
random order per card), BorrowSpec (each card's added slots filled with
chunks of random TRAIN-tier cards) and AbsentKeysSpec (a masked chunk
for each fixed key a card lacks). Each places its host form
(pointer_mod_forms.py, slot_mod_forms.py) in a chain.

Readers ignore chunk order, so a shuffle changes nothing for them; it
exists for order-sensitive readers and to test that invariance.
"""

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Collection

import numpy as np

from src.schema.game_id import GameId
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.pointer_mod_forms import (
    ShuffleChunks,
    run_wide_masked_ids,
)
from src.utils.chunk_mods.slot_mod_forms import (
    FillKeys,
    AbsentKeyFill,
    BorrowChunks,
)
from src.utils.chunk_mods.staged_chain import StagedChain


class BorrowSource(StrEnum):
    """Where borrowed chunks come from (always TRAIN-tier rows of a
    training game: ChunkModContext.lending_rows).

    SAME_GAME: the card's game.
    ANY_GAME: per slot, a lending game drawn uniformly, then a card of it.
    """

    SAME_GAME = "same_game"
    ANY_GAME = "any_game"


@dataclass(frozen=True)
class ShuffleChunksSpec:
    """Each card's chunk slots in a random order (stage 2)."""

    def staged(self, context: ChunkModContext) -> StagedChain:
        """As ChunkModSpec.staged.

        Example:
            >>> ShuffleChunksSpec().staged(context).pointer_mods
            (ShuffleChunks(),)
        """
        return StagedChain(pointer_mods=(ShuffleChunks(),))


@dataclass(frozen=True)
class BorrowSpec:
    """Borrow: per card, a count uniform in [low, high] (0 <= low <= high,
    high >= 1) of chunks from source (stage 1)."""

    low: int = 1
    high: int = 2
    source: BorrowSource = BorrowSource.SAME_GAME

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless 0 <= low <= high and high >= 1."""
        if not (0 <= self.low <= self.high and self.high >= 1):
            raise ValueError(
                f"borrow needs 0 <= low <= high, high >= 1, got {self.low}, {self.high}"
            )

    def lenders_of(
        self, game: GameId, lending_games: Collection[GameId]
    ) -> tuple[GameId, ...]:
        """The games a card of game borrows from: every lending game in
        game order (ANY_GAME), else game itself; empty when SAME_GAME and
        game lends nothing (the form refuses to borrow then).

        Inputs: game, lending_games (the games with lending rows).
        Output: tuple. Side effects: none. Exceptions: none.

        Example:
            >>> BorrowSpec().lenders_of(GameId.MTG, context.lending_rows)
            (<GameId.MTG: 'mtg'>,)
        """
        if self.source is BorrowSource.ANY_GAME:
            return tuple(sorted(lending_games, key=lambda lender: lender.value))
        if game in lending_games:
            return (game,)
        return ()

    def staged(self, context: ChunkModContext) -> StagedChain:
        """As ChunkModSpec.staged: BorrowChunks over the context's lending
        rows, each run game's lenders (lenders_of; a game that lends
        nothing left out).

        Exceptions: ValueError if no game lends.

        Example:
            >>> BorrowSpec(1, 2, BorrowSource.ANY_GAME).staged(context).size_mods
            (BorrowChunks(...),)
        """
        rows = context.lending_rows
        if not rows:
            raise ValueError("borrow needs a game with TRAIN-tier cards; none has")
        lenders = {
            game: self.lenders_of(game, rows.keys()) for game in context.tables.games
        }
        borrow = BorrowChunks(
            self.low,
            self.high,
            MappingProxyType({g: found for g, found in lenders.items() if found}),
            rows,
        )
        return StagedChain(size_mods=(borrow,))


@dataclass(frozen=True)
class AbsentKeysSpec:
    """A masked-field dojo's fixed keys (as FixedKeysSpec), for the cards
    that lack them (stage 1): with the keys' chunks masked, every card
    shows each of them masked whether or not it has the field, so absence
    does not leak the label."""

    keys: FixedKeys

    def staged(self, context: ChunkModContext) -> StagedChain:
        """As ChunkModSpec.staged: AbsentKeyFill, per run game among
        keys, each key's subtree in the registry (KeyTree) and its masked
        chunk as a run-wide id (FixedKeys.key_ids: strict). A nested key
        is present only through itself or a descendant, never through an
        unexpanded ancestor, so a card holding `attacks` closed gets the
        `attacks[*].cost` fill too: whatever a later ExpandFields opens,
        the subtree mask keeps one masked cost chunk per card, and every
        card shows exactly one.

        Exceptions: ValueError as FixedKeys.key_ids.

        Example:
            >>> AbsentKeysSpec(FixedKeys.of({GameId.MTG: ["rarity"]})).staged(context)
        """
        tables = context.tables
        run_masked = run_wide_masked_ids(tables)
        result: dict[GameId, FillKeys] = {}

        # Each run game it names: its keys' subtrees and masked chunks
        for game in self.keys.run_games(tables):
            keys = self.keys.key_ids(tables, game)
            covered = np.stack(
                [tables.key_tree.subtree_mask([key]) for key in keys.tolist()]
            )
            result[game] = FillKeys(covered, run_masked[game][keys])
        return StagedChain(size_mods=(AbsentKeyFill(MappingProxyType(result)),))
