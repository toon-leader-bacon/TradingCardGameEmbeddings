"""The shared augmentation suites: a per-game suite and an every-card
suite, built once per run and added to every TRAIN chain of a dojo that
takes them (src/dojos/resident/chain_sources.py composes them).

Each game with a DECK_MASKS entry has a built-in game suite, modelled on
the object path's DEFAULT_AUGMENTATIONS
(src/dojos/augmentation_defaults.py). It masks one deck key group per
card, drawn by its chance, then with chance 0.1 one more random real
chunk. Two differences from the object path: the group is drawn from
the whole table, not only the masks that fit the card, so a card lacking
the drawn group's keys gets no deck mask; and the extra mask picks a
chunk, not a key (the same at field depth; in a tree run a key may hold
several chunks, a chunk_forest build step 2 question). Each suite's deck
groups hold its own game alone, so only that game's table is checked
against X.

A run config may replace a game's suite with a named chain, or turn it
off; the every-card suite is a named chain or none. Which chain each
game gets is decided in run assembly (it reads the config); this module
holds what is decided and the built-in specs.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_edits import MaskEdit, SelectedEditSpec
from src.utils.chunk_inputs.chunk_mod_building import ChunkModSpec
from src.utils.chunk_inputs.chunk_selections import (
    DeckKeyGroupsSpec,
    OneChunkByChance,
)
from src.utils.chunk_inputs.deck_masks import DECK_MASKS
from src.utils.chunk_inputs.staged_chain import EMPTY_CHAIN, StagedChain

# The built-in game suite's chance of one more random chunk masked
# (RandomKeyMaskSpec(probability=0.1) in DEFAULT_AUGMENTATIONS)
EXTRA_MASK_CHANCE = 0.1


def builtin_game_suite_specs(game: GameId) -> tuple[ChunkModSpec, ...]:
    """game's built-in suite as specs: its deck mask on one deck key
    group per card, then one more random chunk masked with chance
    EXTRA_MASK_CHANCE; () for a game with no DECK_MASKS entry.

    Inputs: game. Output: tuple of ChunkModSpec. Side effects: none.
    Exceptions: none.

    Example:
        >>> len(builtin_game_suite_specs(GameId.MTG))
        2
        >>> builtin_game_suite_specs(GameId.RIFTBOUND)
        ()
    """
    if game not in DECK_MASKS:
        return ()
    return (
        SelectedEditSpec(DeckKeyGroupsSpec(frozenset({game})), MaskEdit()),
        SelectedEditSpec(OneChunkByChance(EXTRA_MASK_CHANCE), MaskEdit()),
    )


@dataclass(frozen=True, eq=False)
class SharedSuites:
    """A run's shared suites, built.

    every_card: added to every TRAIN chain of a dojo that takes the
        suites (EMPTY_CHAIN: none).
    games: game -> its suite; a game missing from it has none.
    """

    every_card: StagedChain
    games: Mapping[GameId, StagedChain]

    @classmethod
    def none(cls) -> "SharedSuites":
        """No suites: what a whole-card run (whose key selections name no
        key) and tests use.

        Inputs: none. Output: SharedSuites. Side effects: none.
        Exceptions: none.

        Example:
            >>> SharedSuites.none().game_suite(GameId.MTG) is EMPTY_CHAIN
            True
        """
        return cls(EMPTY_CHAIN, MappingProxyType({}))

    def game_suite(self, game: GameId) -> StagedChain:
        """game's suite, EMPTY_CHAIN when it has none.

        Inputs: game. Output: StagedChain. Side effects: none.
        Exceptions: none.

        Example:
            >>> suites.game_suite(GameId.MTG).pointer_mods
            (deck mask, extra mask)
        """
        return self.games.get(game, EMPTY_CHAIN)
