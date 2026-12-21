"""Selection specs: which of a card's real slots (weight > 0) a mod
touches, as a config names it. A rate per slot, a count per card, one
slot by chance, or a key group per card drawn from its game's
deck-defining key groups (deck_masks.py, deck_key_groups_for) or fixed
(FixedKeysSpec). Each builds its host form (planned_selections.py) for
one run; a key-group selection's is widened to subtrees.
"""

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Protocol

import numpy as np

from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.key_tree import KeyTree
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.deck_masks import deck_key_groups_for
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.planned_selections import (
    HostKeyGroups,
    PlannedCountSelection,
    PlannedKeyGroupSelection,
    PlannedKeySelection,
    PlannedOneChunkByChance,
    PlannedRateSelection,
    host_key_groups_of,
)
from src.utils.step_planning.host_selections import HostSelection

# How far a game's group chances may sum from 1 (they are fractions of
# integer weights)
_CHANCE_TOLERANCE = 1e-6


class SelectionSpec(Protocol):
    """Factory Method: a config's `select:` entry -> its host form for one
    run."""

    def built(self, context: ChunkModContext) -> HostSelection:
        """Inputs: context. Output: HostSelection. Side effects: none
        beyond host reads. Exceptions: ValueError if it cannot select in
        the context's run."""
        ...


@dataclass(frozen=True)
class RateSelection:
    """Each real slot independently, with chance rate (in [0, 1])."""

    rate: float

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if rate is not in [0, 1]."""
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"rate must be in [0, 1], got {self.rate}")

    def built(self, context: ChunkModContext) -> PlannedRateSelection:
        """As SelectionSpec.built.

        Example:
            >>> RateSelection(0.5).built(context)
            PlannedRateSelection(rate=0.5)
        """
        return PlannedRateSelection(self.rate)

    def expansion_selection(self, tables: ChunkTables) -> PlannedRateSelection:
        """As ExpansionSelectionSpec.expansion_selection: its host form (a
        rate names no key, so nothing widens).

        Example:
            >>> RateSelection(0.5).expansion_selection(tables)
            PlannedRateSelection(rate=0.5)
        """
        return PlannedRateSelection(self.rate)


@dataclass(frozen=True)
class CountSelection:
    """Per card, a count drawn uniformly from [low, high], then that many
    of its real slots at random (all of them when it has fewer)."""

    low: int
    high: int

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless 0 <= low <= high."""
        if not 0 <= self.low <= self.high:
            raise ValueError(f"need 0 <= low <= high, got {self.low}, {self.high}")

    def built(self, context: ChunkModContext) -> PlannedCountSelection:
        """As SelectionSpec.built.

        Example:
            >>> CountSelection(1, 2).built(context)
            PlannedCountSelection(low=1, high=2)
        """
        return PlannedCountSelection(self.low, self.high)

    def expansion_selection(self, tables: ChunkTables) -> PlannedCountSelection:
        """As ExpansionSelectionSpec.expansion_selection: its host form (a
        count names no key, so nothing widens).

        Example:
            >>> CountSelection(1, 2).expansion_selection(tables)
            PlannedCountSelection(low=1, high=2)
        """
        return PlannedCountSelection(self.low, self.high)


@dataclass(frozen=True)
class OneChunkByChance:
    """Per card, with probability chance, one of its real slots at
    random; otherwise none. The built-in game suite's "one more random
    key masked" (shared_suites.py)."""

    chance: float

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless 0 <= chance <= 1."""
        if not 0.0 <= self.chance <= 1.0:
            raise ValueError(f"chance must be in [0, 1], got {self.chance}")

    def built(self, context: ChunkModContext) -> PlannedOneChunkByChance:
        """As SelectionSpec.built.

        Example:
            >>> OneChunkByChance(0.5).built(context)
            PlannedOneChunkByChance(chance=0.5)
        """
        return PlannedOneChunkByChance(self.chance)


@dataclass(frozen=True)
class DeckKeyGroupsSpec:
    """Key groups from each game's deck-defining mask table
    (deck_key_groups_for).

    games: the games whose groups it holds (others choose nothing), None
        for every game of the tables. A game's built-in suite holds its
        own game alone, so only that game's table is checked against X.
    """

    games: frozenset[GameId] | None = None

    def built(self, context: ChunkModContext) -> PlannedKeyGroupSelection:
        """As SelectionSpec.built: the tables' games (those in games, when
        given), widened to subtrees.

        Exceptions: ValueError as key_group_selection_of (a whole-card
            run's groups name no key).

        Example:
            >>> DeckKeyGroupsSpec().built(context).groups[GameId.MTG].targets.shape
        """
        tables = context.tables
        held = [g for g in tables.games if self.games is None or g in self.games]
        groups = {game: deck_key_groups_for(game) for game in held}
        return key_group_selection_of(tables.registry, tables.key_tree, groups)


@dataclass(frozen=True)
class FixedKeysSpec:
    """A fixed key set per game, always chosen (one key group of chance
    1): a masked-field dojo's target fields. A run game it does not name
    has nothing chosen."""

    keys: FixedKeys

    def built(self, context: ChunkModContext) -> PlannedKeyGroupSelection:
        """As SelectionSpec.built: per run game it names, one certain group
        of its keys' ids (FixedKeys.key_ids: strict), widened to subtrees.

        Exceptions: ValueError as FixedKeys.key_ids.

        Example:
            >>> FixedKeysSpec(FixedKeys.of({GameId.MTG: ["rarity"]})).built(context)
        """
        tables = context.tables
        result: dict[GameId, HostKeyGroups] = {}

        # Each run game it names: one certain group of its keys' ids
        for game in self.keys.run_games(tables):
            members = np.zeros((1, len(tables.registry)), dtype=bool)
            members[0, self.keys.key_ids(tables, game)] = True
            result[game] = host_key_groups_of(np.ones(1), members, tables.key_tree)
        return PlannedKeyGroupSelection(MappingProxyType(result))

    def expansion_selection(self, tables: ChunkTables) -> PlannedKeySelection:
        """As ExpansionSelectionSpec.expansion_selection: per run game it
        names, its keys' registry ids as a mask, exactly (FixedKeys.key_ids:
        strict). A mask's selection is built instead, widened to subtrees.

        Exceptions: ValueError as FixedKeys.key_ids.

        Example:
            >>> FixedKeysSpec(FixedKeys.of({GameId.MTG: ["rarity"]})
            ...     ).expansion_selection(tables)
        """
        result: dict[GameId, np.ndarray] = {}
        for game in self.keys.run_games(tables):
            keys = np.zeros(len(tables.registry), dtype=bool)
            keys[self.keys.key_ids(tables, game)] = True
            result[game] = keys
        return PlannedKeySelection(MappingProxyType(result))


def key_group_selection_of(
    registry: KeyRegistry,
    tree: KeyTree,
    groups_by_game: Mapping[GameId, Mapping[frozenset[str], float]],
) -> PlannedKeyGroupSelection:
    """Key groups by name -> their host form over registry ids, each game's
    groups widened to subtrees (host_key_groups_of).

    Inputs: registry and tree (the run's); groups_by_game (game -> key
        group -> its chance; a game's chances are >= 0 and sum to 1
        within 1e-6; the empty group is "no chunk"; a game with {} has no
        groups, so it chooses nothing).
    Output: PlannedKeyGroupSelection.
    Side effects: none.
    Exceptions: ValueError naming the game if its chances are negative
        or do not sum to 1, or a non-empty group names none of the keys
        registry holds for the game (a key renamed in the binder, or a
        whole-card run). A group naming only some is kept: it chooses the
        keys it has.

    Example:
        >>> key_group_selection_of(tables.registry, tables.key_tree,
        ...     {GameId.MTG: deck_key_groups_for(GameId.MTG)})
    """
    result: dict[GameId, HostKeyGroups] = {}

    # Each game with groups: its chances and members, widened
    for game, groups in groups_by_game.items():
        if groups:
            cumulative, members = _game_key_groups(registry, game, groups)
            result[game] = host_key_groups_of(cumulative, members, tree)
    return PlannedKeyGroupSelection(MappingProxyType(result))


def _game_key_groups(
    registry: KeyRegistry, game: GameId, groups: Mapping[frozenset[str], float]
) -> tuple[np.ndarray, np.ndarray]:
    """One game's groups as (cumulative chances, members) in a fixed order
    (by sorted key names), so equal groups always draw alike.

    Private helper - single consumer is key_group_selection_of.
    Inputs: registry, game, groups (non-empty).
    Output: (float64 [G] cumulative, the last exactly 1; bool [G, K]).
    Side effects: none.
    Exceptions: ValueError as key_group_selection_of.
    """
    ordered = sorted(groups.items(), key=lambda item: sorted(item[0]))
    chances = [chance for _, chance in ordered]

    # Validate the chances
    if any(chance < 0 for chance in chances) or not math.isclose(
        sum(chances), 1.0, abs_tol=_CHANCE_TOLERANCE
    ):
        raise ValueError(f"{game.value}'s key group chances must be >= 0 and sum to 1")

    # Each group's members by registry id; one naming no key is refused
    members = np.zeros((len(ordered), len(registry)), dtype=bool)
    for index, (group, _) in enumerate(ordered):
        ids = [registry.id_of(game, key) for key in group]
        held = [key_id for key_id in ids if key_id != KeyRegistry.NO_KEY]
        if group and not held:
            names = ", ".join(sorted(group))
            raise ValueError(
                f"{game.value}'s key group {{{names}}} names no key it has"
            )
        members[index, held] = True

    # Cumulative chances, the last exactly 1 so every draw lands
    cumulative = np.cumsum(np.asarray(chances, dtype=np.float64))
    cumulative[-1] = 1.0
    return cumulative, members
