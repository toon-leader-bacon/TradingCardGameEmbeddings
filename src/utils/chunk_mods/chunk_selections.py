"""Chunk selections: which of a batch's real chunks (weight > 0) an edit
touches. A rate per chunk, a count per card, or a key group per card
drawn from its game's deck-defining key groups
(deck_masks.py, deck_key_groups_for) or fixed (FixedKeysSpec).

Every selection draws only from the caller's generator and reads no
device value; RateSelection and CountSelection are their own specs.
"""

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Protocol

import numpy as np
import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.game_id import GameId
from src.utils.chunk_mods.chunk_draws import counts_per_card
from src.utils.chunk_mods.chunk_mod_building import (
    BuiltAsIs,
    ChunkModContext,
    SpecOf,
)
from src.utils.chunk_mods.deck_masks import deck_key_groups_for
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.planned_selections import (
    PlannedCountSelection,
    PlannedKeyGroupSelection,
    PlannedKeySelection,
    PlannedOneChunkByChance,
    PlannedRateSelection,
    host_key_groups_of,
)
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.step_planning.host_selections import HostSelection

# How far a game's group chances may sum from 1 (they are fractions of
# integer weights)
_CHANCE_TOLERANCE = 1e-6


class ChunkSelection(Protocol):
    """Strategy: which of a batch's real chunks an edit touches."""

    @property
    def draws_randomly(self) -> bool:
        """False when chosen() gives the same result for any generator.
        Inputs: none. Output: bool. Side effects: none. Exceptions: none."""
        ...

    def chosen(
        self, batch: ChunkBatch, game: GameId, generator: torch.Generator
    ) -> torch.Tensor:
        """Inputs: batch (game's cards), game, generator (on the batch's
            device).
        Output: bool [B, C] on the batch's device, False wherever the
            weight is 0.
        Side effects: advances generator. Exceptions: none."""
        ...

    def planned(self, tables: ChunkTables) -> HostSelection:
        """Its host form (built once per run; planned_chains_of).
        Inputs: tables. Output: HostSelection. Side effects: host reads
        of the tensors it holds. Exceptions: none."""
        ...


# A config's `select:` entry
ChunkSelectionSpec = SpecOf[ChunkSelection]


@dataclass(frozen=True)
class RateSelection(BuiltAsIs):
    """Each real chunk independently, with chance rate (in [0, 1])."""

    rate: float

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if rate is not in [0, 1]."""
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"rate must be in [0, 1], got {self.rate}")

    @property
    def draws_randomly(self) -> bool:
        """As ChunkSelection.draws_randomly: a rate of 0 or 1 chooses
        nothing or everything."""
        return 0.0 < self.rate < 1.0

    def chosen(
        self, batch: ChunkBatch, game: GameId, generator: torch.Generator
    ) -> torch.Tensor:
        """As ChunkSelection.chosen.

        Example:
            >>> RateSelection(0.15).chosen(batch, GameId.MTG, generator).shape
            torch.Size([1024, 24])
        """
        weights = batch.weights
        draws = torch.rand(weights.shape, generator=generator, device=weights.device)
        return (draws < self.rate) & (weights > 0)

    def planned(self, tables: ChunkTables) -> PlannedRateSelection:
        """As ChunkSelection.planned.

        Example:
            >>> RateSelection(0.5).planned(tables)
            PlannedRateSelection(rate=0.5)
        """
        return PlannedRateSelection(self.rate)

    def expansion_selection(self, tables: ChunkTables) -> PlannedRateSelection:
        """As ExpansionSelectionSpec.expansion_selection: its planned form
        (a rate names no key, so nothing widens).

        Example:
            >>> RateSelection(0.5).expansion_selection(tables)
            PlannedRateSelection(rate=0.5)
        """
        return self.planned(tables)


@dataclass(frozen=True)
class CountSelection(BuiltAsIs):
    """Per card, a count drawn uniformly from [low, high], then that many
    of its real chunks at random (all of them when it has fewer)."""

    low: int
    high: int

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless 0 <= low <= high."""
        if not 0 <= self.low <= self.high:
            raise ValueError(f"need 0 <= low <= high, got {self.low}, {self.high}")

    @property
    def draws_randomly(self) -> bool:
        """As ChunkSelection.draws_randomly: a count of 0 chooses nothing."""
        return self.high > 0

    def chosen(
        self, batch: ChunkBatch, game: GameId, generator: torch.Generator
    ) -> torch.Tensor:
        """As ChunkSelection.chosen.

        Example:
            >>> CountSelection(1, 2).chosen(batch, GameId.MTG, generator).sum(1).max()
            tensor(2)
        """
        real = batch.weights > 0

        # Rank the real chunks in a random order (the rest rank last)
        ranks = _random_ranks(real, generator)

        # Each card's count, then its lowest-ranked chunks up to it
        counts = counts_per_card(
            batch.card_count, self.low, self.high, generator, real.device
        )
        return real & (ranks < counts.unsqueeze(1))

    def planned(self, tables: ChunkTables) -> PlannedCountSelection:
        """As ChunkSelection.planned.

        Example:
            >>> CountSelection(1, 2).planned(tables)
            PlannedCountSelection(low=1, high=2)
        """
        return PlannedCountSelection(self.low, self.high)

    def expansion_selection(self, tables: ChunkTables) -> PlannedCountSelection:
        """As ExpansionSelectionSpec.expansion_selection: its planned form
        (a count names no key, so nothing widens).

        Example:
            >>> CountSelection(1, 2).expansion_selection(tables)
            PlannedCountSelection(low=1, high=2)
        """
        return self.planned(tables)


@dataclass(frozen=True)
class OneChunkByChance(BuiltAsIs):
    """Per card, with probability chance, one of its real chunks at
    random; otherwise none. The built-in game suite's "one more random
    key masked" (shared_suites.py)."""

    chance: float

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless 0 <= chance <= 1."""
        if not 0.0 <= self.chance <= 1.0:
            raise ValueError(f"chance must be in [0, 1], got {self.chance}")

    @property
    def draws_randomly(self) -> bool:
        """As ChunkSelection.draws_randomly: a chance of 0 chooses
        nothing."""
        return self.chance > 0.0

    def chosen(
        self, batch: ChunkBatch, game: GameId, generator: torch.Generator
    ) -> torch.Tensor:
        """As ChunkSelection.chosen: a Bernoulli(chance) draw per card, then
        the card's lowest-ranked real chunk (_random_ranks) where it hit.

        Example:
            >>> OneChunkByChance(1.0).chosen(batch, GameId.MTG, generator).sum(1).max()
            tensor(1)
        """
        real = batch.weights > 0

        # Which cards hit, then each hit card's first real chunk in a random order
        hits = (
            torch.rand((real.shape[0], 1), generator=generator, device=real.device)
            < self.chance
        )
        ranks = _random_ranks(real, generator)
        return real & hits & (ranks == 0)

    def planned(self, tables: ChunkTables) -> PlannedOneChunkByChance:
        """As ChunkSelection.planned.

        Example:
            >>> OneChunkByChance(0.5).planned(tables)
            PlannedOneChunkByChance(chance=0.5)
        """
        return PlannedOneChunkByChance(self.chance)


@dataclass(frozen=True, eq=False)
class GameKeyGroups:
    """One game's key groups as tensors.

    cumulative: float32 [G], the groups' cumulative chances (last 1.0).
    members: bool [G, K], group g holds registry id k.
    """

    cumulative: torch.Tensor
    members: torch.Tensor

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if the shapes, dtypes or devices
        disagree (metadata only)."""
        cumulative, members = self.cumulative, self.members
        if (
            cumulative.dtype != torch.float32
            or cumulative.dim() != 1
            or members.dtype != torch.bool
            or members.dim() != 2
            or members.shape[0] != cumulative.shape[0]
            or members.device != cumulative.device
        ):
            raise ValueError(
                f"key groups need float32 [G] chances and bool [G, K] members on "
                f"one device, got {cumulative.dtype} {tuple(cumulative.shape)} and "
                f"{members.dtype} {tuple(members.shape)}"
            )


@dataclass(frozen=True, eq=False)
class KeyGroupSelection:
    """Per card, one key group drawn from its game's groups; the chosen
    chunks are its real chunks whose key is in the group. A game without
    groups has nothing chosen.

    groups: game -> its GameKeyGroups (on one device).
    """

    groups: Mapping[GameId, GameKeyGroups]

    @property
    def draws_randomly(self) -> bool:
        """As ChunkSelection.draws_randomly: a game with one group always
        draws it (shapes only, no device read)."""
        return any(game.cumulative.shape[0] > 1 for game in self.groups.values())

    @classmethod
    def of(
        cls,
        registry: KeyRegistry,
        groups_by_game: Mapping[GameId, Mapping[frozenset[str], float]],
        device: torch.device,
    ) -> "KeyGroupSelection":
        """Key groups by name -> tensors over registry ids.

        Inputs: registry (the run's); groups_by_game (game -> key group ->
            its chance; a game's chances are >= 0 and sum to 1 within
            1e-6; the empty group is "no chunk"; a game with {} has no
            groups); device.
        Output: KeyGroupSelection on device.
        Side effects: none.
        Exceptions: ValueError naming the game if its chances are negative
            or do not sum to 1, or a non-empty group names none of the
            keys registry holds for the game (a key renamed in the binder,
            or a whole-card run). A group naming only some is kept: it
            chooses the keys it has.

        Example:
            >>> KeyGroupSelection.of(tables.registry,
            ...     {GameId.MTG: deck_key_groups_for(GameId.MTG)}, tables.device)
        """
        result: dict[GameId, GameKeyGroups] = {}

        # Each game with groups: its chances and members by registry id
        for game, groups in groups_by_game.items():
            if groups:
                result[game] = _game_key_groups(registry, game, groups, device)
        return cls(MappingProxyType(result))

    def chosen(
        self, batch: ChunkBatch, game: GameId, generator: torch.Generator
    ) -> torch.Tensor:
        """As ChunkSelection.chosen.

        Example:
            >>> selection.chosen(batch, GameId.MTG, generator).any(1).float().mean()
            tensor(0.75)
        """
        real = batch.weights > 0
        groups = self.groups.get(game)
        if groups is None:
            return torch.zeros_like(real)

        # Each card's group, by its uniform draw against the cumulative chances
        drawn = _drawn_groups(groups.cumulative, batch.card_count, generator)

        # Its real chunks whose key the group holds
        in_group = groups.members[drawn.unsqueeze(1), batch.key_ids.long()]
        return real & in_group

    def planned(self, tables: ChunkTables) -> PlannedKeyGroupSelection:
        """As ChunkSelection.planned: each game's groups read back and
        widened to subtrees (host_key_groups_of, the run's KeyTree).

        Inputs: tables. Output: PlannedKeyGroupSelection.
        Side effects: one host read per game. Exceptions: none.

        Example:
            >>> DeckKeyGroupsSpec().built(context).planned(tables)
        """
        result = {
            game: host_key_groups_of(
                groups.cumulative.cpu().numpy().astype(np.float64),
                groups.members.cpu().numpy(),
                tables.key_tree,
            )
            for game, groups in self.groups.items()
        }
        return PlannedKeyGroupSelection(MappingProxyType(result))


@dataclass(frozen=True)
class DeckKeyGroupsSpec:
    """Key groups from each game's deck-defining mask table
    (deck_key_groups_for).

    games: the games whose groups it holds (others choose nothing), None
        for every game of the tables. A game's built-in suite holds its
        own game alone, so only that game's table is checked against X.
    """

    games: frozenset[GameId] | None = None

    def built(self, context: ChunkModContext) -> KeyGroupSelection:
        """KeyGroupSelection over the tables' games (those in games, when
        given).

        Inputs: context. Output: KeyGroupSelection on the tables' device.
        Side effects: none.
        Exceptions: ValueError as KeyGroupSelection.of (a whole-card run's
            groups name no key).

        Example:
            >>> DeckKeyGroupsSpec().built(context).groups[GameId.MTG].members.shape
        """
        tables = context.tables
        held = [g for g in tables.games if self.games is None or g in self.games]
        groups = {game: deck_key_groups_for(game) for game in held}
        return KeyGroupSelection.of(tables.registry, groups, tables.device)


@dataclass(frozen=True)
class FixedKeysSpec:
    """A fixed key set per game, always chosen (one key group of chance
    1): a masked-field dojo's target fields. A run game it does not name
    has nothing chosen."""

    keys: FixedKeys

    def built(self, context: ChunkModContext) -> KeyGroupSelection:
        """KeyGroupSelection over the run's games among keys: per game one
        group of chance 1 holding its keys' ids (FixedKeys.key_ids:
        strict).

        Inputs: context. Output: KeyGroupSelection on the tables' device.
        Side effects: none.
        Exceptions: ValueError as FixedKeys.key_ids.

        Example:
            >>> FixedKeysSpec(FixedKeys.of({GameId.MTG: ["rarity"]})).built(context)
        """
        tables = context.tables
        result: dict[GameId, GameKeyGroups] = {}

        # Each run game it names: one certain group of its keys' ids
        for game in self.keys.games & set(tables.games):
            members = torch.zeros(
                (1, len(tables.registry)), dtype=torch.bool, device=tables.device
            )
            members[0, self.keys.key_ids(tables, game)] = True
            cumulative = torch.ones(1, dtype=torch.float32, device=tables.device)
            result[game] = GameKeyGroups(cumulative, members)
        return KeyGroupSelection(MappingProxyType(result))

    def expansion_selection(self, tables: ChunkTables) -> PlannedKeySelection:
        """As ExpansionSelectionSpec.expansion_selection: per run game it
        names, its keys' registry ids as a mask, exactly (FixedKeys.key_ids:
        strict). A mask's selection is the built KeyGroupSelection's
        planned form instead, widened to subtrees.

        Exceptions: ValueError as FixedKeys.key_ids.

        Example:
            >>> FixedKeysSpec(FixedKeys.of({GameId.MTG: ["rarity"]})
            ...     ).expansion_selection(tables)
        """
        result: dict[GameId, np.ndarray] = {}
        for game in self.keys.games & set(tables.games):
            keys = np.zeros(len(tables.registry), dtype=bool)
            keys[self.keys.key_ids(tables, game).cpu().numpy()] = True
            result[game] = keys
        return PlannedKeySelection(MappingProxyType(result))


def _random_ranks(real: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Each slot's rank (0 first) in a random order of its card's real
    slots, the other slots ranked after them.

    Private helper - consumers are CountSelection.chosen and
    OneChunkByChance.chosen.
    Inputs: real (bool [B, C]), generator. Output: int64 [B, C].
    Side effects: advances generator. Exceptions: none.
    """
    scores = torch.rand(real.shape, generator=generator, device=real.device)
    scores = torch.where(real, scores, torch.full_like(scores, 2.0))
    return scores.argsort(dim=1).argsort(dim=1)


def _drawn_groups(
    cumulative: torch.Tensor, cards: int, generator: torch.Generator
) -> torch.Tensor:
    """A group index per card, by inverse CDF (searchsorted, no device
    read).

    Private helper - single consumer is KeyGroupSelection.chosen.
    Inputs: cumulative (float32 [G]), cards, generator.
    Output: int64 [cards] in [0, G). Side effects: advances generator.
    Exceptions: none.
    """
    draws = torch.rand(cards, generator=generator, device=cumulative.device)
    drawn = torch.searchsorted(cumulative, draws, right=True)
    return drawn.clamp_max(cumulative.shape[0] - 1)


def _game_key_groups(
    registry: KeyRegistry,
    game: GameId,
    groups: Mapping[frozenset[str], float],
    device: torch.device,
) -> GameKeyGroups:
    """One game's groups as GameKeyGroups on device, in a fixed order
    (by sorted key names), so equal groups always draw alike.

    Private helper - single consumer is KeyGroupSelection.of.
    Inputs: registry, game, groups (non-empty), device.
    Output: GameKeyGroups.
    Side effects: none.
    Exceptions: ValueError as KeyGroupSelection.of.
    """
    ordered = sorted(groups.items(), key=lambda item: sorted(item[0]))
    chances = [chance for _, chance in ordered]

    # Validate the chances
    if any(chance < 0 for chance in chances) or not math.isclose(
        sum(chances), 1.0, abs_tol=_CHANCE_TOLERANCE
    ):
        raise ValueError(f"{game.value}'s key group chances must be >= 0 and sum to 1")

    # Each group's members by registry id; one naming no key is refused
    members = torch.zeros((len(ordered), len(registry)), dtype=torch.bool)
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
    cumulative = torch.tensor(chances, dtype=torch.float64).cumsum(0).float()
    cumulative[-1] = 1.0
    return GameKeyGroups(cumulative.to(device), members.to(device))
