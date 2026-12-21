"""The host forms of the chunk selections (HostSelection,
../step_planning/host_selections.py): PlannedRateSelection,
PlannedCountSelection, PlannedOneChunkByChance, PlannedKeyGroupSelection
(key groups, deck groups and fixed keys alike, widened to subtrees) and
PlannedKeySelection (fixed keys exactly, the form ExpandFields takes:
ExpansionSelectionSpec). Each chooses among real slots (weight > 0) and
draws on numpy from the caller's generator. Its distribution matches the
device selection's (chunk_selections.py), not its draws; for the widened
key groups only where no key is deeper than a card's pointers (a field
run), since the device form does not widen.

Subtree widening (plans/step_planner.md, "Subtree masking"): a selected
key selects its whole subtree, and an ancestor of a selected key is
selected too (a key deeper than a card's pointers reach is hidden
through the nearest ancestor the card holds). Each chosen slot has a
target key: the outermost selected key it falls under, or its own key
when it is such an ancestor. Subtree masking masks each card's slots of
one target as one chunk.
"""

from dataclasses import dataclass
from typing import Mapping, Protocol

import numpy as np

from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.key_tree import KeyTree
from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.host_selections import HostSelection


class ExpansionSelectionSpec(Protocol):
    """A selection spec ExpandFields can choose with: its host form over
    the selected keys themselves, never widened to subtrees (an expansion
    opens the pointers it names)."""

    def expansion_selection(self, tables: ChunkTables) -> HostSelection:
        """Its unwidened host form over the run's tables (once per run).

        Inputs: tables. Output: HostSelection. Side effects: none.
        Exceptions: ValueError if it cannot select in tables' run.
        """
        ...


@dataclass(frozen=True)
class PlannedRateSelection:
    """Each real slot independently, with chance rate (RateSelection's
    form).

    rate: in [0, 1] (RateSelection checks it).
    """

    rate: float

    @property
    def draws_randomly(self) -> bool:
        """As HostSelection: a rate of 0 or 1 chooses nothing or all."""
        return 0.0 < self.rate < 1.0

    def chosen(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> np.ndarray:
        """As HostSelection.chosen (one draw per slot, real or not).

        Example:
            >>> PlannedRateSelection(0.5).chosen(cards, shapes, generator).mean()
        """
        draws = generator.random(len(cards.pointers.ids))
        return (draws < self.rate) & cards.real


@dataclass(frozen=True)
class PlannedCountSelection:
    """Per card, a count uniform in [low, high], then that many of its
    real slots at random, all of them when it has fewer (CountSelection's
    form; drawn for every card, absent ones included).

    low, high: 0 <= low <= high (CountSelection checks them).
    """

    low: int
    high: int

    @property
    def draws_randomly(self) -> bool:
        """As HostSelection: a count of 0 chooses nothing."""
        return self.high > 0

    def chosen(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> np.ndarray:
        """As HostSelection.chosen: each slot's rank in a random order of
        its card's real slots (the others ranked after them), kept below
        the card's count.

        Example:
            >>> PlannedCountSelection(1, 1).chosen(cards, shapes, generator).sum()
        """
        pointers, real = cards.pointers, cards.real
        owners = pointers.owners()
        counts = generator.integers(self.low, self.high + 1, cards.card_count)
        ranks = _random_ranks(owners, pointers.offsets, real, generator)
        return real & (ranks < counts[owners])


@dataclass(frozen=True)
class PlannedOneChunkByChance:
    """Per card, with probability chance, one of its real slots at
    random; otherwise none (OneChunkByChance's form).

    chance: in [0, 1] (OneChunkByChance checks it).
    """

    chance: float

    @property
    def draws_randomly(self) -> bool:
        """As HostSelection: a chance of 0 chooses nothing."""
        return self.chance > 0.0

    def chosen(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> np.ndarray:
        """As HostSelection.chosen: a draw per card, then the card's
        lowest-ranked real slot where it hit.

        Example:
            >>> PlannedOneChunkByChance(1.0).chosen(cards, shapes, generator).sum()
        """
        pointers, real = cards.pointers, cards.real
        owners = pointers.owners()

        # Which cards hit, then each hit card's first real slot in a random order
        hits = generator.random(cards.card_count) < self.chance
        ranks = _random_ranks(owners, pointers.offsets, real, generator)
        return real & hits[owners] & (ranks == 0)


@dataclass(frozen=True, eq=False)
class HostKeyGroups:
    """One game's key groups, widened.

    cumulative: float64 [G], the groups' cumulative chances (last 1.0),
        in the device form's order (groups sorted by key names).
    targets: int32 [G, K]: for group g and a slot's key k, the key the
        slot is chosen under (subtree widening), NO_KEY when not chosen.
    """

    cumulative: np.ndarray
    targets: np.ndarray

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if the shapes or dtypes disagree, or the
        last cumulative chance is not 1."""
        cumulative, targets = self.cumulative, self.targets
        if (
            cumulative.dtype != np.float64
            or cumulative.ndim != 1
            or len(cumulative) < 1
            or targets.dtype != np.int32
            or targets.ndim != 2
            or targets.shape[0] != len(cumulative)
        ):
            raise ValueError(
                f"key groups need float64 [G >= 1] chances and int32 [G, K] "
                f"targets, got {cumulative.dtype} {cumulative.shape} and "
                f"{targets.dtype} {targets.shape}"
            )
        if cumulative[-1] != 1.0:
            raise ValueError(f"the last cumulative chance is {cumulative[-1]}, not 1")


@dataclass(frozen=True, eq=False)
class PlannedKeyGroupSelection:
    """Per card, one key group drawn from its game's groups; the chosen
    slots are its real slots with a target in the group (KeyGroupSelection's
    form, widened to subtrees). A game without groups has nothing chosen.

    groups: game -> its HostKeyGroups.
    """

    groups: Mapping[GameId, HostKeyGroups]

    @property
    def draws_randomly(self) -> bool:
        """As HostSelection: a game with one group always draws it."""
        return any(len(game.cumulative) > 1 for game in self.groups.values())

    def chosen(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> np.ndarray:
        """As HostSelection.chosen: the slots targets_drawn gives a key.

        Example:
            >>> selection.chosen(cards, shapes, generator).any()
        """
        return self.targets_drawn(cards, shapes, generator) != KeyRegistry.NO_KEY

    def targets_drawn(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> np.ndarray:
        """Each slot's target key under its card's drawn group (NO_KEY for
        an unchosen slot, a slot of weight 0, or a game without groups).
        The one draw chosen and subtree masking share.

        Inputs: as HostSelection.chosen.
        Output: int32 [slots], registry ids.
        Side effects: advances generator (one draw per card, for a game
            with groups). Exceptions: none.

        Example:
            >>> selection.targets_drawn(cards, shapes, generator)
        """
        groups = self.groups.get(cards.game)
        if groups is None:
            return np.full(len(cards.pointers.ids), KeyRegistry.NO_KEY, np.int32)

        # Each card's group, by its uniform draw against the cumulative chances
        drawn = _drawn_groups(groups.cumulative, cards.card_count, generator)

        # Each real slot's target under its card's group
        owners = cards.pointers.owners()
        keys = shapes.chunk_key_ids[cards.pointers.ids]
        result = groups.targets[drawn[owners], keys]
        return np.where(cards.real, result, KeyRegistry.NO_KEY).astype(np.int32)


def host_key_groups_of(
    cumulative: np.ndarray, members: np.ndarray, tree: KeyTree
) -> HostKeyGroups:
    """One game's groups widened to subtrees: each group's targets from
    its member keys (host arrays, so a spec can build it directly at 2h).

    Inputs: cumulative (float [G], last 1), members (bool [G, K], each
        group's selected registry ids), tree (the run's KeyTree).
    Output: HostKeyGroups.
    Side effects: none. Exceptions: ValueError as HostKeyGroups.

    Example:
        >>> host_key_groups_of(np.ones(1), members, tables.key_tree).targets.shape
        (1, K)
    """
    result = np.zeros(members.shape, dtype=np.int32)

    # Each group's targets (a loop over groups, never over cards)
    for group, selected in enumerate(members):
        result[group] = _group_targets(np.flatnonzero(selected), tree)
    return HostKeyGroups(np.asarray(cumulative, dtype=np.float64), result)


@dataclass(frozen=True, eq=False)
class PlannedKeySelection:
    """Per game, the real slots whose key is one of its fixed keys,
    exactly (FixedKeysSpec.expansion_selection: the form ExpandFields takes, which
    opens the selected keys themselves; unwidened, a descendant key is
    not chosen). A game it does not name has nothing chosen.

    keys: game -> bool [K], registry ids chosen (NO_KEY, id 0, never).
    """

    keys: Mapping[GameId, np.ndarray]

    @property
    def draws_randomly(self) -> bool:
        """As HostSelection: False (a fixed choice)."""
        return False

    def chosen(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> np.ndarray:
        """As HostSelection.chosen (draws nothing).

        Example:
            >>> selection.chosen(cards, shapes, generator).any()
        """
        ids = cards.pointers.ids
        keys = self.keys.get(cards.game)
        if keys is None:
            return np.zeros(len(ids), dtype=bool)
        return keys[shapes.chunk_key_ids[ids]] & cards.real


def _group_targets(selected: np.ndarray, tree: KeyTree) -> np.ndarray:
    """One group's targets: every key under a selected key targets the
    outermost selected key above it (or itself); every ancestor of a
    selected key not under one targets itself; the rest NO_KEY.

    Private helper - single consumer is host_key_groups_of.
    Inputs: selected (int registry ids), tree.
    Output: int32 [K]. Side effects: none. Exceptions: none.
    """
    result = np.full(len(tree.parents), KeyRegistry.NO_KEY, dtype=np.int32)
    keys = [int(k) for k in selected if k != KeyRegistry.NO_KEY]

    # Each selected key's subtree, deepest first, so the outermost wins
    for key in sorted(keys, key=lambda k: len(tree.ancestors_of(k)), reverse=True):
        result[tree.subtree_mask([key])] = key

    # Each ancestor no selected key covers hides the field through itself
    for key in keys:
        for ancestor in tree.ancestors_of(key):
            if result[ancestor] == KeyRegistry.NO_KEY:
                result[ancestor] = ancestor
    return result


def _drawn_groups(
    cumulative: np.ndarray, cards: int, generator: np.random.Generator
) -> np.ndarray:
    """A group index per card, by inverse CDF (searchsorted).

    Private helper - single consumer is PlannedKeyGroupSelection.targets_drawn.
    Inputs: cumulative (float64 [G]), cards, generator.
    Output: int64 [cards] in [0, G). Side effects: advances generator.
    Exceptions: none.
    """
    draws = generator.random(cards)
    drawn = np.searchsorted(cumulative, draws, side="right")
    return np.minimum(drawn, len(cumulative) - 1).astype(np.int64)


def _random_ranks(
    owners: np.ndarray,
    offsets: np.ndarray,
    real: np.ndarray,
    generator: np.random.Generator,
) -> np.ndarray:
    """Each slot's rank (0 first) in a random order of its card's real
    slots, the card's other slots ranked after them.

    Private helper - consumers are PlannedCountSelection.chosen and
    PlannedOneChunkByChance.chosen.
    Inputs: owners (int64 [slots], each slot's card, non-decreasing),
        offsets (int64 [cards + 1]), real (bool [slots]), generator.
    Output: int64 [slots]. Side effects: advances generator.
    Exceptions: none.
    """
    scores = np.where(real, generator.random(len(owners)), 2.0)

    # Sort by card, then score; a slot's rank is its place in its card
    order = np.lexsort((scores, owners))
    result = np.empty(len(owners), dtype=np.int64)
    result[order] = np.arange(len(owners)) - offsets[owners[order]]
    return result
