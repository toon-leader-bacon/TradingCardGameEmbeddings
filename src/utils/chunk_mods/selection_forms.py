"""The host forms of the chunk selections (HostSelection,
../step_planning/host_selections.py): RateSelection,
CountSelection, OneChunkByChance, KeyGroupSelection
(key groups, deck groups and fixed keys alike, widened to subtrees) and
ExactKeySelection (fixed keys exactly, the form ExpandFields takes:
ExpansionSelectionSpec). Each chooses among real slots (weight > 0) and
draws on numpy from the caller's generator. The specs that build them
are in chunk_selections.py. All but ExactKeySelection are
ChunkSelections (form_protocols.py): each builds the stage-2 mask over
itself (mask_over), a slot mask or, for key groups, a subtree mask.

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
from src.utils.chunk_mods.form_protocols import ChunkPointerMod
from src.utils.chunk_mods.pointer_mod_forms import MaskChunks, SubtreeMask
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
class RateSelection:
    """Each real slot independently, with chance rate (RateSelectionSpec's
    form).

    rate: in [0, 1] (RateSelectionSpec checks it).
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
            >>> RateSelection(0.5).chosen(cards, shapes, generator).mean()
        """
        draws = generator.random(len(cards.pointers.ids))
        return (draws < self.rate) & cards.real

    def mask_over(self, masked: Mapping[GameId, np.ndarray]) -> ChunkPointerMod:
        """As ChunkSelection: slot by slot (slot_mask_over)."""
        return slot_mask_over(self, masked)


@dataclass(frozen=True)
class CountSelection:
    """Per card, a count uniform in [low, high], then that many of its
    real slots at random, all of them when it has fewer (CountSelectionSpec's
    form; drawn for every card, absent ones included).

    low, high: 0 <= low <= high (CountSelectionSpec checks them).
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
            >>> CountSelection(1, 1).chosen(cards, shapes, generator).sum()
        """
        pointers, real = cards.pointers, cards.real
        owners = pointers.owners()
        counts = generator.integers(self.low, self.high + 1, cards.card_count)
        ranks = _random_ranks(owners, pointers.offsets, real, generator)
        return real & (ranks < counts[owners])

    def mask_over(self, masked: Mapping[GameId, np.ndarray]) -> ChunkPointerMod:
        """As ChunkSelection: slot by slot (slot_mask_over)."""
        return slot_mask_over(self, masked)


@dataclass(frozen=True)
class OneChunkByChance:
    """Per card, with probability chance, one of its real slots at
    random; otherwise none (OneChunkByChanceSpec's form).

    chance: in [0, 1] (OneChunkByChanceSpec checks it).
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
            >>> OneChunkByChance(1.0).chosen(cards, shapes, generator).sum()
        """
        pointers, real = cards.pointers, cards.real
        owners = pointers.owners()

        # Which cards hit, then each hit card's first real slot in a random order
        hits = generator.random(cards.card_count) < self.chance
        ranks = _random_ranks(owners, pointers.offsets, real, generator)
        return real & hits[owners] & (ranks == 0)

    def mask_over(self, masked: Mapping[GameId, np.ndarray]) -> ChunkPointerMod:
        """As ChunkSelection: slot by slot (slot_mask_over)."""
        return slot_mask_over(self, masked)


@dataclass(frozen=True, eq=False)
class HostKeyGroups:
    """One game's key groups, widened. Built by host_key_groups_of, the one
    place targets and heads are derived together (__post_init__ checks
    their shapes, not that they agree).

    cumulative: float64 [G], the groups' cumulative chances (last 1.0),
        groups sorted by key names (key_group_selection_of).
    targets: int32 [G, K]: for group g and a slot's key k, the key the
        slot is chosen under (subtree widening), NO_KEY when not chosen.
    heads: bool [G, K]: each group's outermost selected keys (a selected
        key under no other selected key), the keys whose subtrees it
        masks whole. Not derivable from targets, where an uncovered
        ancestor of a selected key targets itself too.
    """

    cumulative: np.ndarray
    targets: np.ndarray
    heads: np.ndarray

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
            or self.heads.dtype != np.bool_
            or self.heads.shape != targets.shape
        ):
            raise ValueError(
                f"key groups need float64 [G >= 1] chances, int32 [G, K] "
                f"targets and bool [G, K] heads, got {cumulative.dtype} "
                f"{cumulative.shape}, {targets.dtype} {targets.shape} and "
                f"{self.heads.dtype} {self.heads.shape}"
            )
        if cumulative[-1] != 1.0:
            raise ValueError(f"the last cumulative chance is {cumulative[-1]}, not 1")


@dataclass(frozen=True, eq=False)
class KeyGroupSelection:
    """Per card, one key group drawn from its game's groups; the chosen
    slots are its real slots with a target in the group (widened to
    subtrees). A game without groups has nothing chosen.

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

    def certain_heads(self, game: GameId) -> frozenset[int]:
        """The outermost selected keys every card of game draws: its one
        group's heads when the game has exactly one group (chance 1);
        empty for several groups (the draw varies), for a game it holds no
        groups for, and for a single group that selects nothing.

        Inputs: game. Output: frozenset of registry ids.
        Side effects: none. Exceptions: none.

        Example:
            >>> FixedKeysSpec(FixedKeys.of({GameId.MTG: ["rarity"]})
            ...     ).built(context).certain_heads(GameId.MTG)
            frozenset({7})
        """
        groups = self.groups.get(game)
        if groups is None or len(groups.cumulative) != 1:
            return frozenset()
        return frozenset(int(key) for key in np.flatnonzero(groups.heads[0]))

    def mask_over(self, masked: Mapping[GameId, np.ndarray]) -> ChunkPointerMod:
        """As ChunkSelection: a subtree mask (a masked key hides its
        subtree as one chunk)."""
        return SubtreeMask(self, masked)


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

    # Heads: the selected keys that are their own target (one under
    # another selected key targets that key instead); NO_KEY never
    heads = members & (result == np.arange(members.shape[1], dtype=np.int32))
    heads[:, KeyRegistry.NO_KEY] = False
    return HostKeyGroups(np.asarray(cumulative, dtype=np.float64), result, heads)


@dataclass(frozen=True, eq=False)
class ExactKeySelection:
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


def slot_mask_over(
    selection: HostSelection, masked: Mapping[GameId, np.ndarray]
) -> ChunkPointerMod:
    """The slot-wise mask over selection: the one mask_over body every
    selection of slots shares.

    Inputs: selection, masked (run_wide_masked_ids).
    Output: MaskChunks. Side effects: none. Exceptions: none.

    Example:
        >>> slot_mask_over(RateSelection(0.1), masked)
        MaskChunks(...)
    """
    return MaskChunks(selection, masked)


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

    Private helper - single consumer is KeyGroupSelection.targets_drawn.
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

    Private helper - consumers are CountSelection.chosen and
    OneChunkByChance.chosen.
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
