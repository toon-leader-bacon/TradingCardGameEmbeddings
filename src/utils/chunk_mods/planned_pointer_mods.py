"""The host forms of the stage-2 mods (HostPointerMod,
../step_planning/pointer_mods.py): PlannedDrop (DropEdit), PlannedMask
(MaskEdit under a rate, count or chance selection), PlannedSubtreeMask
(MaskEdit under a key-group selection: "Subtree masking",
plans/step_planner.md) and PlannedShuffle (ShuffleChunks). Each returns
new cards with every card's slots kept, draws only from the caller's
generator, and matches its device mod's distribution, not its draws.

Masking reads the segment's own game's masked chunks, as run-wide ids,
so a chunk borrowed from another game (whose key is another game's
registry id) stays unmasked, as on the device.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.planned_selections import PlannedKeyGroupSelection
from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.host_selections import HostSelection

# A key with no masked chunk in a game (a whole-card key, or none)
NO_MASKED_CHUNK = -1


@dataclass(frozen=True, eq=False)
class PlannedDrop:
    """The chosen slots' weights become 0 (DropEdit's form).

    selection: which slots.
    """

    selection: HostSelection

    @property
    def draws_randomly(self) -> bool:
        """As HostPointerMod: its selection's."""
        return self.selection.draws_randomly

    def applied_to(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> HostCardChunks:
        """As HostPointerMod.applied_to.

        Example:
            >>> PlannedDrop(PlannedRateSelection(0.1)).applied_to(cards, shapes, generator)
        """
        chosen = self.selection.chosen(cards, shapes, generator)
        return cards.with_slots(
            cards.pointers.ids, np.where(chosen, np.float32(0.0), cards.weights)
        )


@dataclass(frozen=True, eq=False)
class PlannedMask:
    """The chosen slots become their own key's masked chunk in the
    segment's game, weight kept (MaskEdit's form under a selection of
    slots, not of keys). A slot whose key has none is left as it is.

    selection: which slots.
    masked: game -> int32 [K], each registry key's masked chunk as a
        run-wide id (NO_MASKED_CHUNK where the game has none).
    """

    selection: HostSelection
    masked: Mapping[GameId, np.ndarray]

    @property
    def draws_randomly(self) -> bool:
        """As HostPointerMod: its selection's."""
        return self.selection.draws_randomly

    def applied_to(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> HostCardChunks:
        """As HostPointerMod.applied_to.

        Example:
            >>> PlannedMask(PlannedOneChunkByChance(0.5), masked).applied_to(
            ...     cards, shapes, generator)
        """
        result_ids = cards.pointers.ids.copy()

        # The chosen slots whose key the game has a masked chunk for
        chosen = self.selection.chosen(cards, shapes, generator)
        masked_ids = self.masked[cards.game][shapes.chunk_key_ids[result_ids]]
        maskable = chosen & (masked_ids != NO_MASKED_CHUNK)

        # Swap their ids, keep every weight
        result_ids[maskable] = masked_ids[maskable]
        return cards.with_slots(result_ids, cards.weights)


@dataclass(frozen=True, eq=False)
class PlannedSubtreeMask:
    """Per card and target key of its drawn group, the first slot in slot
    order under that target becomes the target's masked chunk; every
    other slot under it drops to weight 0 (MaskEdit's form under a key
    group selection). So a card's subtree, a filled chunk and a same-game
    borrowed chunk of the key collapse to one masked chunk, and a masked
    field reveals neither its children's count nor their names. A target
    with no masked chunk in the game would leave its slots as they are,
    but none occurs: every target is one of the game's own keys (an
    ancestor target included), and a chunk snapshot holds a masked chunk
    for every key it has (checked when it loads). At base depth 1 (one
    slot per key per card) it equals MaskEdit.

    selection: the widened key groups (targets_drawn).
    masked: as PlannedMask's.
    """

    selection: PlannedKeyGroupSelection
    masked: Mapping[GameId, np.ndarray]

    @property
    def draws_randomly(self) -> bool:
        """As HostPointerMod: its selection's."""
        return self.selection.draws_randomly

    def applied_to(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> HostCardChunks:
        """As HostPointerMod.applied_to.

        Example:
            >>> PlannedSubtreeMask(groups, masked).applied_to(cards, shapes, generator)
        """
        result_ids = cards.pointers.ids.copy()
        result_weights = cards.weights.copy()

        # Each slot's target, and whether the game has a masked chunk for it
        targets = self.selection.targets_drawn(cards, shapes, generator)
        masked_ids = self.masked[cards.game][targets]
        maskable = np.flatnonzero(masked_ids != NO_MASKED_CHUNK)

        # Per (card, target), the first maskable slot keeps the masked
        # chunk; the rest drop to weight 0
        first = _first_per_card_and_key(
            cards.pointers.owners()[maskable], targets[maskable]
        )
        result_ids[maskable[first]] = masked_ids[maskable[first]]
        result_weights[np.delete(maskable, first)] = 0.0
        return cards.with_slots(result_ids, result_weights)


@dataclass(frozen=True)
class PlannedShuffle:
    """Each card's slots (ids and weights together) in a random order
    (ShuffleChunks' form)."""

    @property
    def draws_randomly(self) -> bool:
        """As HostPointerMod: True."""
        return True

    def applied_to(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> HostCardChunks:
        """As HostPointerMod.applied_to: one sort by (card, random score),
        no loop over cards.

        Example:
            >>> PlannedShuffle().applied_to(cards, shapes, generator)
        """
        owners = cards.pointers.owners()
        order = np.lexsort((generator.random(len(owners)), owners))
        return cards.with_slots(cards.pointers.ids[order], cards.weights[order])


def run_wide_masked_ids(tables: ChunkTables) -> Mapping[GameId, np.ndarray]:
    """Each run game's masked chunk per registry key as run-wide ids (its
    local ids offset by its chunk start; NO_MASKED_CHUNK where it has
    none, NO_KEY's entry among them, so a slot with no target indexes
    NO_MASKED_CHUNK), read back once per run.

    Inputs: tables. Output: game -> int32 [K].
    Side effects: one host read per game. Exceptions: none.

    Example:
        >>> run_wide_masked_ids(tables)[GameId.MTG].shape
        (K,)
    """
    result: dict[GameId, np.ndarray] = {}
    for game in tables.games:
        chunks = tables.chunks_of(game)
        local = chunks.masked_chunk_ids.cpu().numpy().astype(np.int64)
        run_wide = np.where(
            local == chunks.pad_row, NO_MASKED_CHUNK, local + tables.chunk_starts[game]
        )
        run_wide[KeyRegistry.NO_KEY] = NO_MASKED_CHUNK
        result[game] = run_wide.astype(np.int32)
    return MappingProxyType(result)


def _first_per_card_and_key(owners: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Positions of each (card, key) pair's first occurrence, the inputs in
    slot order (np.unique over one combined code).

    Private helper - single consumer is PlannedSubtreeMask.applied_to.
    Inputs: owners (int64 [n], non-decreasing), keys (int32 [n]).
    Output: int64 positions into the inputs, ascending.
    Side effects: none. Exceptions: none.
    """
    codes = owners.astype(np.int64) * (int(keys.max(initial=0)) + 1) + keys
    _, first = np.unique(codes, return_index=True)
    return np.sort(first).astype(np.int64)
