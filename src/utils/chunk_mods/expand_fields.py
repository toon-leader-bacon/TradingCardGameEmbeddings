"""ExpandFields: a stage-1 mod that replaces chosen pointers by their
frontier depth levels down (or every leaf below them), so a dojo trained
at a coarse base depth sees some fields finely. Host only: it runs
through the step planner, and the device path refuses it.

ExpandFieldsSpec (config `kind: expand`) -> ExpandFields (built once per
run, holding its host selection) -> PlannedExpandFields (its host form,
planned_chains_of). A composed chain holds at most one, which never
expands inside a key the chain's fixed-key masks select (with_skipped_keys,
filled in by DojoBuildContext.dojo_chains).
"""

from dataclasses import dataclass, replace

import numpy as np
import torch

from src.data_refinement.card_chunking.frontier_depth import (
    AllLeaves,
    FrontierDepth,
    Levels,
)
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.key_tree import KeyTree
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.planned_selections import PlannedSelectionSpec
from src.utils.chunk_mods.staged_chain import StagedChain
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.host_selections import HostSelection
from src.utils.step_planning.mod_stage import ModStage
from src.utils.step_planning.size_mods import ModDecisions


@dataclass(frozen=True)
class ExpandFieldsSpec:
    """Which pointers to expand (rate, count or fixed keys; deck key
    groups have no host form and are refused at parsing) and how far.

    selection: a selection spec with a host form.
    depth: the frontier each chosen pointer is replaced by (AllLeaves:
        every leaf below it).
    """

    selection: PlannedSelectionSpec
    depth: FrontierDepth = AllLeaves()

    def built(self, context: ChunkModContext) -> "ExpandFields":
        """The mod over the run's tables, expanding everywhere (no keys
        skipped until a composed chain fills them in).

        Inputs: context. Output: ExpandFields. Side effects: none.
        Exceptions: ValueError as the selection's planned (a fixed key the
            run cannot mask).

        Example:
            >>> ExpandFieldsSpec(RateSelection(0.5)).built(context)
        """
        return ExpandFields(
            self.selection.planned(context.tables), self.depth, frozenset()
        )


@dataclass(frozen=True, eq=False)
class ExpandFields:
    """A ChunkMod in stage 1 for the chains, a SizeMod for the planner.

    selection: its host selection, over the pointers it may expand.
    depth: as ExpandFieldsSpec.
    skipped: registry ids of the composed chain's fixed-key masked keys;
        it never expands a pointer whose key is one of them or below one.
    """

    selection: HostSelection
    depth: FrontierDepth
    skipped: frozenset[int]

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for depth 0 (a pointer's frontier at 0
        levels is itself: it would open nothing)."""
        if self.depth == Levels(0):
            raise ValueError("an expansion needs depth -1 (every leaf) or >= 1")

    @property
    def draws_randomly(self) -> bool:
        """As ChunkMod: its selection's."""
        return self.selection.draws_randomly

    @property
    def stage(self) -> ModStage:
        """As ChunkMod: SIZE_CHANGING."""
        return ModStage.SIZE_CHANGING

    @property
    def added_slots(self) -> int:
        """As ChunkMod: 0; it adds no ids, and the planner's width clamp
        bounds its expansions."""
        return 0

    def applied_to(
        self,
        batch: ChunkBatch,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """The device path cannot open a pointer, so it refuses.

        Inputs: as ChunkMod. Output: never.
        Side effects: none.
        Exceptions: ValueError, always.
        """
        raise ValueError(
            "ExpandFields runs only through the step planner "
            "(plans/step_planner.md); the device assembler cannot expand"
        )

    def skipping(self, key_ids: frozenset[int]) -> "ExpandFields":
        """This mod, also skipping key_ids and everything below them (a
        new value).

        Inputs: key_ids (registry ids). Output: ExpandFields.
        Side effects: none. Exceptions: none.

        Example:
            >>> expand.skipping(frozenset({attacks_id})).skipped
        """
        return replace(self, skipped=self.skipped | key_ids)

    def planned(self, tables: ChunkTables) -> "PlannedExpandFields":
        """As SizeMod.planned: the skipped keys widened to their subtrees
        (KeyTree), as a registry mask.

        Example:
            >>> expand.planned(tables).skipped.shape
        """
        return PlannedExpandFields(
            self.selection, self.depth, _subtree_mask(tables.key_tree, self.skipped)
        )


@dataclass(frozen=True, eq=False)
class PlannedExpandFields:
    """ExpandFields' host form. Among each card's own pointers that can
    open (not a leaf, key not skipped), the selection chooses; each chosen
    pointer is replaced by its frontier at depth, in slot order, where a
    chunk of a skipped key counts as a leaf (the walk stops there, so a
    masked subtree stays one pointer while its ancestors open around it).
    A pointer with one child opens too: a finer chunk at no width. Ids
    earlier mods add are never expanded.

    selection, depth: ExpandFields'. skipped: bool [K], keys it never
        opens (the masked keys and their descendants).
    """

    selection: HostSelection
    depth: FrontierDepth
    skipped: np.ndarray

    @property
    def depths_read(self) -> frozenset[FrontierDepth]:
        """As PlannedMod: none (it reads each chunk's next level)."""
        return frozenset()

    def max_added(self, game: GameId) -> int:
        """As PlannedMod: 0 (expansions are clamped, not counted)."""
        return 0

    def decided(
        self,
        cards: HostCardChunks,
        earlier: tuple[ModDecisions, ...],
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> ModDecisions:
        """As PlannedMod.decided: the pointers it opens and each card's
        net slots (frontier size - 1 per opened pointer).

        Example:
            >>> expand.decided(cards, (), shapes, generator).expansion
        """
        pointers = cards.pointers

        # The pointers that can open
        can_open = _openable(pointers.ids, shapes, self.skipped)

        # The selection chooses among those alone
        eligible = HostCardChunks(cards.game, pointers.kept(can_open), cards.absent)
        chosen = self.selection.chosen(eligible, shapes, generator)
        slots = np.flatnonzero(can_open)[chosen]

        # Each opened pointer's card, its position there, and its growth
        owners = pointers.owners()[slots]
        frontiers = _frontiers_stopping(
            pointers.ids[slots], self.depth, shapes, self.skipped
        )
        opened = CsrIds.of_lengths(
            np.bincount(owners, minlength=cards.card_count),
            (slots - pointers.offsets[owners]).astype(np.int32),
        )
        expansion = np.bincount(
            owners, weights=frontiers.lengths - 1, minlength=cards.card_count
        ).astype(np.int64)
        return ModDecisions.opening(opened, expansion)

    def written(
        self,
        cards: HostCardChunks,
        decisions: ModDecisions,
        expanded: np.ndarray,
        shapes: ForestShapes,
    ) -> HostCardChunks:
        """As PlannedMod.written: each opened pointer of an expanded card
        replaced by its frontier (the same walk as decided), every other
        id kept, in order.

        Example:
            >>> expand.written(cards, decisions, expanded, shapes).pointers.lengths
        """
        pointers = cards.pointers
        opens = _opened_slots(pointers, decisions.opened, expanded)
        frontiers = _frontiers_stopping(
            pointers.ids[opens], self.depth, shapes, self.skipped
        )
        return HostCardChunks(
            cards.game, _replaced(pointers, opens, frontiers), cards.absent
        )


def expansions_in(chain: StagedChain) -> tuple[ExpandFields, ...]:
    """chain's ExpandFields, in chain order.

    Inputs: chain. Output: tuple. Side effects: none. Exceptions: none.

    Example:
        >>> len(expansions_in(train))
        1
    """
    return tuple(mod for mod in chain.size_mods if isinstance(mod, ExpandFields))


def with_skipped_keys(chain: StagedChain, key_ids: frozenset[int]) -> StagedChain:
    """chain with its ExpandFields skipping key_ids too (a new chain; the
    same chain when it holds none).

    Inputs: chain, key_ids (registry ids of the chain's fixed-key masks).
    Output: StagedChain. Side effects: none. Exceptions: none.

    Example:
        >>> with_skipped_keys(train, frozenset(masked_ids))
    """
    size_mods = tuple(
        mod.skipping(key_ids) if isinstance(mod, ExpandFields) else mod
        for mod in chain.size_mods
    )
    return replace(chain, size_mods=size_mods)


def _subtree_mask(tree: KeyTree, key_ids: frozenset[int]) -> np.ndarray:
    """key_ids and every descendant of theirs, as a registry mask.

    Private helper - single consumer is ExpandFields.planned.
    Inputs: tree, key_ids (registry ids). Output: bool [K].
    Side effects: none. Exceptions: IndexError for an id outside [0, K).
    """
    result = np.zeros(len(tree.parents), dtype=bool)
    for key_id in key_ids:
        result[[key_id, *tree.descendants_of(key_id)]] = True
    return result


def _opened_slots(pointers: CsrIds, opened: CsrIds, expanded: np.ndarray) -> np.ndarray:
    """Which slots of pointers are opened and on an expanded card.

    Private helper - single consumer is PlannedExpandFields.written.
    Inputs: pointers (the cards now), opened (positions per card, among
        each card's first ids), expanded (bool [cards]).
    Output: bool [len(pointers.ids)]. Side effects: none.
    Exceptions: none.
    """
    result = np.zeros(len(pointers.ids), dtype=bool)
    owners = opened.owners()
    kept = expanded[owners]
    result[pointers.offsets[owners][kept] + opened.ids[kept]] = True
    return result


def _openable(ids: np.ndarray, shapes: ForestShapes, skipped: np.ndarray) -> np.ndarray:
    """Which ids can open: not a leaf (a leaf's next level is itself) and
    of a key not skipped.

    Private helper - single consumer is PlannedExpandFields.decided.
    Inputs: ids (run-wide), shapes, skipped (bool [K]).
    Output: bool [len(ids)]. Side effects: none. Exceptions: none.
    """
    next_level = shapes.next_level
    starts = next_level.offsets[ids]
    leaf = (next_level.lengths[ids] == 1) & (next_level.ids[starts] == ids)
    return ~leaf & ~skipped[shapes.chunk_key_ids[ids]]


def _frontiers_stopping(
    ids: np.ndarray, depth: FrontierDepth, shapes: ForestShapes, skipped: np.ndarray
) -> CsrIds:
    """Each id's frontier at depth, one row per id, a chunk of a skipped
    key standing as a leaf: a level loop (ForestShapes.levels_to levels),
    every unstopped id at once replaced by its next level.

    Private helper - consumers are PlannedExpandFields.decided and written.
    Inputs: ids (run-wide), depth, shapes, skipped (bool [K]).
    Output: CsrIds of len(ids) rows. Side effects: none. Exceptions: none.
    """
    result = CsrIds(np.arange(len(ids) + 1, dtype=np.int64), ids.astype(np.int32))
    for _ in range(shapes.levels_to(depth)):
        moving = ~skipped[shapes.chunk_key_ids[result.ids]]
        result = _replaced(
            result, moving, shapes.next_level.rows_of(result.ids[moving])
        )
    return result


def _replaced(rows: CsrIds, opens: np.ndarray, replacements: CsrIds) -> CsrIds:
    """rows with each open id replaced by its row of replacements (in
    open-id order), every other id kept, rows kept.

    Private helper - consumers are PlannedExpandFields.written and
    _frontiers_stopping.
    Inputs: rows, opens (bool [len(rows.ids)]), replacements (one row per
        open id).
    Output: CsrIds of rows.row_count rows. Side effects: none.
    Exceptions: none.
    """
    ids = rows.ids

    # Each id's length in the result, and where it starts
    lengths = np.ones(len(ids), dtype=np.int64)
    lengths[opens] = replacements.lengths
    starts = np.cumsum(lengths) - lengths

    # Kept ids copy themselves; open ids their replacement, in order
    result = np.empty(int(lengths.sum()), dtype=np.int32)
    result[starts[~opens]] = ids[~opens]
    owners = replacements.owners()
    within = np.arange(len(replacements.ids)) - replacements.offsets[owners]
    result[starts[opens][owners] + within] = replacements.ids

    # Each row's new length
    row_lengths = np.bincount(
        rows.owners(), weights=lengths, minlength=rows.row_count
    ).astype(np.int64)
    return CsrIds.of_lengths(row_lengths, result)
