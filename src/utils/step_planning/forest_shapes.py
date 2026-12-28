"""ForestShapes: the run's X shape tables, host only, in run-wide chunk
ids: what the step planner prices and writes card pointers from.

Run-wide ids are each game's local chunk ids offset by its start in the
run's one table (ChunkTables.chunk_starts); run-wide card indices are
each game's card snapshot rows offset by its card start. Built once per
run from the chunk snapshots X was built from. Shape data only: no mod
tables (a mod's host form carries its own).

A node's frontier at depth k is the nodes k levels below it, plus any
leaf reached sooner (FrontierDepth). A card's pointers at base depth k
are its root's frontier at k; a card without a root (the field
chunker's) has its top-level chunks' frontier at k - 1, so base depth 0
is refused for it. The frontier walk (frontiers_of) is a level loop over
every id at once, at most D_max levels, each level one gather through
next_level (each chunk's children, or itself when a leaf): never
recursion, never a loop over cards.
"""

from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Iterable, Mapping

import numpy as np

from src.data_refinement.card_chunking.chunkers import chunker_of
from src.data_refinement.card_chunking.frontier_depth import (
    ROOT_DEPTH,
    AllLeaves,
    FrontierDepth,
    Levels,
)
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.data_refinement.snapshots.columns import NO_ROOT_CHUNK_ID
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.step_planning.csr_ids import CsrIds


@dataclass(frozen=True, eq=False)
class ForestShapes:
    """The run's forest, host only, run-wide ids.

    chunk_starts: game -> its first run-wide chunk id (ChunkTables').
    card_starts: game -> its first run-wide card index.
    next_level: run-wide chunk id -> the ids one level below it: its
        children, or itself when a leaf (masked chunks and pads are).
    frontier_sizes: int32 [chunks, D_max + 1]; [c, k] is the size of c's
        frontier at depth k (column D_max: every leaf); 1 for a leaf.
    chunk_key_ids: int32 [chunks], registry ids (ChunkTables').
    card_pointers: base depth -> each run-wide card's pointers there
        (empty for the Unknown row), for the run's base depths.
    unknown_cards: bool [cards], run-wide: each game's Unknown sentinel
        row (always absent: the planner marks it so whatever a drafter
        says, as the device assembler guards it).
    pad_id: the shared pad (a zero row of the run table).
    """

    chunk_starts: Mapping[GameId, int]
    card_starts: Mapping[GameId, int]
    next_level: CsrIds
    frontier_sizes: np.ndarray
    chunk_key_ids: np.ndarray
    card_pointers: Mapping[FrontierDepth, CsrIds]
    unknown_cards: np.ndarray
    pad_id: int

    def __post_init__(self) -> None:
        """Refuse shapes that disagree: next_level, frontier_sizes or
        chunk_key_ids not one row per chunk (pad_id the last), an id out
        of range, no base depth, or card_pointers of two card counts.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming every disagreement.
        """
        chunks = self.pad_id + 1
        problems: list[str] = []
        if self.next_level.row_count != chunks:
            problems.append(
                f"next_level has {self.next_level.row_count} rows for {chunks} chunks"
            )
        if self.frontier_sizes.ndim != 2 or self.frontier_sizes.shape[0] != chunks:
            problems.append(
                f"frontier_sizes is {self.frontier_sizes.shape} for {chunks} chunks"
            )
        if self.chunk_key_ids.shape != (chunks,):
            problems.append(
                f"chunk_key_ids is {self.chunk_key_ids.shape} for {chunks} chunks"
            )
        next_ids = self.next_level.ids
        if len(next_ids) and (next_ids.min() < 0 or next_ids.max() >= chunks):
            problems.append("a next-level id is outside the run's chunks")
        card_counts = {p.row_count for p in self.card_pointers.values()}
        if len(card_counts) != 1:
            problems.append(f"card_pointers hold {sorted(card_counts)} card counts")
        elif self.unknown_cards.dtype != np.bool_ or self.unknown_cards.shape != (
            next(iter(card_counts)),
        ):
            problems.append(
                f"unknown_cards is {self.unknown_cards.dtype} "
                f"{self.unknown_cards.shape} for {next(iter(card_counts))} cards"
            )
        if problems:
            raise ValueError(f"the forest shapes disagree: {'; '.join(problems)}")

    @property
    def max_depth(self) -> int:
        """D_max: the deepest tree's depth below a node (0 for a run with
        no children). Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return int(self.frontier_sizes.shape[1]) - 1

    def widest_card(self, depth: FrontierDepth) -> int:
        """The most pointers any card of the run holds at base depth
        (at least 1).

        Inputs: depth (one of card_pointers'). Output: int >= 1.
        Side effects: none. Exceptions: KeyError for a depth not held.

        Example:
            >>> shapes.widest_card(FIELD_DEPTH)
            11
        """
        return max(int(self.card_pointers[depth].lengths.max(initial=0)), 1)

    def narrowest_card(self, depth: FrontierDepth) -> int:
        """The fewest pointers a card of the run holds at base depth, every
        game's Unknown row aside (at least 1; the peek cap's).

        Inputs: depth (one of card_pointers'). Output: int >= 1.
        Side effects: none. Exceptions: KeyError for a depth not held.

        Example:
            >>> shapes.narrowest_card(FIELD_DEPTH)
            2
        """
        lengths = self.card_pointers[depth].lengths[~self.unknown_cards]
        if not len(lengths):
            return 1
        return max(int(lengths.min()), 1)

    @property
    def card_total(self) -> int:
        """The run's cards, every game's (run-wide card indices are below
        it). Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return next(iter(self.card_pointers.values())).row_count

    @cached_property
    def card_counts(self) -> Mapping[GameId, int]:
        """Each game's card snapshot rows (from the card starts and the run's
        card total). Inputs: none. Output: game -> int. Side effects: none.
        Exceptions: none."""
        starts = list(self.card_starts.values()) + [self.card_total]
        return MappingProxyType(
            {game: starts[i + 1] - starts[i] for i, game in enumerate(self.card_starts)}
        )

    def cards_of(self, game: GameId, rows: np.ndarray) -> np.ndarray:
        """game's card snapshot rows as run-wide card indices (the one place
        a game's rows are checked against its card count).

        Inputs: game (one of the run's), rows (int [n]).
        Output: int64 [n].
        Side effects: none.
        Exceptions: KeyError for a game not in the run; ValueError for a
            row outside [0, the game's card count).

        Example:
            >>> shapes.cards_of(GameId.MTG, np.array([0, 5]))
        """
        count = self.card_counts[game]
        if len(rows) and (rows.min() < 0 or rows.max() >= count):
            raise ValueError(f"{game.value} rows outside [0, {count})")
        return rows.astype(np.int64) + self.card_starts[game]

    def pointers_at(self, depth: FrontierDepth, cards: np.ndarray) -> CsrIds:
        """cards' pointers at base depth depth (precomputed).

        Inputs: depth (one of the run's base depths), cards (run-wide
            card indices). Output: CsrIds, one row per card.
        Side effects: none.
        Exceptions: ValueError naming depth if the run did not build it.

        Example:
            >>> shapes.pointers_at(FIELD_DEPTH, shapes.cards_of(GameId.MTG, rows))
        """
        result = self.card_pointers.get(depth)
        if result is None:
            raise ValueError(f"base depth {depth} is not one of the run's")
        return result.rows_of(cards)

    def levels_to(self, depth: FrontierDepth) -> int:
        """How many levels a frontier walk to depth takes in this forest:
        min(count, D_max), or D_max for AllLeaves (past it nothing
        changes).

        Inputs: depth. Output: int >= 0. Side effects: none.
        Exceptions: none.

        Example:
            >>> shapes.levels_to(AllLeaves()) == shapes.max_depth
            True
        """
        return _levels_of(depth, self.max_depth)

    def frontier_sizes_of(self, ids: np.ndarray, depth: FrontierDepth) -> np.ndarray:
        """Each id's frontier size at depth (a table lookup; any depth past
        D_max reads every leaf).

        Inputs: ids (run-wide, int), depth. Output: int64 [len(ids)].
        Side effects: none. Exceptions: none.

        Example:
            >>> shapes.frontier_sizes_of(np.array([attacks_id]), ALL_LEAVES)
        """
        column = _levels_of(depth, self.max_depth)
        return self.frontier_sizes[ids, column].astype(np.int64)

    def frontiers_of(self, ids: np.ndarray, depth: FrontierDepth) -> CsrIds:
        """Each id's frontier at depth, one row per id (frontiers_of over
        this forest).

        Inputs: ids (run-wide), depth. Output: CsrIds of len(ids) rows.
        Side effects: none. Exceptions: none.

        Example:
            >>> shapes.frontiers_of(np.array([attacks_id]), Levels(1)).ids
        """
        singles = CsrIds(np.arange(len(ids) + 1, dtype=np.int64), ids.astype(np.int32))
        return frontiers_of(self.next_level, singles, depth, self.max_depth)


def frontiers_of(
    next_level: CsrIds, rows: CsrIds, depth: FrontierDepth, max_depth: int
) -> CsrIds:
    """rows with each id replaced by its frontier at depth, rows kept, in
    slot order: left to right, each node's place taken by its children (at
    full depth, its leaves in order).

    A level loop over every id at once, min(depth, max_depth) levels,
    each one gather through next_level.

    Inputs: next_level (each chunk's children, or itself when a leaf),
        rows (ids that are rows of next_level), depth, max_depth (the
        forest's D_max: past it nothing changes).
    Output: CsrIds of rows.row_count rows.
    Side effects: none. Exceptions: none.

    Example:
        >>> frontiers_of(shapes.next_level, card_roots, Levels(1), 3)   # fields
    """
    result = rows

    # One level down per step: every id replaced by its next level
    for _ in range(_levels_of(depth, max_depth)):
        result = next_level.expanded(result)
    return result


def forest_shapes_of(
    snapshots: Mapping[GameId, ChunkSnapshot],
    tables: ChunkTables,
    depths: Iterable[FrontierDepth],
) -> ForestShapes:
    """The run's ForestShapes: run-wide children, frontier sizes and key
    ids, and each card's pointers at each of depths.

    Inputs: snapshots (each game's chunk snapshot, the ones tables was
        built from, in its order), tables (the run's X; read: its chunk
        starts and one host copy of its key ids), depths (the run's base
        depths: every dojo's and the canonical one; at least one).
    Output: ForestShapes.
    Side effects: one device-to-host copy of the run's chunk key ids.
    Exceptions: ValueError if snapshots are not tables' games (or another
        snapshot), depths is empty, base depth 0 is asked of a game
        without roots, or the chunk children hold a cycle.

    Example:
        >>> shapes = forest_shapes_of(snapshots, tables, {FIELD_DEPTH})
    """
    # Validate: the snapshots X was built from, game for game; a depth
    _require_tables_snapshots(snapshots, tables)
    base_depths = set(depths)
    if not base_depths:
        raise ValueError("a run reads at one base depth at least")
    chunk_starts = tables.chunk_starts

    # The run-wide forest: children, frontier sizes, each chunk's next level
    children = _run_children_of(snapshots, chunk_starts, tables.pad_id)
    frontier_sizes = _frontier_sizes_of(children)
    max_depth = int(frontier_sizes.shape[1]) - 1
    leaves = np.flatnonzero(children.lengths == 0)
    next_level = CsrIds.of_lengths(
        np.maximum(children.lengths, 1),
        np.insert(children.ids, children.offsets[leaves], leaves),
    )

    # Each base depth's card pointers, walked on that forest
    pointers = {
        depth: _card_pointers_of(snapshots, chunk_starts, next_level, max_depth, depth)
        for depth in base_depths
    }
    card_starts = _card_starts_of(snapshots)
    unknown = np.zeros(next(iter(pointers.values())).row_count, dtype=bool)
    for game, start in card_starts.items():
        unknown[start + tables.chunks_of(game).unknown_row] = True
    return ForestShapes(
        chunk_starts=chunk_starts,
        card_starts=card_starts,
        next_level=next_level,
        frontier_sizes=frontier_sizes,
        chunk_key_ids=tables.run_chunk_key_ids.cpu().numpy(),
        card_pointers=pointers,
        unknown_cards=unknown,
        pad_id=tables.pad_id,
    )


def _levels_of(depth: FrontierDepth, max_depth: int) -> int:
    """How many levels a walk to depth takes, and so the frontier_sizes
    column it reads: min(count, max_depth), or max_depth for AllLeaves.

    Private helper - consumers are frontiers_of,
    ForestShapes.frontier_sizes_of and ForestShapes.levels_to. Inputs: depth, max_depth.
    Output: int >= 0. Side effects: none. Exceptions: none.
    """
    if isinstance(depth, AllLeaves):
        return max_depth
    return min(depth.count, max_depth)


def _require_tables_snapshots(
    snapshots: Mapping[GameId, ChunkSnapshot], tables: ChunkTables
) -> None:
    """Refuse snapshots that are not tables' games in its order, or not
    the snapshot each game's X was built from (its stamp).

    Private helper - single consumer is forest_shapes_of.
    Inputs: snapshots, tables. Output: none. Side effects: none.
    Exceptions: ValueError naming the mismatch.
    """
    if list(snapshots) != list(tables.games):
        raise ValueError(
            f"the snapshots are {[g.value for g in snapshots]}, "
            f"X's games {[g.value for g in tables.games]}"
        )
    stale = [g.value for g, s in snapshots.items() if s.stamp != tables.games[g].stamp]
    if stale:
        raise ValueError(f"X was built from other snapshots of {stale}")


def _card_starts_of(snapshots: Mapping[GameId, ChunkSnapshot]) -> dict[GameId, int]:
    """Each game's first run-wide card index (card counts, in order).
    Private helper - single consumer is forest_shapes_of. Inputs:
    snapshots. Output: dict. Side effects: none. Exceptions: none."""
    starts = np.cumsum([0] + [s.card_count for s in snapshots.values()])
    return {game: int(start) for game, start in zip(snapshots, starts)}


def _run_children_of(
    snapshots: Mapping[GameId, ChunkSnapshot],
    chunk_starts: Mapping[GameId, int],
    pad_id: int,
) -> CsrIds:
    """Every game's child CSR offset into run-wide ids, one row per
    run-wide chunk id (each game's pad row childless).

    Private helper - single consumer is forest_shapes_of.
    Inputs: snapshots, chunk_starts, pad_id (the last run-wide id).
    Output: CsrIds of pad_id + 1 rows. Side effects: none.
    Exceptions: none.
    """
    lengths = [
        np.append(np.diff(s.child_offsets).astype(np.int64), 0)
        for s in snapshots.values()
    ]
    ids = [s.child_ids.astype(np.int64) + chunk_starts[g] for g, s in snapshots.items()]
    result = CsrIds.of_lengths(np.concatenate(lengths), np.concatenate(ids))
    assert result.row_count == pad_id + 1, "the run table's rows are the games' chunks"
    return result


def _frontier_sizes_of(children: CsrIds) -> np.ndarray:
    """[c, k]: the size of c's frontier at depth k, for k up to D_max, the
    first depth at which no frontier holds a non-leaf. Per level: a leaf
    1, a parent the sum of its children's sizes one level shallower; and
    a parent's frontier is still open if a child's was one level
    shallower (a size alone cannot say: a one-child node keeps its size).

    Private helper - single consumer is forest_shapes_of.
    Inputs: children. Output: int32 [rows, D_max + 1].
    Side effects: none.
    Exceptions: ValueError if the frontiers never close (a cycle).
    """
    leaf = children.lengths == 0
    owners = children.owners()
    columns = [np.ones(children.row_count, dtype=np.int64)]
    still_open = ~leaf

    # One column per level, until every frontier is leaves only
    for _ in range(children.row_count + 1):
        if not still_open.any():
            return np.stack(columns, axis=1).astype(np.int32)
        sums = np.bincount(
            owners, weights=columns[-1][children.ids], minlength=children.row_count
        )
        columns.append(np.where(leaf, 1, sums.astype(np.int64)))
        open_children = np.bincount(
            owners, weights=still_open[children.ids], minlength=children.row_count
        )
        still_open = ~leaf & (open_children > 0)
    raise ValueError("the chunk children hold a cycle")


def _card_pointers_of(
    snapshots: Mapping[GameId, ChunkSnapshot],
    chunk_starts: Mapping[GameId, int],
    next_level: CsrIds,
    max_depth: int,
    depth: FrontierDepth,
) -> CsrIds:
    """Each run-wide card's pointers at base depth depth: its root's
    frontier at depth when its game's chunker has roots, else its
    top-level chunks' frontier one level shallower; empty for a card with
    neither (the Unknown row).

    Private helper - single consumer is forest_shapes_of.
    Inputs: snapshots, chunk_starts, next_level, max_depth, depth.
    Output: CsrIds of sum(card counts) rows.
    Side effects: none.
    Exceptions: ValueError if depth is 0 for a chunker without roots, or a
        rooted game's card has chunks but no root.
    """
    games: list[CsrIds] = []
    for game, snapshot in snapshots.items():
        # Each card's walk starts: its root, or its top-level chunks
        start = chunk_starts[game]
        has_root = snapshot.card_root_ids != NO_ROOT_CHUNK_ID
        if chunker_of(snapshot.stamp.chunker).has_roots:
            if (~has_root & (np.diff(snapshot.card_offsets) > 0)).any():
                raise ValueError(f"a {game.value} card has chunks but no root")
            starts = CsrIds.of_lengths(
                has_root.astype(np.int64), snapshot.card_root_ids[has_root] + start
            )
            levels = depth
        elif depth == ROOT_DEPTH:
            raise ValueError(
                f"base depth 0 reads roots, and {game.value}'s cards have none"
            )
        else:
            starts = CsrIds(
                snapshot.card_offsets.astype(np.int64),
                (snapshot.card_chunk_ids + start).astype(np.int32),
            )
            levels = depth if isinstance(depth, AllLeaves) else Levels(depth.count - 1)

        # Every start's frontier, kept in its card's row
        games.append(frontiers_of(next_level, starts, levels, max_depth))
    return CsrIds.of_lengths(
        np.concatenate([g.lengths for g in games]),
        np.concatenate([g.ids for g in games]),
    )
