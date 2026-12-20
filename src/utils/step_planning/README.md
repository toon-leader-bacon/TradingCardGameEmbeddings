# step_planning

The step planner's host side (`plans/step_planner.md`, build step 2,
being built slice by slice): what turns "this dojo trains this step"
into fixed-shape host buffers of chunk ids, weights and selections. So
far: the run's forest shape tables. Host only (numpy); it reads X's
layout from `../chunk_inputs/` (`ChunkTables`) and the chunk snapshots,
and never a device value but one host copy of the key ids at build.

## Files

- `csr_ids.py`: `CsrIds(offsets, ids)`, a ragged list of int32 id lists
  (offsets int64 `[rows + 1]`, checked): `of_lengths(lengths, ids)`,
  `row_count`, `lengths`, `owners()` (each id's row) and `rows_of(rows)`
  (a vectorized gather of rows, in order, repeats allowed) and
  `expanded(outer)` (each of outer's ids replaced by this one's row for
  it, outer's rows kept). The planner's one ragged layout.
- `forest_shapes.py`: `ForestShapes`, the run's forest in run-wide ids
  (`ChunkTables.chunk_starts`; run-wide card indices are card snapshot
  rows plus `card_starts[game]`, `cards_of(game, rows)`): `next_level`
  (chunk id -> its children, or itself when a leaf), `frontier_sizes` (int32 `[chunks, D_max +
  1]`: `[c, k]` the size of c's frontier at depth k, 1 for a leaf;
  `max_depth` is `D_max`), `chunk_key_ids`, `card_pointers` (each base
  depth the run uses -> every card's pointers there) and `pad_id`.
  `pointers_at(depth, cards)`, `frontier_sizes_of(ids, depth)`,
  `frontiers_of(ids, depth)`. A node's frontier at depth k is the nodes
  k levels below it plus any leaf reached sooner, in slot order (left to
  right, a node's place taken by its children); `D_max` is the first depth
  at which every frontier is leaves only. A card's pointers at base depth k are its
  root's frontier at k; a card of a game without roots (the field
  chunker's) has its top-level chunks' frontier at k - 1, and base depth
  0 is refused for it (roots go by the chunker, as `GameChunks.holds_roots`);
  the Unknown row has none. `frontiers_of(next_level, rows, depth,
  max_depth)` is the walk itself: each row's ids replaced by their
  frontiers, rows kept, one `CsrIds.expanded` gather per level, never a
  loop over cards. `forest_shapes_of(snapshots, tables,
  depths)` builds it once per run from the snapshots X was built from
  (refused otherwise); over the 18 binders' tree snapshots it takes about
  0.25 s.
