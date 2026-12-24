# step_planning

The step planner's host side (`plans/step_planner.md`, build step 2,
being built slice by slice): what turns "this dojo trains this step"
into fixed-shape host buffers of chunk ids, weights and selections. So
far: the run's forest shape tables, and the planner over them: the cut,
base-depth pointers, stage 1 (the size-changing mods), stage 2 (the
pointer mods) and stage 3's host half (each vector mod's slots); the
device stage that gathers and edits comes next. Host only (numpy); it reads X's
layout from `../chunk_inputs/` (`ChunkTables`) and the chunk snapshots,
and never a device value but one host copy of the key ids at build.

It sits between the chunk packages: it imports `../chunk_inputs/` and
never `../chunk_mods/`, which builds every mod's host form and the
chains' `PlannedChain`s (`chunk_mods/chain_planning.py`) against the
protocols here (`tests/utils/test_layering.py`).

## Files

- `csr_ids.py`: `CsrIds(offsets, ids)`, a ragged list of int32 id lists
  (offsets int64 `[rows + 1]`, checked): `of_lengths(lengths, ids)`,
  `row_count`, `lengths`, `owners()` (each id's row) and `rows_of(rows)`
  (a vectorized gather of rows, in order, repeats allowed) and
  `expanded(outer)` (each of outer's ids replaced by this one's row for
  it, outer's rows kept), `empty(rows)`, `prefix(rows)` (the first rows, a
  view), `kept(mask)` (the ids a mask selects, rows in place) and `joined(other)` (row by row, this row's
  ids then other's). The planner's one ragged layout.
- `forest_shapes.py`: `ForestShapes`, the run's forest in run-wide ids
  (`ChunkTables.chunk_starts`; run-wide card indices are card snapshot
  rows plus `card_starts[game]`, `cards_of(game, rows)`, the one check of a game's rows against its
  `card_counts`), `unknown_cards` (each game's Unknown row: the
  planner marks it absent whatever a drafter says): `next_level`
  (chunk id -> its children, or itself when a leaf), `frontier_sizes` (int32 `[chunks, D_max +
  1]`: `[c, k]` the size of c's frontier at depth k, 1 for a leaf;
  `max_depth` is `D_max`), `chunk_key_ids`, `card_pointers` (each base
  depth the run uses -> every card's pointers there) and `pad_id`.
  `pointers_at(depth, cards)`, `levels_to(depth)` (a walk's level
  count), `frontier_sizes_of(ids, depth)`,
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
- `step_limits.py`: `StepLimits(max_cards, max_slots)` (`B_max`,
  `P_max`, each at least 1). `P_max`, the chunk slots every card of a
  step shares, is the batch-size knob: there is no per-card width limit.
  `B_max` is a capacity sized for the card-side cost (heads, loss rows,
  the context stage's `[B, B]` attention).
- `slot_budget.py`: how a step's slots are spent
  (`plans/archive/packed_slots.md`, "Part 3"). `SlotDemand(card_examples,
  mandatory, optional, example_count, bounds)`: every peeked card's
  stage-1 demand, cards segment by segment, each tagged with its
  example; mandatory is its base pointers plus every stage-1 addition,
  optional its expansions' net slots (refusing them leaves the card at
  base depth and changes no other mod's count); `example_cards()`,
  `example_mandatory()`, `require_admits(admission)` (refuses an
  admission not of this demand). `Admission(kept_examples,
  first_pass_examples, expanded)`. The `SlotBudgetPolicy` Strategy
  (`example_slots(limits)`: the slots whole examples are sure of, the
  assembly check's; `admitted(demand, limits, generator)`) and its one
  form, `ReservedExpansion(reserve)` (`reserve` in `[0, 1)`, config
  `run.expansion_reserve`, default `DEFAULT_EXPANSION_RESERVE` 0.2):
  three passes, each a cumulative sum: whole examples whose cards fit
  `B_max` and mandatory slots `(1 - reserve) x P_max` (at least
  `min_examples` when the peek held them, refused when those pass
  `B_max` or `P_max`; at most `max_examples`); the first pass's cards
  with optional slots in a random order, admitted while they fit what
  `P_max` leaves (the first that does not fit ends it); then more whole
  examples, unexpanded, into what is still left. 0 fills the step with
  examples and leaves expansion the crumbs.
- `candidates.py`: `ExampleBounds(min_examples, max_examples)` (None: as
  many as fit), `CandidateSegment(game, rows, absent, example_offsets,
  group_sizes, copies, chain_index)` (one game's candidate cards under one
  chain, example-major; checked: groups cover the cards and never span
  two examples; `singles(...)`, `prefix(examples)`: the first examples, whole groups kept) and
  `Candidates(segments, bounds, draw)` (every segment the same example
  count; `cards_per_example()`; `draw` is the drafter's opaque record).
- `example_cursors.py`: `CursorState(window, pass_index, position)`, the
  `ExampleCursor` protocol (`peek(max_examples)` without advancing,
  `advance(used)`, `position()`, `rewind(state)`; an ending cursor peeks
  no examples once it ended) and `FixedCardsCursor(game, rows,
  chain_index)`: one game's cards in the given order, each its own
  example, bounds (1, None), window 0, pass 0 (round scoring and the
  final check).
- `host_card_chunks.py`: `HostCardChunks(game, pointers, weights,
  absent)`, one segment's cards' current pointers (run-wide ids, an
  absent card has none) and each slot's weight (float32, one per id; a
  slot of weight 0 is no longer real): what the planner lays out and
  every stage host form reads and returns. Ids and weights move
  together: `unit_weighted(game, pointers, absent)` (stage 1's cards,
  every weight 1), `real` (weight > 0), `with_added(added)` (each card's
  added ids after its own, at weight 1), `prefix(cards)`, `kept(mask)` and
  `with_slots(ids, weights)` (every slot replaced, each card's slot
  count kept: stage 2's output).
- `step_buffers.py`: `StepBuffers`, one bay's fixed-shape CPU tensors
  (pinned when asked; `allocate(limits, max_segments, pinned,
  vector_mods=0)`, once per bay, `vector_mods` the run's vector mod
  table entries `V`), in the packed slot layout: `chunk_ids` and
  `weights` `[P_max]`, `card_offsets` int32 `[B_max + 1]` (card i owns
  slots `[card_offsets[i], card_offsets[i + 1])`), `vector_selections`
  bool `[V, P_max]` (each entry's chosen slots), `rows`, `copies`, `group_ids`, `absent` `[B_max]`,
  `segment_bounds`, `segment_games` (`game_index_of`), `segment_chains`,
  `segment_count`. `PlannedSegment(cards, vector_selections)` is one
  kept segment after the host stages (its cards, and per vector mod its
  entry and chosen slots). `fill(segments, kept, pad_id)` is the
  layout's one writer: the kept cards segment by segment, their slots
  packed card after card with no gap (each segment's pointers copied as
  one slice), padding slots (the pad id, weight 0) after the last real
  card and every padding card's range empty there, with their weights and each entry's choices in its
  mask (segments own disjoint rows, so masks never collide; a segment
  whose chain holds no mod for an entry is False there), then padding
  rows (absent, weight 0, the pad id, row -1, group -1, copies 1); a
  step's groups are numbered across its segments.
- `size_mods.py`: stage 1's two-step Strategy. `SizeMod` (a size
  mod's host form): `decided(cards, earlier, shapes, generator) ->
  ModDecisions` draws its choices for every peeked card, each card's its
  own (the planner keeps the admitted prefix's), seeing the chain's
  earlier decisions; `written(cards, decisions, expanded)`
  applies them; `depths_read` and `max_added(game)` feed the assembly
  check. `ModDecisions(added, expansion, opened)`: the ids the mod will add per
  card (known when it decides, so later mods see them), the net
  slots its expansions add and `opened`, the positions among each
  card's own pointers it expands (ExpandFields only; positions hold
  because every stage-1 mod only appends; `adding(added)`,
  `opening(opened, expansion)`, `prefix(cards)`). `written` also takes the shapes (an
  expansion writes frontiers). The forms:
  `../chunk_mods/` (`slot_mod_forms.py`, `expand_fields.py`).
- `host_selections.py`: `HostSelection`, which real slots (weight > 0)
  of a segment's cards a host form touches (`chosen(cards, shapes,
  generator)` -> bool per slot, never True at weight 0;
  `draws_randomly`): ExpandFields', every stage-2 edit's and every
  vector mod's. The forms: `../chunk_mods/selection_forms.py`.
- `pointer_mods.py`: `HostPointerMod`, a stage-2 mod's host form
  (`applied_to(cards, shapes, generator)` -> new cards, each card's slot
  count kept; `draws_randomly`). The forms: `../chunk_mods/
  pointer_mod_forms.py`.
- `mod_stage.py`: `ModStage`, `SIZE_CHANGING` (1), `POINTER` (2),
  `VECTOR` (3), ordered: every mod's stage, and part of each stage
  generator's seed.
- `step_planner.py`: `PlannedChain(base_depth, size_mods, pointer_mods,
  vector_selections)` (one chain's host forms, each stage in chain
  order; `vector_selections` pairs each vector mod's `HostSelection`
  with its entry in the run's vector mod table;
  `chunk_mods.chain_planning.planned_chains_of` builds them),
  `StepFill(examples_kept, examples_peeked, examples_topped_up, cards,
  slots, slots_left, expansions_refused)` (`slots`: real slots after
  stage 2; `slots_left`: `P_max` less every slot laid out;
  `expansions_refused`: first-pass cards whose expansions the budget
  refused) and `StepPlanner(shapes, chains, limits, policy)` (refuses a
  chain whose base depth or read depths the shapes lack, or that names a
  vector mod entry below 0 or twice). `widest_card(chain_index)`: the
  most mandatory slots one card takes under a chain (a game's widest
  base-depth card plus the chain's most added ids for it, over the
  games); `example_slots` (the policy's); the callers check a step's
  cards against them where its owner is known. `examples_to_peek(
  min_rows_per_example)`: `min(B_max // min_rows, P_max // (min_rows x
  the run's narrowest base-depth card))`, at least 1 (`ForestShapes.
  narrowest_card`, the Unknown rows aside), so a high `B_max` does not
  grow the pricing work.
  `plan(candidates, seeds, into)` prices every peeked card: its
  pointers at its chain's base depth and every size mod's decisions in
  chain order. The policy admits an example prefix and some of the
  first pass's expansions (from the step's admission generator), checked
  by `SlotDemand.require_admits`; then on the admitted cards only (each
  segment's prefix of its cards and decisions) every size mod writes,
  expansions only where admitted, and each written size is checked
  against its decisions (the refund check). The bay is filled (refused
  when it holds fewer vector mod entries than the chains name). Stage 2:
  every pointer mod in chain order, each output checked to keep every
  card's slot count. Stage 3's host half: each vector mod's selection
  over the cards after
  stage 2, written into its entry's mask. Each segment's stage
  generator derives from `seeds`' entropy and spawn key plus (segment,
  stage), the admission generator from them plus `ADMISSION_KEY` (one
  element), all without spawning, so the same seeds plan the same step. The
  caller advances the cursor by `examples_kept`. At base depth 1 or 0, the planned pointers gathered
  from the run table are the snapshot's card chunks (or roots)
  gathered from X slot for slot (tested for the field, tree and
  whole-card chunkers); deeper base depths embed as the live path does.

