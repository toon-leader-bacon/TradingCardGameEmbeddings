# chunk_mods

The chunk mods over a run's X (`../chunk_inputs/`): mod specs from a
config, built once per run against a context straight into their host
forms (size mods, pointer mods, and vector mods: a host selection and a
device edit), the chains that order them by stage, the run's vector mod
table, and the planner's device stage, which gathers a planned bay from X
and runs the vector edits. The step planner (`../step_planning/`) runs
the host forms; the model never gathers from X and never applies mods.

The top of the chunk packages: it imports `../chunk_inputs/` and
`../step_planning/`, which never import it (`tests/utils/
test_layering.py`). The planner knows only the host-form protocols
(`SizeMod`, `HostPointerMod`, `HostSelection`); every concrete form
is built here, next to its spec. The device stage (`planned_assembly.py`),
assembly rather than a mod, lives here too since the vector edits run
inside it. Imports `data_refinement`, `encoder_model` and `schema`,
which must never import it.

## Files

- `chunk_mod_building.py`: `ChunkModContext.of(tables, card_snapshots,
  holdout, statistics)`, what a spec is built against: the tables, the
  run's key statistics (checked with `require_fits`; may be None) and
  `lending_rows` (each training game's TRAIN-tier rows as int64 numpy,
  from `ChunkTables.train_rows_of`).
- `form_protocols.py`: the chunk mods' own contracts over the planner's.
  `ChunkPointerMod` (a `HostPointerMod` plus `certainly_masked_keys(game)`:
  the registry ids whose whole subtree it masks on every card of the
  game, whatever it draws; only a subtree mask over one certain key group
  has any) and `ChunkSelection` (a `HostSelection` plus `mask_over(masked)`:
  the stage-2 mask over itself, a slot mask or, for key groups, a subtree
  mask). The planner never sees them.
- `staged_chain.py`: `StagedChain(size_mods, pointer_mods, vector_mods,
  base_depth=FIELD_DEPTH)` (frozen; each field holds only its stage's
  forms: `SizeMod`s, `ChunkPointerMod`s, `VectorMod`s; `base_depth` is
  where a card's pointers start, and the run's chain table plans each
  chain at its own), with `draws_randomly`, `certainly_masked_keys(game)`
  (the union of its pointer mods': what `DojoBuildContext.dojo_chains`
  reads from a task chain), `first_stage` and
  `last_stage` (None for an empty chain), `then(other)` (stage by stage:
  both chains' stage 1, then both chains' stage 2, then stage 3; refuses
  two base depths) and `at_depth(depth)`. `EMPTY_CHAIN`. `ChunkModSpec`
  is the spec protocol (`staged(context) -> StagedChain`: a spec places
  its own forms in their stage fields). `built_staged_chain(specs,
  context, where)` is the one way a run turns specs into a chain (task,
  augmentation, shared suite): each spec staged in order and composed;
  a spec building nothing is skipped; one whose first stage comes before
  the latest stage so far is refused, never reordered. Errors read
  `"<where>: chunk mod <index>: ..."`.
- `chunk_selections.py`: which real slots (weight > 0) an edit touches.
  `SelectionSpec` (`built(context) -> ChunkSelection`): `RateSelectionSpec(rate)`
  per slot; `CountSelectionSpec(low, high)` per card; `OneChunkByChanceSpec(chance)`
  (per card, with that chance, one of its real slots at random: the
  built-in game suite's extra mask); `DeckKeyGroupsSpec(games=None)`, one
  of `deck_key_groups_for`'s (`deck_masks.py`) key groups per card drawn
  by its chance, for every game of the tables (only `games`, when given;
  other games' cards choose nothing); `FixedKeysSpec(keys)`, a `FixedKeys`'
  keys always (one group of chance 1 per game), a masked-field dojo's
  target fields. `key_group_selection_of(registry, tree, groups_by_game)`
  builds a `KeyGroupSelection`, groups widened to subtrees; a
  non-empty group naming none of its game's keys is refused (so deck
  groups refuse a whole-card run). `RateSelectionSpec`, `CountSelectionSpec` and
  `FixedKeysSpec` also give `expansion_selection(tables)`, the unwidened
  form ExpandFields chooses with (for fixed keys, the named keys exactly).
- `chunk_edits.py`: `SelectedEditSpec(selection, edit)`, a selection and
  an edit as one config mod: `staged(context)` builds the selection and
  hands it to the edit's `staged_over(selection, context)` (the
  `ChunkEditSpec` protocol), which places the edit's form in its stage.
  Pointer edits (stage 2): `DropEdit` -> `DropChunks` (weight 0) and
  `MaskEdit` -> the selection's own `mask_over`: `SubtreeMask` under a
  key-group selection, else `MaskChunks` (the key's masked chunk; chunks
  the game cannot mask are left alone). Vector edits (stage 3, `vector_chain_of(selection, edit)`):
  `DimEdit(low=0.25, high=0.75)` (weight times a draw),
  `KeyMeanBlendSpec(low=0, high=1)` -> `KeyMeanBlend` (toward the key's
  centre; needs statistics) and `KeyScaledNoiseSpec(std=0.1)` ->
  `KeyScaledNoise` (Gaussian times the key's scale; ones without
  statistics or scales). Each is a `VectorEdit` (`edited_where(batch,
  selected, generator)`: the selected slots of a planned batch, by their
  run-wide key ids, never raising a weight from 0). Centres and scales are
  `KeyNormalization.from_statistics(..., GLOBAL_FALLBACK)`'s buffers;
  `KeyMeanBlend` and `KeyScaledNoise` compare equal by spec, so equal
  specs share a vector mod table entry. Selections and edits say whether
  they `draws_randomly` (a rate of 0 or 1, a count of 0, a game with one
  key group, drop, mask, and a dim or blend with low == high do not).
- `chunk_slot_mods.py`: `ShuffleChunksSpec` -> `ShuffleChunks` (stage 2, a
  random slot order per card); `BorrowSpec(low=1, high=2,
  source=SAME_GAME)` -> `BorrowChunks` (stage 1; `lenders_of` is its
  lending rule; refused when no game has TRAIN-tier cards); and
  `AbsentKeysSpec(keys)` -> `AbsentKeyFill` (stage 1), so after
  masking every card shows the same masked fields: a nested field counts
  as present only through its own key or a descendant, never an
  unexpanded ancestor, so a card holding `attacks` closed is filled with
  `attacks[*].cost` too, and whatever a later ExpandFields opens, the
  subtree mask leaves exactly one masked chunk per field.
- `slot_mod_forms.py`: the size mods' host forms. `BorrowChunks(low,
  high, lenders, lending_rows)`: per card a count uniform in `[low,
  high]`, each slot a lender from `lenders` (`SAME_GAME`: the card's own
  game; `ANY_GAME`: every lending game), a card of its lending rows and
  one of its depth-1 chunks, at weight 1; a card with no chunk lends
  nothing; a game with no lenders is refused. `AbsentKeyFill(keys)`:
  `FillKeys(covered, masked_ids)` per game; each fixed key a card lacks
  gets its masked chunk after the card's own ids, in key order, at weight
  1; a key counts as present when it or a descendant key is among the
  card's ids or the ids earlier mods add (an ancestor does not count).
- `expand_fields.py`: `ExpandFieldsSpec(selection, depth=AllLeaves())`
  (config `kind: expand`; refuses depth 0) -> `ExpandFields(
  selection, depth, skipped)`, stage 1, `skipped` a registry mask of keys
  it never opens. `skipping(mask)` returns a form skipping both masks.
  It chooses among each card's own pointers that can open (not a leaf,
  key not skipped; ids earlier mods add are never opened) and replaces
  each by its frontier at depth, a chunk of a skipped key standing as a
  leaf, so a masked subtree stays one pointer while its ancestors open
  around it. A one-child pointer opens too (a finer chunk at no width).
  `expansions_in(chain)` and `with_skipped_keys(chain, key_ids, tree)`
  (each key widened to its subtree) are what `DojoBuildContext.
  dojo_chains` composes with. Expanding every field of a base-depth-1
  card to depth k gives the card at base depth k + 1 slot for slot (all
  leaves: base depth -1).
- `selection_forms.py`: the selections' host forms (`HostSelection`,
  each over real slots only): `RateSelection(rate)`,
  `CountSelection(low, high)` (per card a count uniform in
  `[low, high]`, then that many of its real slots at random),
  `OneChunkByChance(chance)`, `KeyGroupSelection(groups)`
  (per card a group drawn from its game's `HostKeyGroups(cumulative,
  targets, heads)`; `targets_drawn` gives each chosen slot its target key,
  the one draw `chosen` and subtree masking share; `certain_heads(game)`
  is its one group's heads when the game has exactly one group, else
  empty) and `ExactKeySelection(keys)` (per game a registry mask, exact
  keys: ExpandFields'). All but `ExactKeySelection` are
  `ChunkSelection`s: the three slot-wise ones share `slot_mask_over`
  (a `MaskChunks`), `KeyGroupSelection` gives a `SubtreeMask`.
  `host_key_groups_of(cumulative, members, tree)` widens
  a game's groups: a key under a selected key targets the outermost
  selected key above it, an ancestor of a selected key (none selected
  above it) targets itself, so a key deeper than a card's pointers reach
  is hidden through the nearest ancestor the card holds; `heads` are each
  group's outermost selected keys (a selected key under no other).
- `pointer_mod_forms.py`: the stage-2 host forms (`ChunkPointerMod`;
  `SubtreeMask` takes its selection through `SubtreeTargets`, so this file
  imports no selection form):
  `DropChunks(selection)` (weight 0), `MaskChunks(selection, masked)`
  (each chosen slot its own key's masked chunk in the segment's game),
  `SubtreeMask(selection, masked)` (per card and target, the first
  slot under it in slot order becomes the target's masked chunk and every
  other drops to weight 0, so a masked field reveals neither its
  children's count nor their names; at base depth 1 it swaps each chosen
  key's chunk in place; its `certainly_masked_keys` are its selection's
  `certain_heads`) and `ShuffleChunks()` (each card's ids and
  weights in a random order); the others certainly mask nothing. `run_wide_masked_ids(tables)`: each game's
  masked chunk per registry key as run-wide ids (`NO_MASKED_CHUNK` where
  it has none, NO_KEY included), so another game's chunk is never masked.
- `vector_mods.py`: `VectorEdit` (the protocol above), `VectorMod(
  selection, edit)` (a stage-3 form: a host selection and its device
  edit) and `VectorModTable(edits)`, the run's stage-3 edits numbered
  once (`len` is `V`): one entry per distinct edit, whatever its
  selections; a chain listing one edit twice uses a second entry; entries
  in first appearance across the chain table.
- `chain_planning.py`: `planned_chains_of(chains)` returns the run's
  chain table as the planner's `PlannedChain`s, indexed alike (size and
  pointer mods as they are, each vector mod as its selection and table
  entry), and the run's `VectorModTable`.
- `device_step.py`: `DeviceStep`, a bay's arrays on the device (chunk
  ids, weights, card offsets, the vector mod masks, group ids, copies; the segment
  arrays, rows and absent stay on the host), allocated once
  (`allocate(limits, vector_mods, device)`) and overwritten per step
  (`copy_from(bay, non_blocking)`; a bay of other limits or entry count
  refused); `copied_from(bay, device)` for a one-off synchronous read;
  `byte_count(limits, vector_mods)` from shapes.
- `planned_assembly.py`: the planner's device stage.
  `PlannedAssembler(tables, vector_mods).assembled(step, generator)` ->
  `PlannedBatch(batch, groups)` from a `DeviceStep` (no host copy, no
  device read): one gather from the run table (`run_table[chunk_ids]`,
  key ids `run_chunk_key_ids[chunk_ids]`), then each vector mod table
  entry's edit under its mask, in table order. Every bay card is a card
  of the batch, padding cards included (absent, owning no slot, each its
  own group, numbered on the device), and every bay slot a slot of it, so
  the batch is `B_max` cards over `P_max` packed slots; refuses a step of
  another table's entry count. The batch's weights and copies are views
  of the `DeviceStep`: valid only for its step. Planned canonical cards embed as the
  chunked model's live path does (tested at base depths 1 and 0).
- `shared_suites.py`: `SharedSuites(every_card, games)`, a run's shared
  augmentation chains, built once (`NO_SHARED_SUITES`: no suites;
  `game_suite(game)`, empty for a game without one).
  `builtin_game_suite_specs(game)`: for a game with a `DECK_MASKS` entry,
  a mask on one deck key group per card, then a mask on one more random
  chunk with chance `EXTRA_MASK_CHANCE` (0.1); none for any other game.
  Masks only, so a held-out game can run it (nothing to borrow).
- `fixed_keys.py`: `FixedKeys`, a fixed field set per game (hashable,
  checked once), each field a `KeyLineage` (its tree keys, top-level
  first: `attacks`, `attacks[*]`, `attacks[*].cost`).
  `FixedKeys.of(game -> keys)` makes one-key lineages (a config's
  `fixed_keys`, masked exactly); `FixedKeys.of_paths(game -> field
  paths)` makes each path's lineage (`wildcard_lineage_of`) and drops a
  field under another field of its game. `lineages_of(game)`;
  `run_games(tables)`, the games it names that the run holds, in game
  order (the walk every fixed-key form builds over); `key_ids(tables,
  game)` (an int64 array, sorted and distinct) is each field's deepest
  key that is a run key with a masked chunk in the game's X (a tree run:
  the path's own key; a field run: its top-level key; a renamed nested
  step: its nearest ancestor, masking more, never less). It is strict
  against leaks: a field with no such key is a `ValueError` naming the
  game and the fields (a renamed top-level key, a whole-card run).
  `top_level_keys(paths)`: field paths -> the top-level keys whose chunks
  hold them (the deck masks' reduction, behind `deck_key_groups_for`).
- `chunk_draws.py`: `uniform_between`, the value draw the vector edits
  share (the caller's generator and device; never a device read).
- `deck_masks.py`: each game's deck-defining mask table (`DECK_MASKS`,
  game -> `DropTable` of field-path tuples, with the measurements behind
  the weights) and `deck_key_groups_for(game)`, the table as top-level key
  groups and their chances (a nested path masks its whole top-level
  key). The object path's `DEFAULT_AUGMENTATIONS`
  (`src/dojos/augmentation_defaults.py`) wraps each outcome in a
  `FieldMask`; the tables have no other home.

## How it works

```mermaid
flowchart LR
    Cfg[config chunk_mods] --> Specs[specs] --> Staged[staged against ChunkModContext]
    Staged --> Chain[StagedChain of host forms]
    Chain --> Planned[planned_chains_of] --> Planner[StepPlanner] --> Bay[bay]
    Bay --> Dev[DeviceStep copy] --> Asm[PlannedAssembler: gather X, vector edits]
    Asm --> Batch[ChunkBatch] --> Model[ChunkedCardModel]
```

- **Host forms only.** A spec builds its forms once per run, reading the
  tables on the host; the planner runs stages 1 and 2 and the stage-3
  selections on the host, and the device stage only gathers and runs the
  vector edits under their masks (checked on ROCm under
  `torch.cuda.set_sync_debug_mode("error")`). A config names chains of
  specs (`src/training/config_parsing/chunk_mod_parsing.py`).
- **Stages.** Every form has a stage (`ModStage`,
  `../step_planning/mod_stage.py`), its `StagedChain` field: borrow,
  absent-key fill and expand change a card's chunk count (1); mask, drop
  and shuffle keep the count and edit ids, weights or order (2); dim,
  blend and noise edit vectors and weights (3). A chain lists its mods in
  stage order (within a stage, in any order), checked when the run
  builds it. Chains from several sources compose stage by stage (`then`):
  wherever an earlier source holds a higher-stage mod than a later one,
  the later one now runs first. So an augmentation's borrowing runs
  before a task's mask (a borrowed chunk of a masked key is masked too,
  and a task's count-selected edit sees borrowed chunks), and a game
  suite's masks run before self-pair variants' dims.
- **Width.** A chain's size mods bound what they add per game
  (`max_added`); the planner's `widest_card(chain)` is a game's widest
  card plus that, and run assembly refuses a dojo whose smallest step at
  that width cannot fit the slots whole examples are sure of (naming
  the dojo). There is no per-card cap: a step's cards share `P_max`.

## How to run

```python
from src.utils.chunk_mods.chain_planning import planned_chains_of
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.chunk_mods.planned_assembly import PlannedAssembler
from src.utils.chunk_mods.staged_chain import built_staged_chain

# Specs from a config's chunk_mods section, built once per run
context = ChunkModContext.of(tables, card_snapshots, holdout, statistics)
chains = parse_chunk_mod_chains(top.optional_section("chunk_mods"))
chain = built_staged_chain(chains["deck_masked"], context, "deck_masked")  # refuses stage disorder

# The chain table for the step planner (../step_planning/), and the device stage
planned, vector_mods = planned_chains_of((chain,))
planner = StepPlanner(shapes, planned, limits)
bay = StepBuffers.allocate(limits, 1, pinned=True, vector_mods=len(vector_mods))
planner.plan(candidates, seeds, bay)
on_device = DeviceStep.allocate(limits, len(vector_mods), tables.device)
on_device.copy_from(bay, non_blocking=False)  # training: the step copies
batch = PlannedAssembler(tables, vector_mods).assembled(on_device, generator).batch
```

A `chunk_mods:` section (each chain in stage order):

```yaml
chunk_mods:
  deck_masked:
    - {kind: mask, select: {kind: deck_key_groups}}
    - {kind: drop, select: {kind: rate, rate: 0.1}}
  jittered:
    - {kind: borrow, low: 1, high: 2, source: same_game}
    - {kind: shuffle}
    - {kind: dim, low: 0.25, high: 0.75, select: {kind: count, low: 1, high: 2}}
    - {kind: blend, select: {kind: rate, rate: 0.1}}
    - {kind: noise, std: 0.1, select: {kind: rate, rate: 0.2}}
  canonical: []
```
