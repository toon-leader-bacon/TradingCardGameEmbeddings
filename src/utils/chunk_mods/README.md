# chunk_mods

The chunk mods and what runs them, over a run's X (`../chunk_inputs/`):
mod specs from a config, built once per run against a context; the
device mods (`ChunkMod`) and the card assembler that applies them to card
rows of one game, giving the `ChunkBatch` the model reads; each mod's
stage and the chains that order them; and every mod's host form (size
mods, pointer mods, and each vector mod's selection), which the step
planner (`../step_planning/`) runs, with the run's vector mod table. The model never
gathers from X and never applies mods: a dojo or the trainer asks the
assembler for "these card rows of this game, with these mods".

The top of the chunk packages: it imports `../chunk_inputs/` and
`../step_planning/`, which never import it (`tests/utils/
test_layering.py`). The planner knows only the host-form protocols
(`PlannedMod`, `HostPointerMod`, `HostSelection`); every concrete form
is built here, next to its mod. The planner's device stage
(`planned_assembly.py`), assembly rather than a mod, lives here too
since the vector edits run inside it. The device mods and the card
assembler no longer run in training (every dojo is planned); they go
with `plans/step_planner.md` slice 2h2.
Imports `data_refinement`, `encoder_model` and `schema`, which must never
import it.

## Files

- `card_assembler.py`: the `ChunkMod` Strategy (`applied_to(batch, game,
  tables, generator)` returns a new batch, draws only from the generator,
  reads no device value; `draws_randomly`, False when the output is the
  same for any generator; `added_slots`, the most chunks it can add to one
  card; `stage`, its `ModStage`, below) and `CardAssembler(tables, extra_slots).assemble(game, rows, mods,
  generator, *, depth=FIELD_DEPTH)`: rows' chunks at base depth
  (`FIELD_DEPTH`: `card_chunks`; `ROOT_DEPTH`: `card_roots`, one slot;
  `GATHERED_DEPTHS` are the only two until the step planner, and depth
  0 is refused for a game without roots) gathered from X as float32, weight 1 per real
  chunk and 0 per pad, `extra_slots` (a property) empty slots after
  `C_max` for mods that add chunks, then each mod in order, then every
  Unknown-row card's weights reset to 0 (so no mod makes an absent card
  look real). No mods: the canonical cards.
- `chunk_mod_building.py`: `ChunkModContext.of(tables, card_snapshots,
  holdout, statistics)`, what a mod spec is built against: the tables,
  the run's key statistics (checked with `require_fits`; may be None) and
  `lending_rows` (each training game's TRAIN-tier rows, from
  `ChunkTables.train_rows_of`). `SpecOf[T]`, the spec protocol
  (`built(context) -> T`), `ChunkModSpec = SpecOf[ChunkMod]`, the
  `BuiltAsIs` mixin for specs that need nothing from the run, and
  `chain_of(specs, context)`, a config chain built into ChunkMods.
- `chunk_selections.py`: which real chunks (weight > 0) an edit touches.
  `RateSelection(rate)` per chunk; `CountSelection(low, high)` per card;
  `KeyGroupSelection.of(registry, groups_by_game, device)`, one key group
  per card drawn by its chance; `DeckKeyGroupsSpec(games=None)` builds that from
  `deck_key_groups_for` (`deck_masks.py`) for every game of the tables
  (only `games`, when given; other games' cards choose nothing).
  Each selection and edit says whether it `draws_randomly` (a rate of 0
  or 1, a count of 0, a game with one key group, drop, mask, and a dim or
  blend with low == high do not). A non-empty group naming none of its game's keys is
  refused (so deck groups refuse a whole-card run). `FixedKeysSpec(keys)`
  always chooses a `FixedKeys`' keys (one group of chance 1 per game), a
  masked-field dojo's target fields. `OneChunkByChance(chance)`: per
  card, with that chance, one of its real chunks at random (the built-in
  game suite's extra mask). Every built selection's `planned(tables)` is
  its host form (`planned_selections.py`; a key-group selection's is
  widened to subtrees). `RateSelection`, `CountSelection` and
  `FixedKeysSpec` also give `expansion_selection(tables)`
  (`ExpansionSelectionSpec`), the unwidened form ExpandFields chooses
  with (for fixed keys, the named keys exactly).
- `chunk_edits.py`: `SelectedEdit(selection, edit)`, the ChunkMod, and
  its spec. Edits: `DropEdit` (weight 0), `DimEdit(low=0.25, high=0.75)`
  (weight times a draw), `MaskEdit` (the key's masked chunk; chunks the
  game cannot mask are left alone), `KeyMeanBlendSpec(low=0, high=1)` ->
  `KeyMeanBlend` (toward the key's centre; needs statistics) and
  `KeyScaledNoiseSpec(std=0.1)` -> `KeyScaledNoise` (Gaussian times the
  key's scale; ones without statistics or scales). Centres and scales are
  `KeyNormalization.from_statistics(..., GLOBAL_FALLBACK)`'s buffers;
  `KeyMeanBlend` and `KeyScaledNoise` compare equal by spec (a run builds
  every edit from one context), so equal specs share a vector mod table
  entry. The pointer edits have host forms (`PointerEdit.planned_over(
  selection, tables)`): `SelectedEdit.planned(tables)` is a stage-2
  mod's (refused for a vector edit), `planned_selection(tables)` a
  vector mod's selection. `DimEdit`, `KeyMeanBlend` and `KeyScaledNoise`
  are also `VectorEdit`s (`edited_where(batch, selected, generator)`:
  the selected slots of a planned batch, by their run-wide key ids, no
  game; never raising a weight from 0); their `edited` is that over the
  chosen chunks.
- `chunk_slot_mods.py`: `ShuffleChunks` (a random slot order per card)
  and `BorrowSpec(low=1, high=2, source=SAME_GAME)` -> `BorrowChunks`:
  per card, up to `high` free slots (weight 0, in slot order) each get a
  chunk of a random lending card, at weight 1; `ANY_GAME` draws a lending
  game per slot (`added_slots` = `high`). A batch of a game that lends
  nothing is refused with SAME_GAME. `AbsentKeysSpec(keys)` ->
  `AbsentKeyFill`: per card, each fixed key it has no real chunk of gets
  the key's masked chunk in a free slot at weight 1 (`added_slots` = the
  most keys of any game), so after masking every card shows the same
  masked fields. `ShuffleChunks.planned` is `PlannedShuffle`.
- `staged_chain.py`: `StagedChain(size_mods, pointer_mods, vector_mods,
  base_depth=FIELD_DEPTH)` (frozen; each field holds only its stage's
  mods; `base_depth` is where a card's pointers start: the run's chain
  table plans each chain at its own), with `flat` (the mods in stage
  order, what `assemble` takes), `added_slots`, `draws_randomly`,
  `then(other)` (stage by stage: both chains' stage 1, then both chains'
  stage 2, then stage 3; refuses two base depths) and `at_depth(depth)`.
  `EMPTY_CHAIN`.
  `staged_chain_of(mods)` splits a flat chain and refuses one out of
  stage order, naming the mod; it never reorders. `built_staged_chain(
  specs, context, where)` is `chain_of` then `staged_chain_of`, its
  errors prefixed with `where`: the way every chain (task,
  augmentation, shared suite) is built.
- `shared_suites.py`: `SharedSuites(every_card, games)`, a run's shared
  augmentation chains, built once (`NO_SHARED_SUITES`: no suites;
  `game_suite(game)`, empty for a game without one).
  `builtin_game_suite_specs(game)`: for a game with a `DECK_MASKS` entry,
  a mask on one deck key group per card, then a mask on one more random
  chunk with chance `EXTRA_MASK_CHANCE` (0.1); none for any other game.
  Masks only, so a held-out game can run it (nothing to borrow).
- `fixed_keys.py`: `FixedKeys.of(game -> keys)`, a fixed key set per game
  (hashable, checked once); `key_ids(tables, game)` is strict: every key
  must be a run key with a masked chunk in the game's X, else a
  `ValueError` naming the game and the keys (a renamed key, a whole-card
  run). `top_level_keys(paths)`: field paths -> the top-level keys whose
  chunks hold them (the one reduction, also behind `deck_key_groups_for`).
- `chunk_draws.py`: the draws the mods share (`counts_per_card`,
  `uniform_between`).
- `deck_masks.py`: each game's deck-defining mask table (`DECK_MASKS`,
  game -> `DropTable` of field-path tuples, with the measurements behind
  the weights) and `deck_key_groups_for(game)`, the table as top-level key
  groups and their chances (a nested path masks its whole top-level
  key). The object path's `DEFAULT_AUGMENTATIONS`
  (`src/dojos/augmentation_defaults.py`) wraps each outcome in a
  `FieldMask`; the tables have no other home.
- `planned_slot_mods.py`: `PlannedBorrow(low, high, lenders,
  lending_rows)` (BorrowChunks' host form: a count per card uniform in
  `[low, high]`, each slot a lender from `lenders`, which
  `BorrowChunks.planned` fills from `BorrowSpec.lenders_of`, the one rule
  both forms use, a card of its lending rows and one of its depth-1
  chunks; a card with no chunk lends nothing; a game with no lenders is
  refused) and `PlannedAbsentKeyFill(keys)` (AbsentKeyFill's;
  `FillKeys(covered, masked_ids)` per game: each fixed key a card lacks
  gets its masked chunk, in key order; a key counts as present when it or
  a descendant key is among the card's ids or the ids earlier mods add).
  Distributions match the device forms, not draws.
- `planned_selections.py`: the selections' host forms (`HostSelection`,
  each over real slots only): `PlannedRateSelection(rate)`,
  `PlannedCountSelection(low, high)` (per card a count uniform in
  `[low, high]`, then that many of its real slots at random),
  `PlannedOneChunkByChance(chance)`, `PlannedKeyGroupSelection(groups)`
  (per card a group drawn from its game's `HostKeyGroups(cumulative,
  targets)`; `targets_drawn` gives each chosen slot its target key, the
  one draw `chosen` and subtree masking share) and
  `PlannedKeySelection(keys)` (per game a registry mask, exact keys:
  ExpandFields'). `host_key_groups_of(cumulative, members, tree)` widens
  a game's groups from host arrays: a key under a selected key targets
  the outermost selected key above it, an ancestor of a selected key
  (none selected above it) targets itself, so a key deeper than a
  card's pointers reach is hidden through the nearest ancestor the card
  holds. Distributions match the device selections, not draws (the
  widened groups where no key is deeper than a card's pointers, as in a
  field run).
- `planned_pointer_mods.py`: the stage-2 host forms (`HostPointerMod`):
  `PlannedDrop(selection)` (weight 0), `PlannedMask(selection, masked)`
  (each chosen slot its own key's masked chunk in the segment's game),
  `PlannedSubtreeMask(selection, masked)` (MaskEdit under a key-group
  selection: per card and target, the first slot under it in slot order
  becomes the target's masked chunk and every other drops to weight 0,
  so a masked field reveals neither its children's count nor their
  names; at base depth 1 it equals the device mask) and
  `PlannedShuffle()` (each card's ids and weights in a random order).
  `run_wide_masked_ids(tables)`: each game's masked chunk per registry
  key as run-wide ids (`NO_MASKED_CHUNK` where it has none, NO_KEY
  included), so another game's chunk is never masked.
- `vector_mod_table.py`: `VectorModTable(edits)`, the run's stage-3
  edits numbered once (`len` is `V`): one entry per distinct edit,
  whatever its selections; a chain listing one edit twice uses a second
  entry; entries in first appearance across the chain table. Its
  entries are `VectorEdit`s (`planned_chains_of` refuses a vector mod
  whose edit is not one).
- `planned_assembly.py`: the planner's device stage.
  `PlannedAssembler(tables, vector_mods).assembled(bay, generator)` ->
  `PlannedBatch(batch, groups)`: the bay's arrays copied to the device
  (synchronous, and always a copy: the batch never shares the bay's
  storage, so the bay may refill at once), one gather from the run table
  (`run_table[chunk_ids]`, key ids `run_chunk_key_ids[chunk_ids]`), then
  each vector mod table entry's edit under its mask, in table order.
  Every bay row is a card, padding rows included (absent, weight 0, each
  its own group), so the batch is `[B_max, W_max]`; refuses a bay of
  another table's entry count. At base depth 1 with no mods its batch
  is `CardAssembler`'s canonical one slot for slot.
- `expand_fields.py`: `ExpandFieldsSpec(selection, depth=AllLeaves())`
  (config `kind: expand`; its selection one with a host form) ->
  `ExpandFields(selection, depth, skipped)`, stage 1, host only: the
  device assembler cannot open a pointer, so `applied_to` refuses and
  run assembly refuses a dojo whose TRAIN chain holds one.
  `skipping(key_ids)` adds keys it never opens; `planned(tables)` ->
  `PlannedExpandFields`, the skipped keys widened to their subtrees.
  Its host form chooses among each card's own pointers that can open (not
  a leaf, key not skipped; ids earlier mods add are never opened) and
  replaces each by its frontier at depth, a chunk of a skipped key
  standing as a leaf, so a masked subtree stays one pointer while its
  ancestors open around it. A one-child pointer opens too (a finer chunk
  at no width). `expansions_in(chain)` and `with_skipped_keys(chain,
  ids)` are what `DojoBuildContext.dojo_chains` composes with. Expanding
  every field of a base-depth-1 card to depth k gives the card at base
  depth k + 1 slot for slot (all leaves: base depth -1).
- `chain_planning.py`: the protocols of device mods with host forms:
  `SizeMod` (`planned(tables) -> PlannedMod`: `BorrowChunks`,
  `AbsentKeyFill`, `ExpandFields`), `PointerMod` (`planned(tables) ->
  HostPointerMod`: `ShuffleChunks`, a stage-2 `SelectedEdit`) and
  `VectorMod` (`edit`, `planned_selection(tables)`: a stage-3
  `SelectedEdit`). A mod's stage is its `StagedChain` field (SizeMod and
  PointerMod look alike at runtime). `planned_chains_of(chains,
  tables)` returns the run's chain table as the planner's
  `PlannedChain`s, indexed alike, and the run's `VectorModTable`;
  refuses a mod with no host form of its stage.

## How it works

```mermaid
flowchart LR
    Cfg[config chunk_mods] --> Specs[specs] --> Built[built against ChunkModContext]
    Built --> Chain[StagedChain]
    Chain --> Asm[CardAssembler.assemble rows, mods] --> Batch[ChunkBatch] --> Model[ChunkedCardModel]
    Chain --> Planned[planned_chains_of] --> Planner[StepPlanner]
```

- **Mods on the device.** Every mod returns a new batch, draws only from
  the caller's generator and reads no device value (checked on ROCm under
  `torch.cuda.set_sync_debug_mode("error")`). A config names chains of
  specs (`src/training/config_parsing/chunk_mod_parsing.py`); `chain_of` builds them
  once per run.
- **Stages.** Every mod has a stage (`ModStage`,
  `../step_planning/mod_stage.py`): `BorrowChunks` and `AbsentKeyFill`
  change a card's chunk count (1); `MaskEdit`, `DropEdit` and
  `ShuffleChunks` keep the count and edit ids, weights or order (2);
  `DimEdit`, `KeyMeanBlend` and `KeyScaledNoise` edit vectors and
  weights (3); a `SelectedEdit` has its edit's stage. A chain lists its
  mods in stage order (within a stage, in any order), checked when the
  run builds it. Chains from several sources compose stage by stage
  (`then`): wherever an earlier source holds a higher-stage mod than a
  later one, the later one now runs first. So an augmentation's
  borrowing runs before a task's mask (a borrowed chunk of a masked key
  is masked too, and a task's count-selected edit sees borrowed chunks),
  and a game suite's masks run before self-pair variants' dims. All stages still run
  as `ChunkMod`s on the device; the planner's host forms run beside them
  until the trainer moves to the planner (slice 2f).

## How to run

```python
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.card_assembler import CardAssembler
from src.utils.chunk_mods.chain_planning import planned_chains_of
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.staged_chain import built_staged_chain

tables = ChunkTables.build(...)          # ../chunk_inputs/
assembler = CardAssembler(tables, extra_slots=4)
batch = assembler.assemble(GameId.MTG, rows, (), generator)   # rows: int64 [B] on cuda
embeddings = model(batch)

# Mods: specs from a config's chunk_mods section, built once per run
context = ChunkModContext.of(tables, card_snapshots, holdout, statistics)
chains = parse_chunk_mod_chains(top.optional_section("chunk_mods"))
chain = built_staged_chain(chains["deck_masked"], context, "deck_masked")  # refuses stage disorder
batch = assembler.assemble(GameId.MTG, rows, chain.flat, generator)

# The chains' host forms, for the step planner (../step_planning/)
planned, vector_mods = planned_chains_of((chain,), tables)
bay = StepBuffers.allocate(limits, 1, pinned=True, vector_mods=len(vector_mods))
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
