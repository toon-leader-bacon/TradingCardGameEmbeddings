# chunk_inputs

A run's X for the chunked model (`src/encoder_model/chunked/`): every
game's distinct chunk vectors on the device, each card row's chunk ids,
and the card assembler that turns card rows (plus chunk mods) into the
`ChunkBatch` the model reads. Also fitting the key statistics the model's
key normalization uses.

The model never gathers from X and never applies mods: a dojo or the
trainer asks the assembler for "these card rows of this game, with these
mods" and hands the batch to the model.

It lives in `src/utils/` because both the resident dojos (each segment's
chain, their task chains) and the trainer (assembling batches, building
the config's chains) use it. It imports `data_refinement`,
`encoder_model` and `schema`, so those three must never import it.

## Files

- `game_chunks.py`: `GameChunks`, one game's X: `table` (fp16 `[N + 1,
  d]`, row `pad_row` = N zeros), `card_chunks` (int32 `[n, C_max]`, card
  snapshot row -> chunk ids, padded with `pad_row`: base depth 1),
  `card_roots` (int32 `[n]`, each card's root id, `pad_row` for none:
  base depth 0; `holds_roots`, from the chunker, says whether it has
  any; both card layouts are interim device copies until the step
  planner), `card_forest` (int32 `[n, F_max]`, every node of each
  card's tree: what key statistics are fitted over; a field or
  whole-card run's is `card_chunks`), `chunk_key_ids`
  (int32 `[N + 1]`, registry ids; `NO_KEY` for whole-card chunks and the
  pad) and `masked_chunk_ids` (int32 `[K]`, registry id -> the game's
  masked chunk, `pad_row` where it lacks the key) and `unknown_row` (the
  card snapshot's Unknown sentinel row, whose chunk list is empty). `key_registry_of
  (snapshots)` (every game's keys, sorted by game then key) and
  `build_game_chunks(snapshot, encoder, registry, device)`, which encodes
  the chunk texts durably (through the encoder's cache to its disk tier).
  A registry holding some of a game's keys must hold all of them; one
  holding none (a trained model's, for a game it never saw) gives every
  key `NO_KEY`.
- `key_tree.py`: `KeyTree(parents)`, the registry's keys as a forest
  (host only): `parents` (int32 `[K]`, `NO_KEY` for a top-level key),
  `ancestors_of(key_id)` (nearest first) and `descendants_of(key_id)`.
  `key_tree_of(snapshots, registry)` reads parents off the snapshots'
  chunk trees (a child chunk's key's parent is its parent chunk's key),
  never off key text; a field or whole-card run's keys are all
  top-level. The tables the step planner's subtree masking reads.
- `chunk_tables.py`: `ChunkTables(registry, frozen_stages, games,
  key_tree, run_table)`, a
  run's X: one registry, one set of frozen stages, one chunker, one
  device, checked at construction. `ChunkTables.build(snapshots, encoder,
  device)` is the way a run makes one; `ChunkTables.build_for_model(
  snapshots, encoder, registry, device)` builds X for a trained model
  over its registry and frozen stages (the final check);
  `chunks_of(game)`, `chunker`, `device`. **Run-wide ids:** `run_table`
  (fp16 `[sum(N + 1), d]`) holds every game's table back to back, in the
  tables' game order, each with its own pad row; each game's `table` is a
  view of it (checked: the views tile it exactly). A run-wide chunk id is
  a game's local id plus `chunk_starts[game]`; `pad_id` is the last row
  (the shared pad); `run_chunk_key_ids` (int32 `[sum(N + 1)]`) every
  run-wide id's key. The build allocates the run table once and copies
  each game in (peak: the run table plus about two of a game's tables). The step planner
  (`../step_planning/`) writes run-wide ids; the device mods still read
  each game's view with local ids.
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
- `key_statistics_fit.py`: `fit_key_statistics(tables, card_snapshots,
  holdout, scale_floor)` and `statistics_stamp_of(tables, holdout,
  games)`. The fit covers the TRAIN-tier cards (`CardSnapshot.tier_mask`)
  of the tables' games less the holdout's held-out games, over every
  node of each card's tree (`card_forest`, so a deeper key has its own
  moments): per key, the mean of its chunk vectors (a chunk counts once
  per card holding it), and
  with a `scale_floor` the floored per-dimension deviation as its scale;
  the global mean and scale over every chunk. The stamp is derived, never
  passed in; a run checks statistics with `statistics.stamp.require_fits(
  statistics_stamp_of(tables, holdout, tables.games))`.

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
  game suite's extra mask).
- `chunk_edits.py`: `SelectedEdit(selection, edit)`, the ChunkMod, and
  its spec. Edits: `DropEdit` (weight 0), `DimEdit(low=0.25, high=0.75)`
  (weight times a draw), `MaskEdit` (the key's masked chunk; chunks the
  game cannot mask are left alone), `KeyMeanBlendSpec(low=0, high=1)` ->
  `KeyMeanBlend` (toward the key's centre; needs statistics) and
  `KeyScaledNoiseSpec(std=0.1)` -> `KeyScaledNoise` (Gaussian times the
  key's scale; ones without statistics or scales). Centres and scales are
  `KeyNormalization.from_statistics(..., GLOBAL_FALLBACK)`'s buffers.
- `chunk_slot_mods.py`: `ShuffleChunks` (a random slot order per card)
  and `BorrowSpec(low=1, high=2, source=SAME_GAME)` -> `BorrowChunks`:
  per card, up to `high` free slots (weight 0, in slot order) each get a
  chunk of a random lending card, at weight 1; `ANY_GAME` draws a lending
  game per slot (`added_slots` = `high`). A batch of a game that lends
  nothing is refused with SAME_GAME. `AbsentKeysSpec(keys)` ->
  `AbsentKeyFill`: per card, each fixed key it has no real chunk of gets
  the key's masked chunk in a free slot at weight 1 (`added_slots` = the
  most keys of any game), so after masking every card shows the same
  masked fields.
- `mod_stage.py`: `ModStage`, `SIZE_CHANGING` (1), `POINTER` (2),
  `VECTOR` (3), ordered.
- `staged_chain.py`: `StagedChain(size_mods, pointer_mods, vector_mods,
  base_depth=FIELD_DEPTH)` (frozen; each field holds only its stage's
  mods; `base_depth` is where a card's pointers start, which
  `OrderComposer` passes to `assemble`), with `flat` (the mods in stage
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

## How it works

```mermaid
flowchart LR
    Snap[chunk snapshots] --> Build[ChunkTables.build]
    Enc[FrozenChunkEncoder] --> Build
    Build --> Tables[ChunkTables: X per game + KeyRegistry]
    Tables --> Asm[CardAssembler.assemble rows, mods]
    Asm --> Batch[ChunkBatch] --> Model[ChunkedCardModel]
    Tables --> Fit[fit_key_statistics] --> Stats[KeyStatistics] --> Norm[the model's KeyNormalization]
```

- **One registry, built once.** `ChunkTables.build` makes the registry
  from every game's snapshot, then each game's X against it, so key ids
  can never point at another registry's keys.
- **Durable encodes.** X's texts go to the cache's disk tier, so the
  model's live `embed(cards)` later reads the same rows (a padded text
  encoder's output shifts slightly with its batch; the cache pins each
  text's first encode).
- **Mods on the device.** Every mod returns a new batch, draws only from
  the caller's generator and reads no device value (checked on ROCm under
  `torch.cuda.set_sync_debug_mode("error")`). A config names chains of
  specs (`src/training/config_parsing/chunk_mod_parsing.py`); `chain_of` builds them
  once per run.
- **Stages.** Every mod has a stage: `BorrowChunks` and `AbsentKeyFill`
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
  as `ChunkMod`s on the device.
- **No leak through statistics.** Only TRAIN-tier cards of training games
  are fitted; held-out games are neither fitted nor stamped, and their
  keys get the model's unseen-key policy. Borrowing lends only the same
  TRAIN-tier rows.

## How to run

```python
from src.utils.chunk_inputs.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.key_statistics_fit import fit_key_statistics

tables = ChunkTables.build({GameId.MTG: mtg_chunks, GameId.GUNDAM: gundam_chunks},
                           encoder, torch.device("cuda"))
statistics = fit_key_statistics(tables, card_snapshots, holdout, scale_floor=1e-3)
assembler = CardAssembler(tables, extra_slots=4)
batch = assembler.assemble(GameId.MTG, rows, (), generator)   # rows: int64 [B] on cuda
embeddings = model(batch)

# Mods: specs from a config's chunk_mods section, built once per run
context = ChunkModContext.of(tables, card_snapshots, holdout, statistics)
chains = parse_chunk_mod_chains(top.optional_section("chunk_mods"))
chain = built_staged_chain(chains["deck_masked"], context, "deck_masked")  # refuses stage disorder
batch = assembler.assemble(GameId.MTG, rows, chain.flat, generator)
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
