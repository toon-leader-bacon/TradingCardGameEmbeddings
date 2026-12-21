# chunk_inputs

A run's X for the chunked model (`src/encoder_model/chunked/`): every
game's distinct chunk vectors on the device, each card row's chunk ids,
the registry's key tree, and fitting the key statistics the model's key
normalization uses. The data layer under the chunk packages: the step
planner (`../step_planning/`) and the mods and card assembler
(`../chunk_mods/`) read it; it imports neither (`tests/utils/
test_layering.py`).

It lives in `src/utils/` because both the resident dojos and the trainer
use it. It imports `data_refinement`, `encoder_model` and `schema`, so
those three must never import it.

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
  `ancestors_of(key_id)` (nearest first), `descendants_of(key_id)` and
  `subtree_mask(key_ids)` (the keys and their descendants as a registry
  mask, one vectorized walk up the parents: the one widening of a key set
  to its subtrees, for ExpandFields' skipped keys, AbsentKeyFill's
  present keys and the key-group selections).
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
  (`../step_planning/`) writes run-wide ids; the device mods
  (`../chunk_mods/`) still read each game's view with local ids.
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

## How it works

```mermaid
flowchart LR
    Snap[chunk snapshots] --> Build[ChunkTables.build]
    Enc[FrozenChunkEncoder] --> Build
    Build --> Tables[ChunkTables: X per game + KeyRegistry]
    Tables --> Fit[fit_key_statistics] --> Stats[KeyStatistics] --> Norm[the model's KeyNormalization]
```

- **One registry, built once.** `ChunkTables.build` makes the registry
  from every game's snapshot, then each game's X against it, so key ids
  can never point at another registry's keys.
- **Durable encodes.** X's texts go to the cache's disk tier, so the
  model's live `embed(cards)` later reads the same rows (a padded text
  encoder's output shifts slightly with its batch; the cache pins each
  text's first encode).
- **No leak through statistics.** Only TRAIN-tier cards of training games
  are fitted; held-out games are neither fitted nor stamped, and their
  keys get the model's unseen-key policy. Borrowing lends only the same
  TRAIN-tier rows (`../chunk_mods/`).

## How to run

```python
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.key_statistics_fit import fit_key_statistics

tables = ChunkTables.build({GameId.MTG: mtg_chunks, GameId.GUNDAM: gundam_chunks},
                           encoder, torch.device("cuda"))
statistics = fit_key_statistics(tables, card_snapshots, holdout, scale_floor=1e-3)
```

Assembling batches and mods from these tables: `../chunk_mods/README.md`.
