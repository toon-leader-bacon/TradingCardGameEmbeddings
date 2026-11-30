# chunk_inputs

A run's X for the chunked model (`src/encoder_model/chunked/`): every
game's distinct chunk vectors on the device, each card row's chunk ids,
and the card assembler that turns card rows (plus chunk mods) into the
`ChunkBatch` the model reads. Also fitting the key statistics the model's
key normalization uses.

The model never gathers from X and never applies mods: a dojo or the
trainer asks the assembler for "these card rows of this game, with these
mods" and hands the batch to the model.

## Files

- `game_chunks.py`: `GameChunks`, one game's X: `table` (fp16 `[N + 1,
  d]`, row `pad_row` = N zeros), `card_chunks` (int32 `[n, C_max]`, card
  snapshot row -> chunk ids, padded with `pad_row`), `chunk_key_ids`
  (int32 `[N + 1]`, registry ids; `NO_KEY` for whole-card chunks and the
  pad) and `masked_chunk_ids` (int32 `[K]`, registry id -> the game's
  masked chunk, `pad_row` where it lacks the key). `key_registry_of
  (snapshots)` (every game's keys, sorted by game then key) and
  `build_game_chunks(snapshot, encoder, registry, device)`, which encodes
  the chunk texts durably (through the encoder's cache to its disk tier).
- `chunk_tables.py`: `ChunkTables(registry, frozen_stages, games)`, a
  run's X: one registry, one set of frozen stages, one chunker, one
  device, checked at construction. `ChunkTables.build(snapshots, encoder,
  device)` is the way to make one; `chunks_of(game)`, `chunker`, `device`.
- `card_assembler.py`: the `ChunkMod` Strategy (`applied_to(batch, game,
  tables, generator)` returns a new batch, draws only from the generator,
  reads no device value) and `CardAssembler(tables, extra_slots)
  .assemble(game, rows, mods, generator)`: rows' chunks gathered from X as
  float32, weight 1 per real chunk and 0 per pad, `extra_slots` empty
  slots after `C_max` for mods that add chunks, then each mod in order.
  No mods: the canonical cards.
- `key_statistics_fit.py`: `fit_key_statistics(tables, card_snapshots,
  holdout, scale_floor)` and `statistics_stamp_of(tables, holdout,
  games)`. The fit covers the TRAIN-tier cards (`CardSnapshot.tier_mask`)
  of the tables' games less the holdout's held-out games: per key, the
  mean of its chunk vectors (a chunk counts once per card holding it), and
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
- **No leak through statistics.** Only TRAIN-tier cards of training games
  are fitted; held-out games are neither fitted nor stamped, and their
  keys get the model's unseen-key policy.

## How to run

```python
from src.training.chunk_inputs.card_assembler import CardAssembler
from src.training.chunk_inputs.chunk_tables import ChunkTables
from src.training.chunk_inputs.key_statistics_fit import fit_key_statistics

tables = ChunkTables.build({GameId.MTG: mtg_chunks, GameId.GUNDAM: gundam_chunks},
                           encoder, torch.device("cuda"))
statistics = fit_key_statistics(tables, card_snapshots, holdout, scale_floor=1e-3)
assembler = CardAssembler(tables, extra_slots=4)
batch = assembler.assemble(GameId.MTG, rows, (), generator)   # rows: int64 [B] on cuda
embeddings = model(batch)
```
