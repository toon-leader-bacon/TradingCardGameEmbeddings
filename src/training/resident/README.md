# resident

The resident trainer: training the chunked card model
(`../../encoder_model/chunked/`) with every card's chunk vectors (X)
resident on the device, over dojos that keep the contract in
`../../dojos/resident/`. Here: the model's settings, builders and
checkpoint files; the run config, the dojo catalog and run assembly; and
the trainer, from order composition and the StageManager to the step and
round loop. The catalog has no dojo kind yet: the first come with the
deck tables (step 5 of `plans/resident_training.md`).

## Files

- `chunked_model_spec.py`: the settings, as frozen specs.
  - `FrozenEncoderSpec(text_encoder, whitening_stats, compute_precision)`:
    the frozen stages in a form that rebuilds them: a pretrained text
    encoder (a checkpoint name, loaded frozen), optional token whitening,
    and mean pooling (the only pooling a frozen stage can have).
  - `KeyNormalizationSpec(statistics, unseen_keys=global_fallback)`.
  - `ReaderSpec = MeanReaderSpec | QueryReaderSpec(num_queries)`.
  - `EmbeddingHeadSpec = LinearHeadSpec(size) |
    ResidualMlpHeadSpec(size, hidden_dim=512, num_blocks=3)`.
  - `ChunkedModelSpec(chunker, chunker_version, frozen, key_normalization,
    reader, head, context)`: the model's identity. The feature cache is
    not part of it (a runtime setting, passed beside it), nor the
    `KeyRegistry` (derived from the run's chunk snapshots).
  - `build_frozen_chunk_encoder(spec, device, feature_cache=None)`: the
    `FrozenChunkEncoder`, its fingerprint (fp16 storage, pooled cut) and
    optional cache; it refuses a cache that is not pooled fp16.
  - `build_chunked_model(spec, encoder, registry, statistics, device)`:
    the `ChunkedCardModel`, its trained stages initialized from torch's
    global RNG (the caller seeds it). It refuses a `chunker_version`
    other than the code's, statistics given exactly when the spec has no
    key normalization (or missing when it has), and statistics fitted
    under another chunker or other frozen stages than the encoder's. The
    run's full statistics check (holdout, snapshots) is
    `KeyStatisticsStamp.require_fits`, at assembly.
- `chunked_checkpoint.py`: a checkpoint directory that rebuilds the model
  from its files alone. `save_chunked_model(directory, model, spec,
  holdout)` writes `encoder.pt` (the model's state), `model_spec.yaml`
  (the spec, its stats paths naming the copies), `frozen_stages.json`
  (the encoder's fingerprint, text encoder revision included),
  `key_registry.json`, `holdout.json` (readable by the object path's
  `load_checkpoint_holdout`) and copies of the whitening and key
  statistics files. The caller stages and renames the directory.
  `load_chunked_checkpoint(directory, device, feature_cache=None)`
  rebuilds the model in eval mode and refuses frozen stages that now
  build differently (e.g. a text encoder the Hub serves at another
  revision), another chunker version, and normalization buffers that
  differ from the copied statistics file (which is authoritative).

- `order_composition.py`: `OrderComposer(assembler)` turns a step's
  orders (`DojoOrder(dojo, order)`) into one model input,
  `ComposedBatch(batch, groups, layout)`. Each segment is assembled
  under its chain, widened to the run-wide `chunk_width` (the largest
  `C_max` over the run's games plus the assembler's `extra_slots`;
  empty slots are zero vectors, weight 0, `NO_KEY`) and concatenated, so
  every step has one shape as long as every order fills the budget. Group
  ids run consecutively across segments (built on the host, one copy),
  copies default to 1, and the layout gives each order's dojo and
  `[start, stop)` rows (`OrderSlice`).
- `head_optimizers.py`: `HeadOptimizers`, one fused AdamW per dojo head
  by dojo name (fused, so a non-finite step can be skipped on the device
  through the optimizer's `found_inf`). `register(dojo, head | None)` at
  assembly, `optimizer_of`, `renew(dojo, head)` after a head reset (the
  moments do not carry over), `set_learning_rate` (every head, and heads
  registered later), `move_state_with_head(dojo)` (the optimizer state
  onto its parameters' devices after a move), `state_multiplier()` (2)
  and `state_dict()` (headed dojos only).
- `stage_manager.py`: `StageManager(budget_bytes, fixed_bytes, dojos,
  heads, deck_tables)` keeps the device within a VRAM budget. Always
  resident and not units: X, the model, the encoder optimizer and an
  activation reserve (`fixed_bytes`; refused at construction if over
  budget). Units (`StageUnit`): `DojoUnit(dojo, DojoPart)`, each dojo's
  TRAIN tables, scoring tables and head (parameters x 4 bytes x
  (parameter, gradient and optimizer state); headless dojos have none),
  sized from `footprint()`; and `DeckTableUnit(source)`, each shared deck
  table (`DeckTable.nbytes()`), on the device whenever a dojo of the
  window reads it, counted once however many do. It refuses a dojo
  reading a deck table not in `deck_tables`, and a table no dojo reports
  reading (it would never be made resident).
  `windows(phase, held_out)` plans a phase's windows (`StageWindow(
  trained, scored)`: the diet dojos with every part, the held-out dojos
  with scoring tables and head); this version plans exactly one and
  refuses a phase that does not fit. `enter(window)` benches every unit
  leaving the device, across all dojos, before loading any, moving a
  head's optimizer state with it, and deck tables likewise; `tiers()`
  says where each unit is; `planned_bytes(window)` is the fixed part
  plus the window's resident units (what the budget is checked against)
  and `budget_bytes` the budget. Several windows and staging on a side stream
  come later behind the same interface.

- `resident_run_config.py`: `parse_resident_run_config(document,
  kinds=RESIDENT_DOJO_KINDS)` -> `ResidentRunConfig(run, plan, model,
  feature_cache, regression_loss, chunk_mods, dojos)`, parsed strictly
  (unknown and unread keys raise, naming their location). `RunSettings`
  is the `run:` section. The plan (phases, holdout, held-out dojos,
  seed, eval cap, faults, loss weighting) is the object trainer's
  `TrainingPlan`, read by the same shared parsers; a phase without
  `dojos:` trains every dojo not held out. The config alone refuses a
  phase or `held_out_dojos` name that is no dojo, an augmentation
  chain not in `chunk_mods:`, and a same-game borrow on a dojo reading a
  held-out game (which has no TRAIN rows to lend). See the example
  below.
- `dojo_catalog.py`: `RESIDENT_DOJO_KINDS`, each dojo kind's parser
  (`DojoSpecParser`, `../config_parsing/resident_dojo_parsing.py`): an
  entry's own keys and its shared ones (`DojoEntry(name, augmentation,
  head_reset)`) -> its `ResidentDojoSpec`. Empty until step 5.
- `run_assembly.py`: a parsed config -> the trainer's parts, once, on
  the host. `open_run_tables(config, shelf)` refuses whitening stats
  fitted for another run, opens the card and chunk snapshots of every
  game the dojos read, builds the frozen encoder and X (`RunTables`;
  shared with `scripts/fit_key_statistics.py`).
  `assemble_resident_run(config, shelf)` then loads the key statistics
  (`ChunkModContext.of` checks them against the run), seeds torch from
  the plan and builds the model, builds the dojos (those not derived
  first, then the derived ones with the rows the others cover) against
  one `DeckTables` registry, so each deck table is built once on its
  first request, refuses
  a built dojo not named as its spec, built under another holdout, or
  whose TRAIN chain can add more chunks than `extra_slots`, registers
  every head,
  sizes the fixed part (`fixed_bytes_of`: X, the model with a gradient
  and two AdamW states per parameter, the frozen stages when on the
  device, the activation reserve), builds the StageManager over the
  dojos and `DeckTables.built()`, and checks every phase's window
  against the VRAM budget. Everything that can be refused is refused
  here, before a run directory exists.
- `resident_step.py`: `TrainingStep(runner, loss_weighting,
  draws).take(dojo, optimizers, max_grad_norm, ledger)`, one step with no
  device read: the dojo's TRAIN order through the run's `OrderRunner`
  (`order_composition.py`: refused unless it fills the budget, composed,
  embedded, the dojo's loss on its slice; shared with scoring), the total (weight x value /
  max(baseline, floor) under loss weighting, the raw value without),
  backward, gradient clipping over the encoder and the dojo's head, and
  the fused AdamW steps with `found_inf` set from the device, so a
  non-finite step leaves every weight and optimizer state as it was.
  `StepOptimizers(encoder | None, heads)`.
- `step_ledger.py`: `StepLedger`, a phase's per-dojo counters on the
  device: the log window's loss sums (good steps only), and the failure
  runs (per dojo and run-wide, with their round peaks) and per-dojo
  phase totals. `log_window()` and `round_faults()` are the only reads,
  one copy each. A test runs steps under `torch.cuda.set_sync_debug_mode(
  "error")` on the GPU. `fault_verdict(faults, policy)` applies the object
  trainer's `FaultPolicy` limits (reached at equality).
- `scoring.py`: `scoring_draws(seed, dojo, split, device)`, the fixed
  draws of a dojo's split (a blake2b digest, so every round and process
  scores the same inputs), and `SplitScorer(runner,
  baseline_floor).scored(dojo, split, max_examples, draws)`, the split's
  example-weighted loss and floored baseline, one read per dojo.
- `resident_trainer.py`: `ResidentTrainer(plan, TrainerParts(model,
  dojos, composer, stage, heads, head_resets), TrainerSettings(budget,
  log_every), checkpointer, listeners).run()`. The constructor refuses a
  `head_resets` not naming exactly the dojos, a dojo built under
  another holdout, a plan name that is no dojo, a head
  reset policy on a headless dojo, and a phase freezing the encoder that
  trains a headless dojo (its steps would train nothing).
- `resident_records.py`: `ResidentRoundRecord(phase, round_index,
  window, tiers, vram_peak_bytes)`, given each round to listeners that
  are `ResidentRunListener`s (a `RunListener` with
  `on_resident_round`), beside the object path's `RoundReport`.
- `resident_checkpointer.py`: `DirectoryResidentCheckpointer(
  run_directory, spec)`: `save` writes a phase's new best to
  `<phase>_round<NNNN>/` (the chunked checkpoint files) and deletes the
  previous one; `save_latest` writes `latest/` with `state.pt` (the
  encoder optimizer's state, every head's weights and every head
  optimizer's state). Written through `replace_directory`. No resume
  yet.

The `model:` section's shape is read and written in one place,
`../config_parsing/chunked_model_parsing.py`: `parse_chunked_model`
reads a run config's section or a checkpoint's `model_spec.yaml` (the
strict `ConfigSection` rules: unknown or unread keys raise), and
`model_config_of(spec)` writes the same shape back.

```yaml
model:
  chunker: field                       # a ChunkerKind
  chunker_version: 1                   # optional: the code's when absent
  frozen:
    text_encoder: answerdotai/ModernBERT-base
    whitening_stats: data/whitening/modernbert_tokens.pt   # optional
    compute_precision: fp16
  key_normalization:                   # optional: none when absent
    statistics: data/key_statistics/run.pt
    unseen_keys: global_fallback       # optional (the default)
  reader: {kind: query, num_queries: 8}                    # or {kind: mean}
  head: {kind: residual_mlp, size: 256, hidden_dim: 512, num_blocks: 3}
                                       # or {kind: linear_projection, size: 256}
  context: {kind: none}                # or {kind: group_attention, num_layers: 2,
                                       #   num_heads: 4, ffn_dim: 1024, dropout: 0.1, norm_first: true}
```

`ChunkedModelSpec` refuses a `group_attention` context whose `num_heads`
does not divide the head's `size`, at config load.

A resident run config (`scripts/run_resident_training.py`):

```yaml
run:
  run_directory: data/runs/resident_parity   # must not exist yet
  device: cuda
  step_budget: 1024             # B: cards per step, every order fills it
  log_every: 200
  vram_budget_mib: 14000
  activation_reserve_mib: 2048
  extra_slots: 4                # free chunk slots per card, for mods that add chunks
seed: 0
eval_examples_per_dojo: 2000
holdout: {seed: 0, tier_ratios: [8, 1, 1], held_out_games: [gwent]}
model: {...}                    # as above
feature_cache: {ram: {capacity_mib: 4096}}   # optional: tiers only (pooled, fp16)
chunk_mods: {jittered: [{kind: shuffle}]}    # optional: named chains
dojos:
  - name: decks.mtg             # unique
    kind: decks.single_card     # a RESIDENT_DOJO_KINDS kind (step 5)
    augmentation: jittered      # optional: a chunk_mods chain, TRAIN only
    head_reset: {kind: every_rounds, every: 5}   # optional: never | on_saturation
    game: mtg                   # ...and the kind's own keys
held_out_dojos: []              # optional: scored every round, never trained
phases: [...]                   # as the object config
faults: {...}                   # optional: FaultPolicy
regression_loss: mse            # optional
loss_weights: {...}             # optional, with baseline_floor, weight_by_baseline
```

## How it works

A phase enters its window (the StageManager benches every unit leaving
the device, then loads the phase's dojos and the held-out ones), sets
the encoder trainable or frozen (a fused AdamW over the model only when
trainable; heads always have theirs) and opens its tracker, sampler and
ledger. A round:

1. Draw the round's schedule from the diet over the window's ACTIVE,
   unquarantined dojos (`random.Random(plan.seed)`), then take its
   steps. Each step sets the learning rates (the phase's rate times
   `lr_schedule.multiplier(step_attempts, max_steps)`); a step that
   raises counts as its dojo's failure, and its gradients and memory are
   freed. Every `log_every` steps, and once for a round's last partial
   window, a log line gives each dojo's steps, failures, mean loss and
   normalized loss, and the seconds per step (wall clock between two
   reads, which synchronize).
2. Read the round's fault counters: quarantine dojos past
   `max_consecutive_dojo_failures` or `max_total_dojo_failures`; past
   `max_consecutive_failures` the run stops, keeping the last good
   checkpoint. Faults are decided at round end, not mid-step, since a
   decision per step would read the device every step; a dojo failing
   every step fails for the rest of that round. Once past a per-dojo
   limit, its later failures neither advance nor end the run-wide run
   (as if already out of the schedule, as the object trainer would have
   it), so one broken dojo cannot make the run give up.
3. Score every resident dojo on VALIDATION (eval mode, no gradients, at
   most `eval_examples_per_dojo` examples, fixed draws); a dojo whose
   scoring raises is logged and left out. The tracker updates from the
   normalized losses; the `RoundReport`'s `step` is the phase's step
   attempts.
4. Notify the listeners (and `ResidentRunListener`s with the round's
   tiers and peak VRAM); on CUDA, log the round's peak allocated and
   reserved VRAM beside the window's planned bytes and the budget (the
   peak is reset when a phase enters its window and after each round,
   so it measures training only). Save a new phase best (as the object
   trainer: `is_better_round` over the diet dojos) and `latest/`.
5. Reset heads by their policies (after saving, so a checkpoint holds
   the heads its round scored); a reset head gets a fresh optimizer.

The phase ends at saturation, its round cap, every dojo quarantined, or
the run giving up.

## How to run

```bash
# Key statistics first, when model.key_normalization names a file
PYTHONPATH=. python scripts/fit_key_statistics.py configs/resident/run.yaml \
    --out data/key_statistics/run.pt --scale-floor 1e-3
# Assemble everything and stop (nothing written)
PYTHONPATH=. python scripts/run_resident_training.py configs/resident/run.yaml --check
# Train: run_config.yaml, run.log, rounds.csv, checkpoints.csv and the checkpoints
PYTHONPATH=. python scripts/run_resident_training.py configs/resident/run.yaml \
    --set run.run_directory=data/runs/resident_2
```

The model alone:


```python
from src.training.resident.chunked_checkpoint import load_chunked_checkpoint, save_chunked_model
from src.training.resident.chunked_model_spec import build_chunked_model, build_frozen_chunk_encoder

encoder = build_frozen_chunk_encoder(spec.frozen, device)
torch.manual_seed(seed)
model = build_chunked_model(spec, encoder, tables.registry, statistics, device)
save_chunked_model(run_dir / "latest", model, spec, holdout)
model = load_chunked_checkpoint(run_dir / "latest", device)
```
