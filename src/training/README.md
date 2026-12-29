# training

Trains the card-embedding encoder (`../encoder_model/`) against a suite of
dojos (`../dojos/`). The encoder is the product; dojos are its coaches.
Status: implemented and tested; run end to end on CPU and on the RX 6800
against real Gwent dojos. Runs are launched from a YAML config by
`scripts/run_training.py` (see "How to run").

Start with [`trainer.py`](trainer.py). It is the only file that knows the
whole story; every other file is a piece it delegates to.

## How it fits

```mermaid
flowchart LR
    Plan[TrainingPlan<br/>plan.py] --> Trainer
    Dojos["Dojo Protocol<br/>src/dojos/dojo.py"] --> Trainer
    Encoder["SingleCardModel / MultiCardModel<br/>src/encoder_model"] --> Trainer
    Trainer --> Ckpt[Checkpoint on disk<br/>encoder.pt = the artifact]
    Ckpt -.-> Eval["evaluation/<br/>(post-training, separate)"]
    Eval -.->|extrinsic runs construct| Trainer
```

The trainer sees dojos only through the `Dojo` Protocol, so generic and
contrastive dojos are interchangeable. It never calls `evaluation/`;
evaluation's extrinsic runs construct a `Trainer` of their own (one frozen
phase, no checkpointer) to train fresh dojo heads on a finished encoder.
Mixed precision (`Precision`, `autocast_for`) lives in
`../encoder_model/precision.py`, shared with evaluation's embedders.

## Files

Top level:

- [trainer.py](trainer.py): `Trainer.run()` walks phases -> rounds ->
  optimizer steps. One step trains on one batch from one dojo.
- [phase_run.py](phase_run.py): the per-phase machinery (optimizer,
  tracker, sampler, batch streams) bundled into one object.
- [plan.py](plan.py): `TrainingPlan` -> `Phase`s. A phase says which
  dojos, which `DietRule`, learning rates, whether the encoder is frozen,
  and when to stop (`SaturationSpec`). Also `HardwareLimits`. Frozen and
  validated on construction, so a run is described entirely by its plan.
- [learning_rate_schedule.py](learning_rate_schedule.py):
  `LearningRateSchedule`, a phase's warmup and decay multiplier on its
  learning rates.
- [round_evaluation.py](round_evaluation.py): `evaluate_split_losses`, a
  capped, deterministic scoring pass over one split for every dojo, at a
  given precision. Each dojo gets a `SplitLoss`: its example-weighted mean
  loss and mean `baseline_loss` over the same batches, so
  `SplitLoss.normalized` (loss / baseline) is comparable across dojos. `Trainer` runs it on VALIDATION each round (diet or held-out
  dojos alike) as the tracker's input, the loop's own signal; evaluation's
  extrinsic runs call it once on TEST after training.
- [trainable_encoder.py](trainable_encoder.py): the slice of the model the
  trainer needs.
- [run_config.py](run_config.py): parses a YAML run config (read and
  overridden with `--set key.path=value` by
  `config_parsing/config_document.py`) into a `RunConfig`: the
  `TrainingPlan`, `HardwareLimits`, device, `ModelSpec` and dojo list.
  Unknown keys raise, with their dotted location. `dojos:` and
  `held_out_dojos:` entries are names or fnmatch patterns
  (`"sts2_runs.*"`) matched against the catalog keys, applied in order; a
  quoted `"!pattern"` entry in `dojos:` drops the names matched so far,
  and a pattern or exclusion that matches nothing raises. Held-out dojos
  join the run's dojos without being listed in `dojos:`. The `model:` section
  describes the encoder `scripts/run_training.py` assembles (a
  `CardEmbeddingPipeline`, see `../encoder_model/README.md`): a frozen
  pretrained text encoder (`checkpoint`); an optional `enrichment:
  {kind: whitening, stats_path: ...}` (token whitening, fitted by
  `scripts/fit_whitening.py`); a `pooling:` (`{kind: mean}`, the default;
  `{kind: attention, num_queries}`; or `{kind: transformer, num_layers,
  num_heads, ffn_dim, dropout, inner: {kind: mean | attention}}`); an
  `embedding_head` (`linear_projection`, or `residual_mlp` with optional
  `mlp_hidden_dim` / `mlp_num_blocks`) producing
  `card_embedding_size`-wide embeddings; and for a multi-card model a
  `group_attention:` block (`num_layers`, `num_heads`, `ffn_dim`,
  `dropout`, `norm_first`; defaults 2, 4, 1024, 0.1, true; a
  `GroupAttentionSpec`, `../encoder_model/group_attention_spec.py`) of
  self-attention over each group. Without `group_attention` it is a
  single-card model. The driver logs the trainable parameter count, so
  arms meant to be the same size can be checked under `--check`. With
  token whitening, the driver refuses stats fitted on another
  `checkpoint` or under other card tiers than the run's
  (`HoldoutSpec.card_tier_key`; the deck split does not matter) before any
  dojo is built, and copies the stats file into the run directory as
  `whitening_stats.pt`; the recorded `run_config.yaml` points at that
  copy. An optional `model.feature_cache:` caches what the frozen stages
  make of each card text, so they run once per distinct text
  (`../encoder_model/feature_cache/README.md`):

  ```yaml
  feature_cache:
    cut: pooled                               # pooled (default) | tokens
    cut_layer: 20                             # tokens only; absent = the encoder's output
    storage_dtype: fp16                       # fp32 (default) | fp16 | bf16
    vram: {capacity_mib: 512, policy: lru}    # lru | fifo | lfu | fill_until_full
    ram:  {capacity_mib: 4096, admission: first_offer}  # | second_offer
    disk: {path: data/feature_cache/features.sqlite, capacity_mib: 20480,
           write: warm_only}                  # warm_only | all
  ```

  - An empty section means a single 512 MiB VRAM tier. Naming any tier
    gives exactly the tiers named.
  - `cut: pooled` caches the pooled vector and needs `pooling: {kind:
    mean}`, because attention and transformer pooling are trainable.
  - `cut: tokens` caches token states (one row per token, so tier
    budgets hold far fewer cards); everything after the cut runs live,
    so any pooling works. With `cut_layer: k` (ModernBERT only) the
    encoder's layers above k run live too, and
    `model.trainable_text_layers: n` (n <= layer_count - k; default 0)
    trains its top n layers.
  - A disk tier needs a Hugging Face checkpoint (one with a commit
    hash). The disk stores only warm-ups unless `write: all`.
  - The top-level `warm_feature_cache: [gwent, mtg]` (it requires the
    cache) encodes every card of those games before the first step, at
    `hardware.precision`, at roughly 200 cards/s on the RX 6800 (under
    a second when they are already on disk).
  - `scripts/warm_feature_cache.py <config>` does the same without
    training, to fill the disk.
  - The driver logs each tier's totals after warming and after training,
    and closes the cache however the run ends.
  - `policy` picks a memory tier's eviction (`fifo` suits the RAM tier,
    which never sees VRAM's hits), and `admission: second_offer` stores
    a text only the second time it misses.
  - Random mods (key shuffle, random key mask, weighted field mask)
    stamp the cards they change as do-not-cache: those texts are encoded
    every time and never stored, so cached runs can keep their default
    mods, and `write: all` is safe with them on.
- [model_spec.py](model_spec.py): `ModelSpec` and the pooling, enrichment,
  feature-cache and group-attention specs inside it, the frozen form of
  the `model:` section above. `pooling_label(spec)` gives a pooling's
  stable name for a feature cache fingerprint.
- [feature_cache_assembly.py](feature_cache_assembly.py): a
  `FeatureCacheSpec` -> the `FrozenFeatureCache` it describes.
  `build_fingerprint` names the frozen stages' rows, and
  `assemble_feature_cache` chains the VRAM, RAM and disk tiers it sets.
  `scripts/run_training.py`'s `build_card_pipeline` calls both.
- [teacher_assembly.py](teacher_assembly.py): `teacher_for(game, shelf,
  holdout, settings)`, the composition root for `../teacher/`: opens the
  game's deck snapshot and split index through the `CardShelf`, hands
  them over as `TeacherInputs`, and loads or builds the game's
  `Teacher`. `teachers_for(game, shelf, holdout, views)` does that per
  view of a `TeacherViews`. `scripts/build_teachers.py` and
  `dojo_recipes/teacher_contrastive_dojo_recipe.py` call it.
- [binder_mods.py](binder_mods.py) and
  [binder_mods_spec.py](binder_mods_spec.py): the optional `binder_mods:`
  section (`BinderModsSpec`), a card-field mod pipeline applied once to
  every card of each game before any dojo is built. `modded_binder(game,
  spec)` returns a `ModdedCardBinder` whose `version_for(game)` answers
  the clean binder's version, so card snapshots, metric dojos and the
  contrastive dojo accept it unchanged. See "Binder mods" under How to run.
- [config_parsing/](config_parsing/): the parsers both run configs
  (`run_config.py`, `resident/resident_run_config.py`) delegate to.
  `config_document.py` reads a config file's raw mapping
  (`read_config_document`) and applies `--set` overrides
  (`apply_overrides`). `config_section.py` holds `ConfigSection`, the
  typed, key-checked reader of one mapping (every getter records its
  key, so unread keys raise) and the shared scalar checks.
  `plan_parsing.py` parses what both configs read the same way:
  `parse_phase`, `parse_holdout`, `parse_loss_weighting` (the
  `loss_weights:`, `baseline_floor:` and `weight_by_baseline:` keys),
  `parse_regression_loss`, `parse_device`, `parse_game` and
  `read_positive_finite`. `resident_dojo_parsing.py` parses the
  resident config's `dojos:` list (`resident/README.md`); `diet_parsing.py`,
  `model_parsing.py`, `mod_parsing.py`, `teacher_parsing.py` and
  `student_parsing.py` parse the `diet:`, `model:`, `mods:`,
  `binder_mods:`, `teacher:` and `student:` sections. `chunk_mod_parsing.py`
  parses a `chunk_mods:` section into named chunk-mod chains for the
  chunked model (`../utils/chunk_mods/README.md`), and
  `chunked_model_parsing.py` the chunked model's `model:` section
  (`resident/README.md`); the resident run config reads both, and its
  `staging:` section through `staging_parsing.py` and its `step:` section
  (the step program's composer) through `step_parsing.py`. `ConfigSection.
  optional_or_none` reads a key whose null means the default.
  `model_parsing.py`'s `parse_pooled_feature_cache` reads the resident
  config's `feature_cache:` (its tiers only: a resident cache is always
  the pooled cut stored as fp16). The optional
  `teacher:` section becomes `RunConfig.teacher` (`TeacherViews`, one
  teacher per student split, see `../teacher/README.md`): none of its
  games may be held out, and no view may keep card tiers its split cannot
  see. The optional `student:` section (`StudentSettings`, how
  teacher-sourced dojos deal pseudo-decks) needs `teacher:`. The
  optional `contrastive:` section (`ContrastiveSettings`, see
  `../dojos/contrastive/contrastive_settings.py`) sets every contrastive
  dojo's temperature: `{temperature: 0.07, learnable_temperature: true,
  min_temperature: 0.01}` learns one per dojo, CLIP-style, at the head
  learning rate. Its `centering:` (`none`, `batch` or `running`, with
  `centering_momentum`) subtracts a mean from the InfoNCE units before
  the cosine.
- [run_directory.py](run_directory.py): what both trainers' scripts do
  before and as a run starts: `require_device` (a CUDA device with no
  GPU fails before anything loads), `require_new_run_directory` (a run
  never mixes its files with another's) and `create_run_directory`
  (the directory and the config as run, `run_config.yaml`).
- [whitening_check.py](whitening_check.py): `require_whitening_fits(
  stats_path, text_encoder, holdout)`, refusing token-whitening stats
  fitted on another text encoder or under other card tiers than the
  run's (`HoldoutSpec.card_tier_key`), before anything is built.
- [dojo_catalog.py](dojo_catalog.py): `DOJO_CATALOG`, every dojo a config
  can name, keyed `"<metric source>.<metric stem>"` (e.g.
  `gwent_one.color_mask`). The key becomes the dojo's `name`, so same-stem
  metrics from different games cannot collide. `build_dojos()` loads each
  game's binder (and deck box, card and deck snapshots, and deck split
  index) once, through a `CardShelf`. The 17lands
  keys (`seventeenlands_<family>.<stem>`) each train on their metric's
  all-sets, all-formats slice file. Contrastive
  entries (`contrastive.gwent`, `contrastive.flesh_and_blood`,
  `contrastive.slay_the_spire_2`) read the game's deck snapshot, checked
  against its final deck box when the dojo is built (positives: two cards
  from the same deck; split index under `data/splits/contrastive/`). Run
  `scripts/build_training_snapshots.py` after deck box ingestion. Every dojo, contrastive or metric, takes
  the game's default augmentation mods, or a run config's per-dojo
  replacement (`mods:`); a metric dojo runs them after its own task mods.
  Deck mods are opt-in, for the dojos and groups in `DECK_MOD_GROUPS`.
  Every mod gets its own seed from a stream separate from the dojo's own
  sampling.
- [dojo_recipes/](dojo_recipes/): what the catalog is built from. One
  recipe class per file (`CardDojoRecipe`, `DeckDojoRecipe`,
  `MultiGameCardDojoRecipe`, `ContrastiveDojoRecipe`,
  `TeacherContrastiveDojoRecipe`), the constructor
  Protocols they accept (`dojo_constructors.py`, which also binds the
  run's regression objective onto regression dojos), `CardShelf`,
  `DojoBuildContext`, and the augmentation helpers (`augmentations.py`).
- [preflight.py](preflight.py): `preflight_dojo()` exercises one already-
  built dojo (one TRAIN batch, `compute_loss` against random embeddings,
  and that batch's `baseline_loss`, which must be finite and > 0)
  without an encoder, so a stale split file, a `card_embedding_size`
  mismatch or a degenerate baseline surfaces before an unattended run
  reaches it. Run over the
  first-run candidates by `scripts/preflight_dojos.py`.
- [TODO.md](TODO.md): the checklist to a first real training run.
  [Notes.md](Notes.md): the dated findings behind it (hardware, GPU
  measurements, serialization analysis).
  [ENV_SIZING.md](ENV_SIZING.md): this machine's VRAM, RAM and feature
  cache numbers, the suggested cache budgets, and step time by batch size.

Subdirectories:

- [diet/](diet/README.md): what to train on next (sampler, saturation
  tracker, batch stream).
- [recording/](recording/README.md): what comes out of training (reports,
  checkpointer, listeners).
- [resident/](resident/README.md): the resident trainer: the chunked
  model's spec and checkpoints, its run config and assembly, and the
  step loop over resident dojos.

## Vocabulary

From largest unit to smallest:

| Term | What it is | Where |
|---|---|---|
| **Run** | One `Trainer.run()`: a whole `TrainingPlan` executed against one model and a set of dojos. | `trainer.py`, `plan.py` (`TrainingPlan`) |
| **Phase** | One stage of the plan (e.g. pretraining with everything trainable, then a head-only stage with the encoder frozen). Each has its own diet, learning rates, frozen flag and stopping rule. Phases run in order. | `plan.py` (`Phase`) |
| **Round** | The loop's decision unit within a phase: `steps_per_round` optimizer steps, then one VALIDATION pass over every dojo, after which the diet is re-decided, saturation checked and a checkpoint maybe written. A phase runs until enough dojos saturate or `max_rounds` is reached. | `Trainer._train_round` + `_evaluate_round` |
| **Step** | One optimizer update: pick a dojo from the diet, take its next batch, forward, loss, backward, update. `RoundReport.step` is the running total. | `Trainer._take_step` |
| **Batch** | What one step consumes: examples from **one** dojo, sized by a cost budget (`max_batch_cost`) rather than a fixed count. | `DojoBatch`, `BatchBudget` |
| **Epoch** | **Not a concept here.** Each dojo's TRAIN data is an endless stream that starts another pass whenever it runs out. Dojos differ in size and sampling rate, so "one pass over the data" means something different for each dojo and nothing for the run. Rounds are the unit of progress instead. | `diet/dojo_batch_stream.py` |

```
Run
 └─ Phase 1 … N              (in order)
     └─ Round 0 … ≤ max_rounds
         ├─ steps_per_round × Step   (each = one Batch from one Dojo)
         └─ one VALIDATION pass → RoundReport → saturation, diet, checkpoint
```

**Normalized loss:** every decision below uses each dojo's normalized
VALIDATION loss (loss / its baseline: 1.0 = learned nothing, 0.0 = perfect;
see `../dojos/README.md`), so no dojo's loss scale outweighs another's.
Raw losses are still reported beside them.

**Loss weighting:** the same ratio scales training. `Trainer` multiplies
each step's loss by `weight / max(baseline, baseline_floor)`
(`loss_weighting.py`), so every dojo's untrained loss starts near its
weight and a dojo with `loss_weights: {name: 2.0}` counts twice a baseline
dojo. `loss_weights:` (dojo name to multiplier, default 1.0 each) and
`baseline_floor:` (default 0.05; caps the scale at `1 / baseline_floor`
for a near-deterministic dojo) are top-level config keys, one set for the
whole run. A batch with no usable baseline (a contrastive batch with no
negatives) is skipped before the forward pass and counted in the round's
log line; it is neither a success nor a fault for the fault ledger. A plan
whose `loss_weighting` is `None` trains on the raw loss: that is what
evaluation's extrinsic runs do. `max_grad_norm` clips the weighted
gradient. `scripts/survey_dojo_baselines.py` prints every catalog dojo's
baseline spread, for choosing the floor.

**Regression loss:** the top-level `regression_loss: mse | huber` (default
`mse`) picks the loss every regression dojo trains with
(`RegressionObjective`, `../dojos/loss/`). Huber is quadratic for errors
under 1.345 label stds and linear beyond, so one extreme label cannot
dominate a batch; its baseline (the best constant predictor's Huber loss)
is below 1.0 on heavy-tailed labels. `weight_by_baseline: false` trains on
the raw loss, the control for comparing the two losses (it is an error
alongside `loss_weights:` or `baseline_floor:`). Only the three regression
cells take the objective; the catalog binds it in `_constructor_for`.

**Learning-rate schedule:** a phase's optional `lr_schedule:` section
(`LearningRateSchedule`, `learning_rate_schedule.py`) scales its
`encoder_lr` and `head_lr` alike: `warmup_steps` (linear from near 0,
default 0), then `decay: constant` (the default), `cosine`, which
falls to `min_lr_fraction` of the base rate at the phase's last possible
step (`max_rounds × steps_per_round`; saturation can end the phase
before the decay finishes), or `wsd` (warmup-stable-decay), which holds
the full rate and then falls linearly to `min_lr_fraction` over the last
`decay_fraction` (default 0.1) of the steps after the warmup, ending at
that same last step. With `wsd` a plateau in the VALIDATION loss is not the
schedule's doing until the decay starts. The step count includes skipped and failed
steps, so the schedule follows the budget. A phase with a schedule logs
its multiplier at the end of each round. Example:
`lr_schedule: {warmup_steps: 500, decay: cosine, min_lr_fraction: 0.1}`, or
`lr_schedule: {warmup_steps: 500, decay: wsd, decay_fraction: 0.2}`.

**Saturation:** a dojo whose normalized VALIDATION loss has stopped improving
(no gain larger than `epsilon` for `patience_rounds` rounds) leaves the
diet. It re-enters if its normalized loss rises more than
`reactivation_delta` above its value when it saturated. Both thresholds
are therefore fractions of the dojo's baseline (`epsilon: 0.001` is 0.1%
of it). That can only happen when other dojos move a shared,
trainable encoder: a saturated dojo's own head is not trained, so a head
that overfit before saturating stays out instead of flip-flopping.

## How it works

```mermaid
sequenceDiagram
    participant T as Trainer
    participant S as DietSampler
    participant B as BatchFeed
    participant M as Encoder model
    participant D as Dojo
    participant E as evaluate_split_losses
    participant K as SaturationTracker
    participant C as Checkpointer / Listeners

    loop each Phase
        T->>T: open phase (optimizer, tracker, sampler, batch feed)
        loop each Round (until phase_done or max_rounds)
            T->>K: active_dojo_names()
            T->>S: next_dojo(active) x steps_per_round
            S-->>T: round schedule
            T->>B: begin_round(schedule)
            loop each scheduled step
                T->>B: next_batch(dojo.name)
                B->>D: batches(TRAIN, budget)
                B-->>T: batch
                T->>M: model(batch.inputs)
                M-->>T: embeddings
                T->>D: compute_loss(embeddings, batch)
                D-->>T: loss (backward + optimizer step)
            end
            T->>B: end_round() (worker idle)
            T->>E: VALIDATION losses, ALL dojos
            E-->>T: per-dojo loss
            T->>K: record_round(losses)
            K-->>T: statuses
            T->>C: on_round_end(report); save if best
        end
    end
```

Points worth knowing:

- The diet is re-decided only at round boundaries, from the ACTIVE dojos:
  each round's dojo order is drawn up front as a `RoundSchedule`. A
  quarantine mid-round redraws the rest of the round.
- Batches come from a `BatchFeed` (`diet/batch_feed.py`), one per phase,
  in schedule order (see `diet/README.md`, "Prefetch").
  - `hardware.torch_cpu_threads` (default 1) sets torch's intra-op CPU
    threads at startup. A step's CPU side is many small tensor operations;
    one thread per core spent the CPU spinning idle threads (2026-10-29
    throughput shake-out).
  - With `hardware.prefetch_depth: N` (default 0), a worker thread builds
    the next N scheduled steps while the GPU trains.
    `scripts/run_training.py` passes a `batch_warmer` that pins and warms
    their cards in the model's feature cache, if it has one.
  - The feed's round ends before each evaluation; the worker never
    builds past a round, so it is already idle. Runs are reproducible
    across depths.
  - The feed is closed when the phase ends.
  - A feed error (a dead worker, a call out of schedule order) ends the
    run early ("batch feed failed"), never blaming a dojo.
- One `BatchBudget` (from `HardwareLimits.max_batch_cost` and `cost_of`)
  is passed to every dojo, so no dojo owns a batch size.
- Held-out dojos (`TrainingPlan.held_out_dojos`) are evaluated every round
  but never trained on, so their VALIDATION loss is a never-trained head's.
  `RoundReport.held_out` names them, and the round's log line lists them
  apart, under "untrained heads (held out)". The rounds CSV marks them
  only by an empty status, as it does any dojo outside the phase's diet.
- A phase with `encoder_trainable=False` keeps the encoder in eval mode
  (no dropout) while the dojo heads train; the heads are not part of the
  model, so their mode is untouched.
- Every `RoundReport` carries `elapsed_seconds` (monotonic, since
  `run()` began), for loss-vs-time curves.
- The checkpointer is optional: with `checkpointer=None` nothing is saved
  and `TrainingResult.best_checkpoint` is `None` (evaluation's extrinsic
  runs, smoke tests, dry runs).
- `Trainer` raises if any dojo's `holdout` differs from the plan's, so
  card holdout is consistent across dojos.
- The best checkpoint is chosen per phase; scores are not comparable across
  phases because the diet changes.
- Retention (`DirectoryCheckpointer`): only the best checkpoint of each
  phase stays on disk (a new best deletes the phase's previous one once it
  is fully written), plus `latest/`, rewritten after every round. The
  checkpoints CSV lists every best ever written, so most of its paths no
  longer exist. Each checkpoint holds the whole model (the frozen LM too),
  and `latest/` also holds the optimizer state.
- Nothing here is meant to crash an overnight run. A failing step
  (exception, out-of-memory, non-finite loss or gradient), evaluation,
  checkpoint save or listener is logged and skipped. Gradients are clipped
  to `Phase.max_grad_norm`, and a non-finite gradient skips the step before
  it can reach the weights. Each round logs how many steps were clipped
  and the most-clipped dojos (`GradientClipTally`,
  `gradient_clip_tally.py`). Under `HardwareLimits(precision="fp16")` the
  loss is scaled by a per-phase `GradScaler` and gradients are unscaled
  before clipping; an fp16 overflow only skips the step and halves the
  scale, and counts as a failure only once the scale is at its floor of 1
  (the gradients are then non-finite in true units). A dojo that fails
  `FaultPolicy.max_consecutive_dojo_failures` times in a row (or
  `max_total_dojo_failures` in total) is quarantined for the phase, and
  `max_consecutive_failures` in a row stops the run cleanly with the last
  good checkpoint. Only plan/dojo mismatches raise, and they do so in the
  constructor, before training starts.
- A round is "best" only when its mean normalized VALIDATION loss over the diet
  dojos scored in both it and the previous best is strictly lower, so a round in which a
  hard dojo failed to evaluate cannot win by omission.
- Regression dojo heads predict z-scored labels, so a head from a
  checkpoint written before labels were z-scored predicts raw label units
  and does not fit a current dojo; start such runs fresh.
- A checkpoint is a weights snapshot; it does not save tracker or RNG
  state, so a run cannot resume mid-way, and there is no automatic
  rollback to the best checkpoint after divergence.
- Not built: gradient accumulation, GradCache, several tasks per step,
  per-dojo step size on the shared encoder, staged partial unfreezing,
  token-aware `cost_of`,
  saving `GradScaler` state for resume, Hugging Face export.

## How to run

From a config file (configs live in `configs/training/`; use the ROCm
venv for a GPU run, see `Notes.md`):

```sh
PYTHONPATH=. python scripts/run_training.py configs/training/gpu_smoke.yaml
PYTHONPATH=. python scripts/run_training.py configs/training/gpu_smoke.yaml \
    --set run_directory=data/runs/smoke_2 --set phases.0.max_rounds=2
# Build and preflight the dojos only; trains and writes nothing
PYTHONPATH=. python scripts/run_training.py configs/training/gpu_smoke.yaml --check
```

The script builds the model and the config's dojos, preflights every dojo
(any failure stops the run before training), then trains. Preflight also
logs each augmentation mod's tally over its one batch (cards changed,
failed) and warns on a mod that changed nothing or failed; that never
stops the run. A config's optional `mods:` section replaces a dojo's
default augmentations (see `configs/training/gwent_contrastive.yaml`).
An optional top-level `default_augmentation: {probability, variants}`
rewrites those rates on every game-default card-field mod, leaving dojos
named in `mods:` alone (`AugmentationRates`, `mods/mod_specs.py`);
dojo names contain ".", so `--set` cannot reach them (nor `loss_weights:`). The run
directory must not already exist; it receives `run_config.yaml` (the
config with overrides applied and dojo patterns expanded to names;
defaults it left out are not written),
`rounds.csv`, `checkpoints.csv`, `samples.csv` (VRAM and feature cache
stats every 10 s while training, `recording/run_sampler.py`), the
checkpoint directories and `run.log`,
the script's full log from its first line (see `src/run_logging.py`;
`--log-file` and `--log-level` adjust it). Batch cost
is one per card, for preflight and training alike (`card_cost`).
`plan.seed` (offset by 1) seeds torch's global RNG before the dojos are
built (their heads, dropout) and, separately, the model's initial weights:
`build_model(spec, seed=plan.seed)` rebuilds a run's starting weights
exactly, which is what an untrained control needs.

### Binder mods

An optional top-level `binder_mods:` section changes every card once,
before any dojo is built, so TRAIN, TEST and VALIDATION all see the
changed cards. Dojo `mods:` still run on top, per draw.

```yaml
binder_mods:
  pipeline:                    # card-field entries, as in mods:; non-empty
    - {kind: shuffle_keys}
  seed: 0                      # optional; the bake's own seed, not the run's
  save_directory: data/cache/binder_mods/shuffled   # optional; "" = don't save
```

- **What a card goes through.** Every card but the game's Unknown sentinel,
  in `nocab_uuid` order with a fixed seed, so even an unbounded mod gives
  the same binder every time. `train_only` is ignored and
  `default_augmentation` never rewrites this pipeline. A baked card is
  cacheable: it is the one text for its uuid for the whole run.
- **Saved bakes.** With `save_directory`, each game is written as
  `<game>.jsonl`, its alias ledger and `<game>.stamp.json` (format
  version, clean binder version, a sha256 of `repr(pipeline)`, seed). The
  stamp is moved into place last and marks the bake complete. A later run
  whose spec matches loads the file without loading the clean binder; a
  different pipeline or seed aborts with `BinderModsMismatchError`. The
  stamp does not cover mod code or a re-ingested clean binder: delete the
  directory after changing either.
- **When it runs.** `run_training.py` checks the save directory is writable
  right after parsing the config. The bake happens lazily inside
  `build_dojos`, on the first dojo of each game, so `--check` is the cheap
  way to bake ahead of an experiment's arms. `warm_feature_cache.py`
  passes the same spec, so it warms the baked texts.
- **Order.** The bake runs before every dojo mod and before label
  extraction, so a binder mod that renames or moves keys (`key_case`,
  `flatten_keys`) stops a dojo's field masks from matching (see the note
  in `../dojos/mods/mod_pipeline.py`).
- **Not covered.** `fit_whitening.py`, `survey_dojo_baselines.py` and
  `run_evaluation.py` take no run config and always use the clean cards.

Directly from code, assuming `model` is a `SingleCardModel`/`MultiCardModel`
and `dojos` is a list of constructed `Dojo`s:

```python
plan = TrainingPlan(phases=(...), holdout=HoldoutSpec(...), held_out_dojos=frozenset(),
                    eval_examples_per_dojo=512, seed=0)
result = Trainer(model, dojos, plan, HardwareLimits(max_batch_cost=256),
                 DirectoryCheckpointer(Path("runs/a")), [LoggingRunListener()]).run()
```
