# Resident training v2: trainer core, StageManager, dojo contract

Plan 2a of the resident rebuild on branch `resident_v2`. Sibling plans:
`resident_metric_dojos.md` (metric dojos and tensor tables) and
`resident_contrastive_dojos.md` (contrastive dojos, built and
retired 2026-12-06). Plan 3
(`holdout_and_scoring.md`) owns held-out game scoring. The prototype
(git tag `prototype/resident-2026-11-30`,
`archive/resident_training_prototype.md`) is reference for requirements,
not code to port.

## Goal

A trainer whose every step is tensors already on the device: no
per-card Python objects, no text, no device value read inside a step. It
trains `ChunkedCardModel` over a diet of **resident dojos**. Each step a
dojo hands the trainer an order (which cards, which mods, how grouped);
the trainer assembles one batch, runs the model once, and hands each
dojo its slice of the embeddings back for its loss. The object trainer
(`src/training/trainer.py`, `scripts/run_training.py`) stays as it is.

## Existing contracts this plan builds on (cited)

- `src/utils/chunk_inputs/` (README):
  `ChunkTables(registry, frozen_stages, games)` with `chunks_of(game) ->
  GameChunks`, `ChunkTables.build(snapshots, encoder, device)`,
  `train_rows_of(card_snapshots, holdout)`; `GameChunks.card_chunks`
  (int32 `[n, C_max]`) and `GameChunks.unknown_row` (the Unknown
  sentinel's card row); `CardAssembler(tables, extra_slots).assemble(game:
  GameId, rows: Tensor int64 [n], mods: Sequence[ChunkMod], generator:
  torch.Generator) -> ChunkBatch`, with an `extra_slots` property, which
  after any mods resets every Unknown-row card's weights to 0;
  `ChunkMod.applied_to(batch, game, tables, generator) -> ChunkBatch`,
  `ChunkMod.draws_randomly` (False: the same output for any generator)
  and `ChunkMod.added_slots` (the most chunks it adds to one card);
  `deck_masks.py` (`DECK_MASKS`, `deck_key_groups_for`); `ChunkModSpec = SpecOf[ChunkMod]`,
  `SpecOf[T].built(context) -> T`, `ChunkModContext.of(tables,
  card_snapshots, holdout, statistics)` (with `lending_rows`),
  `chain_of(specs, context) -> tuple[ChunkMod, ...]`;
  `fit_key_statistics(tables, card_snapshots, holdout, scale_floor) ->
  KeyStatistics`, `statistics_stamp_of(tables, holdout, games)`.
- `src/training/config_parsing/chunk_mod_parsing.py`:
  `parse_chunk_mod_chains(section) -> dict[str, tuple[ChunkModSpec, ...]]`.
- `src/encoder_model/chunked/` (README): `ChunkBatch(vectors float32 [B,
  C, d], weights float32 [B, C], key_ids int32 [B, C])`;
  `FrozenChunkEncoder(text_encoder, enrichment, pooling, fingerprint,
  cache)` (no code builds one from config yet); `KeyStatistics` with
  `stamp.require_fits(...)`; `ChunkedCardModel(..., head, context)`
  with `forward(batch, groups: CardGroups)`; `ContextStageSpec` and
  `context_stage_of(spec, width)`, `NoContext` and `GroupAttention`
  (`context_stages.py`, README); `ChunkedCardModel.encoder`;
  `KeyStatistics.save(path)` / `load(path)`; `key_name_pairs` /
  `key_names_of` (`key_registry.py`).
- `src/training/resident/` (README): `chunked_model_spec.py`
  (`FrozenEncoderSpec(text_encoder: str, whitening_stats,
  compute_precision)`, `KeyNormalizationSpec(statistics, unseen_keys)`,
  `ReaderSpec`, `EmbeddingHeadSpec = LinearHeadSpec |
  ResidualMlpHeadSpec`, `ChunkedModelSpec(chunker, chunker_version,
  frozen, key_normalization, reader, head, context)`,
  `build_frozen_chunk_encoder(spec, device, feature_cache=None)`,
  `build_chunked_model(spec, encoder, registry, statistics, device)`);
  `chunked_checkpoint.py` (`save_chunked_model(directory, model, spec,
  holdout)`, the caller staging the directory;
  `load_chunked_checkpoint(directory, device, feature_cache=None)`).
  The feature cache is a runtime setting beside the spec; the registry
  is recorded in the checkpoint, not the spec.
- `src/training/config_parsing/chunked_model_parsing.py`:
  `parse_chunked_model(section) -> ChunkedModelSpec` and
  `model_config_of(spec)` (the `model:` shape, shared by the run config
  and a checkpoint's `model_spec.yaml`).
- `src/encoder_model/`: `FrozenStageFingerprint.to_json` / `from_json`,
  `TokenWhitening.from_stats_file(path, checkpoint)`,
  `precision_of(value)`.
- `src/encoder_model/feature_cache/frozen_stage_fingerprint.py`:
  `FrozenStageFingerprint` (its `enrichment` is the whitening file's
  sha256, so it names the frozen stages but cannot rebuild them);
  `src/training/feature_cache_assembly.py` (`build_fingerprint`, the
  object path's cache assembly).
- `src/data_refinement/snapshots/` (README): `CardSnapshot`
  (`card_uuids`, `unknown_index`: the game's Unknown sentinel row, whose
  chunk list is empty, so it assembles to an all-zero-weight card;
  `tier_mask(holdout, tiers)`), `DeckSnapshot` (`deck_uuid_bytes`,
  `deck_offsets`, `card_indices`, `card_counts`; built from one deck box).
- `src/schema/holdout.py`: `HoldoutSpec` (`visible_tiers(view)`,
  `deck_split_of`, `to_json`/`from_json`); `src/schema/splits.py`: `Split`.
- `src/dojos/resident/` (README): the dojo contract. `orders.py`:
  `CardSegment(game, rows, chain, grouping, copies=None)` (frozen,
  metadata-checked; `grouping` is `Singletons()` or `Groups(sizes)`; a
  group never spans segments), `CardOrder(segments, examples, task)`
  with `size`, `absent_segment(chunks, count)`, `StepDraws(host,
  device)`, `DojoLoss(value,
  baseline)`, `TaskT`. `resident_dojo.py`: `ResidentFootprint`,
  `ResidentDojo[TaskT]` (`name`, `holdout`, `train_order`,
  `scoring_orders`, `loss`, `head` (one module for life), `reset_head`
  (in place; nothing when headless), `footprint`, `move_to(tier,
  parts: frozenset[DojoPart])`, `example_count`, `card_rows_used`).
  `stage_tier.py`: `StageTier`, `DojoPart`. `head_reset_policy.py`:
  `HeadResetPolicy.resets_now(round_index, newly_saturated)`;
  `NeverReset`, `ResetEveryRounds(every)`, `ResetOnSaturation`.
- `src/training/resident/` (README), the trainer's parts:
  `order_composition.py` (`OrderComposer(assembler).composed(orders:
  Sequence[DojoOrder], generator) -> ComposedBatch(batch, groups,
  layout)`, `DojoOrder(dojo, order)`, `OrderSlice`, `BatchLayout`,
  `chunk_width`); `head_optimizers.py` (`HeadOptimizers`: `register(dojo,
  head | None)`, `optimizer_of`, `renew(dojo, head)`,
  `set_learning_rate`, `move_state_with_head`, `state_multiplier`,
  `state_dict`; fused AdamW, so `found_inf` can skip a step on the
  device); the StageManager, stage 1 (`stage_manager.py`,
  `stage_windows.py`, `stage_units.py`, `staging_spec.py`,
  `staging_policies.py`, `round_validation.py`, README):
  `StageManager(budget_bytes, fixed_bytes, dojos, heads, deck_tables,
  staging)` with `check_phase`, `open_phase`, `record_step(dojo,
  examples)`, `set_candidates`, `training_window`, `sweep_windows`,
  `enter` (keeps what fits, else benches before loading), `planned_bytes`,
  `resident_bytes`, `tiers()`; `TrainingWindow(trained, scored)`,
  `ValidationWindow(validated)`; `UnitCatalog` over `StageUnit =
  DojoUnit(dojo, part) | DeckTableUnit(source)`; `StagingPolicy.
  next_window(StagingView)` with `FixedWindow` and
  `ExhaustionRotation(spec)`; `StagingSpec(policy, SweepSpec(every_rounds,
  examples_per_dojo))` (the `staging:` section); `RoundValidation`
  (resident validation, sweeps); the trainer's round end (sweeps choose
  the best; idle losses only reactivate);
  `SaturationTracker.record_round(losses, idle)`.
- `src/training/diet/diet_member.py`: `DietMember` (`name`,
  `example_count`) and `MemberT`; the diet samplers, round schedule and
  share plan are typed on it.
- Object trainer values reused unchanged: `TrainingPlan` (phases,
  holdout, `held_out_dojos`, `eval_examples_per_dojo`, seed, faults,
  optional loss weighting; `src/training/plan.py`), `Phase`,
  `SaturationSpec`, `FaultPolicy` (its limits; their resident semantics
  are in `src/training/resident/README.md`), the `DietRule` variants and `LearningRateSchedule`
  (`learning_rate_schedule.py`); `LossWeighting`'s values (`weights`,
  `baseline_floor`; its `scale_for` is typed on the object `Dojo` and is
  not called); `SaturationTracker` (`src/training/diet/`, keyed by dojo
  name); `SplitLoss`, `RoundReport`, `TrainingResult`, `CheckpointRecord`
  and the `Checkpointer` protocol's shape (`src/training/recording/`);
  `RunListener`.
- Step 2b (READMEs of `src/training/resident/`, `src/dojos/resident/`,
  `src/training/`, `src/training/recording/`):
  `src/dojos/resident/dojo_building.py` (`DojoBuildContext(tables,
  card_snapshots, extra_slots, regression_loss, holdout, mod_context,
  chains, deck_tables, covered_rows=None, ..., shared_suites)` with
  `dojo_chains(dojo, games, task, augmentation, takes_shared)`;
  `ResidentDojoSpec` with `name`, `games`, `derived`, `augmentation`,
  `takes_shared_augmentations`, `head_reset`, `built(context)`);
  `ResidentDojo.chains() -> DojoChains` (`chain_sources.py`) and
  `deck_sources()`;
  `src/training/resident/`:
  `resident_run_config.py` (`parse_resident_run_config(document,
  kinds) -> ResidentRunConfig(run: RunSettings, plan, model,
  feature_cache, regression_loss, chunk_mods, dojos)`), `dojo_catalog.py`
  (`RESIDENT_DOJO_KINDS`, empty), `run_assembly.py`
  (`open_run_tables(config, shelf) -> RunTables`,
  `assemble_resident_run(config, shelf) -> AssembledRun(parts,
  tables)`, `fixed_bytes_of`), `resident_trainer.py`
  (`ResidentTrainer(plan, TrainerParts(model, dojos, composer, stage,
  heads, head_resets), TrainerSettings(budget, log_every, sweep), checkpointer,
  listeners).run()`), `resident_step.py` (`TrainingStep`,
  `StepOptimizers`; `take` returns the order's examples), `order_composition.py`'s `require_fills` and
  `OrderRunner(model, composer, budget).loss_of(dojo, order, generator)`, `step_ledger.py`, `scoring.py` (`scoring_draws`,
  `SplitScorer`), `resident_records.py` (`ResidentRoundRecord(phase,
  round_index, windows, sweep, tiers, vram_peak_bytes)`,
  `ResidentRunListener`), `resident_checkpointer.py`
  (`DirectoryResidentCheckpointer(run_directory, spec)`);
  `src/training/config_parsing/` (`plan_parsing.py`: the shared
  `parse_phase`, `parse_holdout`, `parse_loss_weighting`,
  `parse_regression_loss`, `parse_device`; `config_document.py`;
  `resident_dojo_parsing.py`: `DojoEntry`, `DojoSpecParser`,
  `parse_dojo_specs`, `parse_head_reset`; `model_parsing.py`'s
  `parse_pooled_feature_cache`); `src/training/run_directory.py`,
  `src/training/whitening_check.py`,
  `src/training/recording/checkpoint_directories.py` and
  `run_summary.py`, `reports.py`'s `is_new_best` (both trainers);
  `loss_weighting.py`'s `baseline_floor_of`; `FrozenChunkEncoder.stage_bytes`;
  `scripts/fit_key_statistics.py`, `scripts/run_resident_training.py`.
- Step 5a (`src/dojos/tensor_tables/README.md`): `deck_box_catalog.py`
  (`MAIN_BOX`, `deck_box_path(game, box)`); `DeckSourceId(game, box)`
  with `main(game)`, `label()`; `DeckTable` (`offsets`, `card_rows`,
  `visible_counts(split)` on its current tier: each deck's entries are
  tier-ordered, so split S sees a prefix; `split_decks`, `host_offsets`,
  `host_visible_counts`, `nbytes()`, `move_to(tier)`); `DeckTables(shelf,
  card_snapshots, holdout, device)` with `table_of(source)` and
  `built()`; assembly builds the registry before the dojos and hands
  `built()` to the StageManager.

## Components

Code lives in `src/training/resident/` (trainer core, order composition,
StageManager, optimizers, checkpoints, dojo catalog, run assembly) and
`src/training/config_parsing/`. The dojo contract and the shared deck
tables live with the dojos, in `src/dojos/resident/` and
`src/dojos/tensor_tables/`.

### 1. What the dojo families add to the built trainer (step 5b on)

The trainer, run config, assembly and the shared deck tables are built
(cited; `src/dojos/tensor_tables/README.md`), and so are the table
store (`DojoBuildContext.table_store`) and `CardRowIndex`. The context's
`tensorizer` (and assembly's `CardRowIndex` and `Tensorizer` build)
come with the metric dojos. Still to come:

- Each later family's own refusals at build time (e.g. a `same_game`
  borrow on a game with no TRAIN-tier cards,
  `ChunkModContext.lending_rows`). The contrastive dojos' are built
  (`src/dojos/resident/contrastive/README.md`).

Plan 3's held-out game scoring joins the trainer's sweeps
(`RoundValidation`, `src/training/resident/README.md`), beside their
VALIDATION scoring.

## Contract manifest

```python
# src/dojos/resident/dojo_building.py (the metric slice adds these)

@dataclass(frozen=True, eq=False)
class DojoBuildContext:
    ...                                              # built fields (cited)
    tensorizer: Tensorizer                           # metric slice; built once
```

## Dependency direction

```
data_refinement, schema   offline stamped files; shared vocabulary (incl. the deck box catalog)
teacher                   a refinement product: neighbour lists from deck boxes
encoder_model             the model and its input types
utils/chunk_inputs        X on the device, CardAssembler, chunk mods, key statistics fit
dojos                     resident dojos (orders, chains, tensor tables, losses, heads)
training                  trainer, StageManager, run config (incl. chunk_mods: parsing), scripts
```

Each layer imports only layers above it. `src/utils/chunk_inputs/` is
used by both the dojos and the trainer, so it sits below both (its
README states the rule: `data_refinement`, `encoder_model` and `schema`
never import it); `config_parsing/chunk_mod_parsing.py` stays in
`training`.

## Status and build order

Built steps 1 to 5b, the acceptance smoke test and group attention:
their contracts are cited above and described in the containers'
READMEs. The acceptance run (2026-12-05,
`configs/resident_v2/parity_decks_only.yaml`) left two follow-ups: self
pairs with a chunk `dim` on the whole-card chunker are trivial (real
self pairs need the field chunker and masks), and a step takes 6 ms
against the prototype's 2.8 ms (a throughput item). Embedding quality
waits for plan 3.

StageManager stage 1 is built (2026-12-06). Build order from here:

1. Metric dojos (`resident_metric_dojos.md`), their tables gatherable by
   example id (stage 2's requirement).
2. The remaining contrastive dojos and the group styles: built
   2026-12-06 (`src/dojos/resident/contrastive/README.md`).
3. StageManager stage 2: built 2026-12-08 (slices, slice-aware
   rotation, VALIDATION slices in sweeps, side-stream staging ahead;
   `src/training/resident/README.md`).

## Open questions

- **Diet shares across windows.** Within a window the diet sampler
  renormalizes over the resident dojos; across windows
  `ExhaustionRotation` gives each dojo `passes` x its TRAIN examples, an
  example-proportional diet whatever the phase's diet rule says. Its
  queue also stops at a dojo that does not fit yet, under-filling the
  window until it does. Decide
  whether the rotation should follow the diet rule's shares (e.g. enter
  the dojo furthest behind its share) once a run depends on it.
- **Validation windows chosen by a policy** (a resident dojo trading
  its TRAIN slice for its VALIDATION data) instead of the sweep's
  first-fit packing; open until a run needs it.
- **Shared deck tables under slicing**: 2a keeps the shared table whole
  and slices each dojo's usable deck ids; slicing the table itself (MTG's
  is 728 MiB) is open if it stops fitting.
- **Plan 3's selection metric** may replace the sweep's mean normalized
  VALIDATION loss as the best-checkpoint rule; sweeps then stay as
  monitoring.
- Whether token whitening should be refit on chunk texts instead of
  whole cards. An experiment, not a build blocker.
- Subfields (chunks below a card's top-level fields): a later chunker
  behind the same `Chunker` interface; it would also give metric dojos
  their nested masks back (`resident_metric_dojos.md`).

## V2 (not in this plan; keep the v1 contract from blocking it)

- Card routing to several dojos: v1 gives each dojo's order a
  contiguous slice of the batch, so dojos never share cards. V2 routes
  one embedded card to several dojos after the forward pass: single-card
  dojos working on a card embedded inside a group (which still goes to
  its group's dojo), one group serving several contrastive dojos
  (several anchors, negatives drawn from other cards in the batch).
  Needs each dojo to declare what it tolerates (an exact task mask,
  random mods, random co-group context), and possibly a trainer pass
  that dedups the cards dojos ask for (watch its CPU cost).
- Several dojos per step (`OrderComposer` accepts it; the scheduler
  splitting the budget among orders is the missing piece).
- A grouped live path (`ChunkedCardModel.embed_groups`), added when
  plan 3 or evaluation needs it; `embed(cards)` stays the isolated view.
- Packed variable-length group attention, if B grows far past 1,024
  (today one `[B, B]` bias; the score matrix kept for backward is about
  16 MB per layer at 4 heads in fp32).
- X larger than VRAM: X becomes a StageManager unit, its rows remapped
  for the dojos' tables. Until then all of X is always resident.
- **Chunk resolution (research, needs architecture testing).** v1 masks
  top-level fields only (the field chunker keeps a nested value as one
  chunk), so dojos that predict a nested field (Pokemon attack costs,
  Spire Codex upgrade costs, FaB `back_face.name` deck mask) mask the
  whole top-level field: harder, an accepted trade for step time. The
  open question is whether finer chunks help at all. Known: `key:value`
  embedded together beat key and value apart, and field chunks beat V
  variants per card on wall time. Leaf chunks give precise masks and
  finer random edits, maybe better transfer; they cost chunks per card
  (step time) and split text BERT now correlates (an attack's cost,
  damage and text), which the model must re-link. Leading idea
  (discussed 2026-12-15, not decided): **variable resolution per field**
  - X holds field chunks and, for nested fields only, their leaf chunks
  (concrete path + value in the text, e.g. `"attacks[1].cost":[...]`;
  key id the wildcard path `attacks[*].cost`; dicts and lists of dicts
  recurse, scalars and scalar lists are leaves); an `ExpandFields`
  ChunkMod swaps a field chunk for its leaves in free slots (rate or
  fixed-key selection), so resolution is a chain knob and rate 0 is v1
  exactly. Masked-field chains: expand, mask the leaf key, absent-fill.
  Also enables a field-vs-expanded self pair. Needed alongside: a
  chunk reader with self-attention among a card's chunks (SAB/ISAB
  before PMA; today's PMA never lets chunks see each other, which would
  bias any test against leaves), and fixing the one-chunk-per-key
  assumption (`AbsentKeyFill`, key statistics). Alternative: a whole-batch
  field/leaf switch (simpler, no mixing). Path: measure chunks per card
  under leaf splitting (data read; after D: is free), then an architect
  plan, then a principal_investigator experiment (field+PMA control,
  expansion rates, with and without the self-attention reader).
