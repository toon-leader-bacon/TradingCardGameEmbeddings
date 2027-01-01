# resident

The resident trainer: training the chunked card model
(`../../encoder_model/chunked/`) with every card's chunk vectors (X)
resident on the device, over dojos that keep the contract in
`../../dojos/resident/`. Here: the model's settings, builders and
checkpoint files; the run config, the dojo catalog and run assembly; and
the trainer, from step planning and the StageManager to the step and
round loop.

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
    reader, head, context, canonical_depth=FIELD_DEPTH)`: the model's
    identity. `canonical_depth` is the base depth the canonical readers
    read cards at (the live `embed`, round scoring, the final check, the
    evaluation module); any base depth (-1, all leaves, included), but
    depth 0 under the field chunker is refused. The feature cache is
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
  holdout, trained_games)` writes `encoder.pt` (the model's state),
  `model_spec.yaml` (the spec, its stats paths naming the copies),
  `frozen_stages.json` (the encoder's fingerprint, text encoder revision
  included), `key_registry.json`, `holdout.json` (readable by the object
  path's `load_checkpoint_holdout`), `trained_games.json` (the games its
  diets trained so far; `load_trained_games`) and copies of the
  whitening and key statistics files. The caller stages and renames the
  directory.
  `load_chunked_checkpoint(directory, device, feature_cache=None)`
  rebuilds the model in eval mode and refuses frozen stages that now
  build differently (e.g. a text encoder the Hub serves at another
  revision), another chunker version, and normalization buffers that
  differ from the copied statistics file (which is authoritative).
  `load_untrained_chunked_model(directory, device, feature_cache, seed)`
  rebuilds the same model (frozen stages, registry, key normalization)
  with fresh trainable weights under `seed`, in a forked RNG, without
  reading `encoder.pt`: the final check's untrained control.

- `canonical_reading.py`: `CanonicalCardReader(tables, chunk_snapshots,
  depth, embed_rows)`, card rows read through the step planner
  (`../../utils/step_planning/`) at one base depth (any, -1 included)
  with no mods: forest shapes at the depth, one empty chain, one
  pageable bay of `embed_rows` cards as wide as the widest card there.
  `embedded(model, game, rows)` plans the rows block by block
  (`FixedCardsCursor`), copies each into a `DeviceStep` allocated for the
  call and assembles it on the device (`PlannedAssembler`) and embeds it, keeping each block's kept rows, in
  row order (repeats allowed); refuses no row or `embed_rows < 1`. Each
  model call sees the bay's `embed_rows` rows, padding rows included
  (absent, their own groups). How round scoring and the final check read
  their cards; equal to the assembled cards' embeddings at every base
  depth (0, 1, 2, 3 and all leaves tested). `BatchEmbedder`: what it runs blocks through, one float row per
  card (the model, or a final check control).
- `head_optimizers.py`: `HeadOptimizers`, one fused AdamW per dojo head
  by dojo name (fused, so a non-finite step can be skipped on the device
  through the optimizer's `found_inf`). `register(dojo, head | None)` at
  assembly, `optimizer_of`, `renew(dojo, head)` after a head reset (the
  moments do not carry over), `set_learning_rate` (every head, and heads
  registered later), `move_state_with_head(dojo)` (the optimizer state
  onto its parameters' devices after a move), `state_multiplier()` (2)
  and `state_dict()` (headed dojos only).
- `stage_windows.py`: the two kinds of window, spans of steps in which
  no unit moves. `TrainingWindow(trained, scored)`: the diet dojos with
  TRAIN tables, VALIDATION subset and head, the held-out dojos with
  VALIDATION subset and head; refused when nothing is trained or a dojo
  is in both. `ValidationWindow(validated)`: VALIDATION tables and heads
  only; refused when empty. A training window may name `train_slices`,
  a validation window `validation_slices` (`DojoSlice(dojo,
  example_slice)`: a dojo's TRAIN, or VALIDATION, tables as an
  `ExampleSlice`, at most one each; `slice_of(dojo)`). `StageWindow` is
  either. Their examples never share a batch (training
  runs in train mode, with dropout).
- `stage_units.py`: the units. `DojoUnit(dojo, DojoPart)`, each dojo's
  TRAIN tables, VALIDATION tables and head (parameters x 4 bytes x
  (parameter, gradient and optimizer state); headless dojos have none),
  sized from `footprint()`; TEST tables are no unit (the trainer never
  scores TEST, so they stay pinned). `DeckTableUnit(source)`, each
  shared deck table (`DeckTable.nbytes()`), resident whenever a dojo of
  the window reads it, counted once however many do. `UnitCatalog(dojos,
  heads, deck_tables, validation_subset)` holds their sizes and each
  dojo's TRAIN and VALIDATION counts (`train_examples()`,
  `example_count(dojo, part)`); `units_of(window)` and
  `bytes_of(units)`. A sliced table part is a `SlicedUnit(dojo, part,
  example_slice)`, sized by the dojo's `slice_bytes` (a slice of every
  example is the whole unit). Beside training, every dojo's VALIDATION
  tables are its fixed scoring subset (`validation_subset_of(dojo)`: the
  first `validation_subset` examples of its VALIDATION order; None when
  that is all of them). Every unit has a `place()`: a sliced unit's is
  its dojo's whole part, so two slices of one part share it.
  It refuses a `validation_subset` below 1, a dojo not registered with
  the head optimizers, a footprint whose head disagrees with the
  registration, a dojo reading a deck table not in `deck_tables`, and a
  table no dojo reports reading.
- `staging_spec.py`: the `staging:` section's specs.
  `StagingPolicySpec = FixedWindowSpec() | ExhaustionRotationSpec(passes
  > 0, min_slice_examples >= 1 = 1024, fill_with_slices = False)`;
  `SweepSpec(every_rounds >= 1, examples_per_dojo >= 1 | None)` (None:
  the whole VALIDATION tables); `StagingSpec(policy, sweep, stage_ahead
  = True)`.
- `staging_policies.py`: which training window a phase trains in
  (Strategy). `StagingPolicy.next_window(view) -> TrainingWindow | None`
  (None: keep the current) and `lone_window(view, dojo)` (the smallest
  window it would train a dojo in, what assembly checks), over a
  host-only `StagingView` (budget,
  current window, the phase's diet and candidates in phase order,
  held-out dojos, each diet dojo's TRAIN examples drawn this phase and
  its TRAIN example count, `planned_bytes`), so consulting it every step
  reads nothing from the device. `FixedWindow`: every diet and held-out
  dojo in one window for the whole phase, refused when it does not fit;
  a saturated dojo stays resident. `ExhaustionRotation(spec)`: candidates
  enter from a queue (phase order at the start) beside the held-out
  dojos until the next would not fit; a trained dojo is exhausted once it
  has drawn `passes` x its TRAIN examples since it entered (with
  replacement: passes' worth, not a cover). When one is exhausted or the
  candidates change, the window keeps its unexhausted candidates, the
  others rejoin the queue's end, and the queue's front fills in; a dojo
  re-picked restarts its count. A dojo that does not fit whole enters
  as a slice when it would train alone (or any dojo, with
  `fill_with_slices`): the longest slice of its fixed TRAIN order that
  fits, from its cursor (where its last slice stopped, wrapping; kept
  across its entries in the phase), at least `min_slice_examples` or the
  rest of the order, never every example. A slice is spent after
  `passes` x its examples; the dojo's next slice replaces it in place.
  Slice bytes depend on the examples (ragged tables), so a later slice
  can be heavier than the first: a dojo training alone then takes a
  shorter slice than the minimum, with a warning.
  `upcoming_window(view)`: the window the policy expects next, a guess
  to stage ahead (no bookkeeping, no log line; may raise ValueError).
  `FixedWindow`: None. `ExhaustionRotation`: what a silent copy of it
  chooses once the trained dojo nearest its change (exhaustion or a
  spent slice) has drawn the rest, ignoring the diet's shares.
  `staging_policy_of(spec)`: a fresh policy.
- `transfer_stream.py`: where the StageManager's copies run (Strategy).
  `TransferStream.copying(kind, planned_bytes)` is a context timed as
  one batch (`TransferKind.BOUNDARY` or `AHEAD`); `timings()` drains
  them as `TransferTiming(kind, planned_bytes, seconds,
  stall_seconds)`. `SideStream(device)`: a side CUDA (HIP) stream that
  first waits for the compute stream's queued work (so a block a
  dropped table frees is not reused while still read); a BOUNDARY
  batch makes the compute stream wait for it on exit, even when a move
  raises, and its stall (that wait) is timed with compute-stream
  events. An AHEAD batch only copies host to device and is covered by
  the next BOUNDARY's wait. Events are read only when drained.
  `InlineStream`: CPU runs, host clock, no stall.
  `transfer_stream_for(device)`.
- `stage_manager.py`: `StageManager(budget_bytes, fixed_bytes, dojos,
  heads, deck_tables, staging, validation_subset, *, stream=None,
  stage_ahead=False)` keeps the device within a VRAM budget
  (`validation_subset`: the plan's `eval_examples_per_dojo`; `stream`:
  a TransferStream, InlineStream when None; assembly passes the run's
  stream and `staging.stage_ahead`).
  Always resident and not units: X, the model, the encoder optimizer and
  an activation reserve (`fixed_bytes`, also a property; refused at
  construction if over budget); every other byte is a unit
  (`UnitCatalog`).
  `check_phase(phase, held_out)` (at assembly) refuses a diet dojo whose
  policy `lone_window` (alone beside the held-out dojos, as the
  policy's shortest slice) does not fit (so every dojo's scoring subset
  also fits alone) and a first window the policy refuses
  (`FixedWindow`: the whole phase). `open_phase` builds the phase's
  fresh policy and enters its first window; `record_steps(examples)`
  (dojo -> examples kept; every count checked before any is counted,
  the policy consulted once; `record_step(dojo, examples)` is one
  dojo's) after every step and `set_candidates(candidates)` at round
  end (the diet dojos neither SATURATED nor quarantined) consult it and
  return the new window it decided, not yet entered, or None;
  `enter_training(window)` enters that decision (moves its units, makes
  it the window in force, stages the upcoming one). Deciding and
  entering are apart so the step planner's runway can be quiesced in
  between; the policy is not consulted again while a decision waits
  (its own bookkeeping already counts it entered), and only the decided
  window may be entered. `training_window` is
  the window in force (kept only here). `validation_subset_of(dojo)`.
  `sweep_windows(ranges)` covers each dojo's ranges of its VALIDATION
  order: each range cut, in order, into the longest slices that fit
  alone (`slice_lengths.longest_fitting_length`, shared with
  `ExhaustionRotation`), the cuts packed first-fit (greedy), in config
  order, into validation windows that fit, at most one cut per dojo
  each (a cut of every example is whole); not entered; one example that
  does not fit alone is refused. `enter(window)` loads the
  window's missing units, keeping units outside it when everything fits;
  otherwise it benches every unit outside it, across all dojos, before
  loading any. A table part resident as another slice than the window's
  (a TRAIN slice, the VALIDATION subset, a sweep's cut) is dropped
  before anything loads (the pinned copy stays; so do the dojo's other
  parts), so the device never holds two slices of one part. A moved
  head's optimizer state follows it; the resident
  set follows each completed move, so `tiers()` (keyed by place: a
  sliced unit shows as its whole unit; the round's windows name
  the slice) stays true after a failed one. Each `enter` is one
  BOUNDARY batch, joined even when nothing loads (which also covers
  every copy staged ahead before it). `stage_ahead(window)` (a no-op
  unless `stage_ahead`) copies the window's units whose places are not
  resident and that fit one by one beside everything resident (dojos in
  config order, then deck tables) as an AHEAD batch, loading only:
  another slice of a resident part waits for its boundary, so most of
  the gain is whole dojos and deck tables. After `open_phase` and each
  window change it stages the policy's `upcoming_window` (a guess that
  raises stages nothing). A wrong guess costs only the copy: staged
  units are resident like any other. `transfers()` drains the stream's
  timings. `planned_bytes(window)` (the
  fixed part and the window's units: what the budget is checked
  against), `resident_bytes()` (the fixed part and every unit on the
  device), `budget_bytes`.
- `round_validation.py`: `RoundValidation(model, dojos, stage, scorer,
  ValidationSettings(seed, sweep))`, VALIDATION at round end (eval
  mode, no gradients; a dojo whose scoring raises is logged and left
  out). Every pass scores a slice of a dojo's fixed VALIDATION order
  (its resident examples), as many examples as the slice holds, with
  its fixed `scoring_draws`. `resident_losses(phase, window)`: every
  dojo of the window on its fixed subset (the StageManager's).
  `sweep_due(round_index)`: every `every_rounds` rounds from the
  phase's first. `swept_losses(phase, dojos, resident) ->
  SweepLosses(swept, subset)`: each dojo's subset, then the rest of the
  sweep's cap, as ranges through the StageManager's `sweep_windows`;
  each cut scored once and the cuts' `LossSums` added (each window
  stages the next ahead, the training window after the last): the swept loss
  over the cap, and for a dojo `resident` lacks the subset loss (the
  subset is one cut, as `check_phase` makes it fit alone, so it is
  scored exactly as the resident validation scores it); then the
  training window is entered again. Cuts depend on the budget, so swept
  losses compare within a run.

- `game_scoring.py`: one game -> what the device scorer
  (`../../evaluation/device_scoring/`) scores it on at a split
  (VALIDATION per round; TEST in the final check; a held-out game only
  on its own tier's split, `HoldoutSpec.scored_splits`, else refused).
  `LabelSource(game, grouping, parquets)` (a metric parquet's
  `nocab_uuid -> label`); `GameDecks(snapshot, split_index)` (the main
  deck snapshot and its split index, refused when the index is another
  snapshot's); `scoring_set_of(cards, holdout, decks, labels, spec,
  split=VALIDATION) -> GameScoringSet` over the card snapshot's rows
  (the row space of X): the negative pool and population are the rows
  the split sees (at VALIDATION the TRAIN and VALIDATION tiers, so a
  TEST-tier card is never scored per round; at TEST every tier; never
  the sentinel), `train_tier` the TRAIN-tier rows, `played` the rows of
  some TRAIN-split deck, and up to `spec.count` of the split's decks
  with their visible members. A held-out game is scored whole on its
  tier's split (every deck of that split, nothing TRAIN-tier or played). `label_column_of`
  codes each row's label in sorted order (-1: none).
- `round_scoring.py`: plug-in scorers of the model as a whole, run on
  swept rounds. `RoundScorer` (Strategy) declares `scalar_names` (every
  name it may give), `device_bytes` (held between rounds) and
  `working_bytes(width)` (an estimate from shapes of the most it holds
  beyond them while scoring), and gives `scalars(model)`.
  `RoundScoring(scorers)` refuses two scorers declaring one name, and
  `scores(model)` runs them in eval mode under `no_grad` (the mode
  restored after); a scorer that raises is logged and left out of the
  round; `working_bytes` is the largest scorer's (they run one after
  another). `GameEmbeddingScorer(reader, sets)` (a `CanonicalCardReader`
  at the model's canonical depth, `embed_rows` the run's step budget)
  reads each set's `scored_rows` on the host once and embeds only those
  rows through the reader (each card alone, unmodified), so a game
  scored on VALIDATION never embeds its TEST-tier rows. They are written into a zero table over the
  game's rows (`score_game` reads no other row) and scored with
  `score_game`, naming `<game>.<scalar>` and `mean.<scalar>` (macro
  means over the games that give it); `game_scores(model)` gives each
  set's `GameScores` (per-deck AUCs included), which `scalars` names and
  the final check writes out. Its `working_bytes` is the largest game's
  peak over embedding (two `[s, D]` for `s` scored rows), the table, and
  scoring (`score_game_work_bytes`). It accepts any `BatchEmbedder`
  (`canonical_reading.py`), not only the model. It declares only what each set can
  give (`scalar_names_of`: deck AUC with decks and in the views its rows
  fill, its own groupings' labels) and refuses a set over another card
  snapshot, row count or device than its game's X, or a set with no
  scored row.
- `novelty_scoring.py`: `OptionNoveltyScorer(baselines)`, a
  `RoundScorer` giving each option-pick metric dojo's VALIDATION novelty
  baseline (`../../dojos/resident/metric/option_novelty.py`) as
  `novelty.<dojo>.<loss|accuracy|share>`, fixed values computed once,
  so every swept round's scores hold them beside the dojo losses (never
  selectable; with share 1 the loss matches the dojo's swept loss in
  expectation, exactly when the sweep scores the whole split). `option_novelty_scorer_of(dojos, card_snapshots,
  holdout)`: None when no metric dojo has a baseline.
- `final_check.py`: the offline final check, TEST scored once per
  entry (`scripts/score_encoders.py`; YAML parsed by
  `../config_parsing/final_check_parsing.py`). An entry is a checkpoint
  as trained or a control built from one (`final_encoders.py`).
  `run_final_check(config, shelf, root)`: entries must share one
  holdout; every game must have a TEST split (a VALIDATION-tier held-out
  game is refused) and, for a trained entry, be one it trained or a
  TEST-tier held-out game. The games' TEST scoring sets are built once;
  each entry scores over its checkpoint's own X
  (`ChunkTables.build_for_model`: its registry, so a game it never saw
  has `NO_KEY` keys) through `GameEmbeddingScorer.game_scores`, with a
  `CanonicalCardReader` over that X and the snapshots it is built from
  (`embed_rows` from the config; the bay as wide as the widest card). Each
  entry rebuilds its frozen stages, so two or more pending entries
  without a feature cache disk tier log a warning (each re-encodes every
  chunk text). Output `<root>/<name>/`: `settings.json` (holdout, sorted
  games, deck sample, bootstrap draws, labels, each game's card and deck
  snapshot stamps; other settings are refused), `per_deck.csv`
  (`checkpoint, game, view, deck_uuid, auc`, for paired comparisons) and
  then `scores.csv` (`checkpoint, directory, kind, scalar, value, lo95,
  hi95`: each game's deck AUC rows carry a 95% bootstrap interval over
  its decks, one generator per game seeded by the deck seed and the
  game; the script adds one `run_<time>.log` per invocation).
  `scores.csv` is the commit: a scored label is skipped, a label reused
  for another directory or kind refused, and an older `scores.csv`
  header refused. Its parts live beside it: `final_check_config.py`
  (`FinalCheckpoint(label, directory, kind)`, `FinalCheckConfig`),
  `final_check_scores.py` (`HostGameScores`, an entry's game scores on
  the host; `CheckpointScores.scalars()` and `.intervals(draws, seed)`)
  and `final_check_output.py` (`FinalCheckOutput`: the settings check,
  `pending`, `append`).
- `final_encoders.py`: what a final check entry scores.
  `FinalEncoderKind` (Strategy) `loaded(directory, device, cache) ->
  FinalEncoder(model, embedder)`: `TrainedCheckpoint` (the checkpoint),
  `UntrainedControl(seed)` (`load_untrained_chunked_model`: what training
  adds) and `FrozenMeanControl` (`FrozenMeanEmbedder`: each card's
  frozen chunk vectors averaged by their weights; the text encoder
  alone). `model` builds X, so a control scores over its checkpoint's X;
  only `TrainedCheckpoint` is checked against `trained_games.json`.
- `score_listener.py`: `RoundScoresCsvListener(path)`, a
  `ResidentRunListener` appending each swept round's scores to a CSV
  (`phase, round_index, scalar, value`; a run's `scores.csv`).
- `checkpoint_selection.py`: which swept round becomes a phase's best
  (Strategy over `SelectionEntry(report, scores)`). `DietLossSelection`
  (`diet_loss`, the default): `is_new_best` over the diet dojos.
  `ScalarSelection(SelectionScalar)`: a selectable round scalar (deck
  AUC in any view, a grouping's nearest centroid, effective rank),
  higher is better; a round without a finite value of it is never the
  best. `selection_of(name, groupings)` parses a config name once,
  checking a game's label scalar against that game's own groupings.
- `resident_run_config.py`: `parse_resident_run_config(document,
  kinds=RESIDENT_DOJO_KINDS)` -> `ResidentRunConfig(run, plan, model,
  feature_cache, regression_loss, chunk_mods, dojos, staging, teachers,
  scoring, shared_augmentations, step, metric_heads)`, parsed strictly
  (unknown and unread keys raise, naming their location). `RunSettings`
  is the `run:` section. The plan (phases, holdout, held-out dojos,
  seed, eval cap, faults, loss weighting) is the object trainer's
  `TrainingPlan`, read by the same shared parsers; a phase without
  `dojos:` trains every dojo not held out. `staging:` is resident-only
  (`../config_parsing/staging_parsing.py`, defaults when absent), and so
is `scoring:` (`../config_parsing/scoring_parsing.py`: `ScoringConfig(
games, decks, labels, selection)`, None when absent), and so is
  `shared_augmentations:` (`../config_parsing/shared_augmentation_parsing.py`:
  which `chunk_mods:` chain is the every-card suite and each game's
  suite, `none` for no suite; a game not listed keeps its built-in
  suite, `../../utils/chunk_mods/shared_suites.py`). The config alone
  refuses a phase or `held_out_dojos` name that is no dojo, an
  augmentation or shared suite chain not in `chunk_mods:`, a same-game
  borrow in a chain a held-out game's segments run (its dojo's
  augmentation, or a shared suite the dojo takes: a held-out game has
  no TRAIN rows to lend), a `teachers:` entry
  building a held-out game or keeping cards a view's split cannot see
  (`require_teacher_views_fit`), and a teacher neighbour dojo naming a
  teacher that is not configured or builds no teacher of its game, and a
  scored game outside the default set (a TEST-tier held-out game; a game
  no dojo trains that is not a VALIDATION-tier held-out game, since a
  training game in X is lent from by mods and fitted on by statistics),
  a label grouping twice for one game, or a selection no scored game can
  give. See the example below.
- `dojo_catalog.py`: `RESIDENT_DOJO_KINDS`, each dojo kind's parser
  (`DojoSpecParser`, `../config_parsing/resident_dojo_parsing.py`): an
  entry's own keys and its shared ones (`DojoEntry(name, augmentation,
  head_reset, takes_shared_augmentations)`) -> its `ResidentDojoSpec`: `decks.single_card`,
  `self_pairs.single_card`, `teacher_neighbours.single_card` and
  `misfits.single_card` (`../../dojos/resident/contrastive/README.md`).
- `run_teachers.py`: `RunTeachers(shelf, holdout, views)`, the run's
  named teachers (the config's `teachers:` section), satisfying the
  dojos' `TeacherShelf`: `teachers_of(name, game)` refuses an unknown
  name or a game the teacher does not build, then loads or builds each
  view's teacher (`../teacher_assembly.py`'s `teachers_for`, over the
  game's main deck box) once per (name, game).
- `run_assembly.py`: a parsed config -> the trainer's parts, once, on
  the host. `open_run_tables(config, shelf)` refuses whitening stats
  fitted for another run, opens the card and chunk snapshots of every
  game the dojos read or `scoring:` scores, builds the frozen encoder and X (`RunTables`;
  shared with `scripts/fit_key_statistics.py`).
  `assemble_resident_run(config, shelf)` then loads the key statistics
  (`ChunkModContext.of` checks them against the run), seeds torch from
  the plan and builds the model, builds the run's shared suites once
  (`shared_suite_building.py`: `shared_suites_of(config, chunk_mods,
  context)`, none for a whole-card run, logged), builds the dojos (those not derived
  first, then the derived ones with the rows the others cover) against
  one `DeckTables` registry, so each deck table is built once on its
  first request (and with `RunTeachers` when the config names teachers), refuses
  a built dojo not named as its spec or built under another holdout, builds the
  dojos' planning parts (`planning_parts_of(dojos, run_tables, limits,
  policy)`: the chain table `run_chains.py`, the host forms and vector
  mod table, the forest shapes at the table's base depths, a
  `StepPlanner` under `StepLimits(run.step_budget, run.slot_budget)` and
  `run.slot_policy`, and a `PlannedAssembler`; every step has one shape.
  A run with no dojo is refused, and so is a dojo whose smallest step
  (`min_examples x max_rows_per_example` rows) passes `B_max`, or whose
  rows at its chains' widest card (`StepPlanner.widest_card`) pass the
  slots whole examples are sure of (`example_slots`, `(1 -
  expansion_reserve) x P_max`), naming the dojo and the knobs), builds the
  round scorers (with `scoring:`, each scored game's set from its main
  deck box, when it has one, and label parquets, moved to the device
  once; and the option novelty baselines whenever a metric dojo picks
  among options), registers
  every head,
  sizes the fixed part (`fixed_bytes_of`: X, the model with a gradient
  and two AdamW states per parameter, the frozen stages when on the
  device, the scorers' device bytes, `DEVICE_STEP_SETS` device step
  sets (the step copies' `SIDE_COPY_SETS` and scoring's one), the
  activation reserve; round
  scoring's `working_bytes` must fit the reserve, since scoring runs after
  a round's activations are freed: the larger of the two, never their
  sum), builds the StageManager over the
  dojos, `DeckTables.built()` and the staging policy, and runs its
  `check_phase` on every phase, and on CUDA runs the VRAM probe
  (`vram_probe.py`; its reading is `AssembledRun.vram_probe`, None off
  CUDA). Everything that can be refused is refused here, before a run
  directory exists.
- `vram_probe.py`: one training step at full shapes, measured.
  `probe_step(model, planning)` runs `PROBE_STEPS` (2) steps over
  `full_device_step(limits, vector_mods, device)` (every card and slot
  real: card i owns slots `[i P // B, (i + 1) P // B)`, weight 1, chunk
  id 0, every vector mod entry on every slot, singleton groups: the
  context stage's attention is `[B, B]` whatever the groups), in train
  mode, a stand-in loss (the embeddings' mean square), backward and a
  fused AdamW of its own over every model parameter (the heaviest
  phase: the encoder trained), the second step running beside the
  optimizer's state as every later training step does. Dojo heads and
  losses are left out. The run is left as it was: the state dict cloned
  to the host and loaded back in place, `requires_grad` and the mode put
  back, the CPU and device RNG forked, the assembler on a generator of
  its own (`PROBE_SEED`); a held gradient is refused.
  `probe_session(model, device)` is the frame both probes share (a
  held gradient refused; the state snapshot, `ModelSnapshot`, and the
  RNG forked, `rng_devices`; train mode and every parameter wanting grad
  inside; gradients cleared and the model restored after).
  `measured_vram(model, planning, room_bytes, margin_bytes, step=None) ->
  VramProbeReading(allocated_before, peak_allocated, peak_reserved,
  room_bytes, margin_bytes, available, device_total)` (CUDA only; the
  peak stats reset before and after, the cache emptied after;
  `available` is free plus what torch holds). `worst_bytes` = the peak
  reserved + room (the StageManager's budget less its fixed part, plus
  `DEVICE_STEP_SETS` step sets) + margin (the activation reserve: the
  heads and losses, fragmentation, round scoring and canonical
  reading); `require_fits(reading)` raises `VramProbeError` (a
  ValueError) past `available`, naming `run.slot_budget`,
  `run.step_budget` and `run.vram_budget_mib`. `as_record()` is what
  the script writes as `vram_probe.json`. `step` is the probe step
  measured (None: `probe_step`, the runway's); with `run: engine:
  program` run assembly passes `ProgramEngine.probe_step`
  (`program_probe.py`). The trainer also calls `require_within_device(device,
  where)` at every log window and round end: a peak reserved past the
  device's total memory (only possible by spilling to shared system
  memory) raises `DeviceMemoryOverrun` (a RuntimeError) and the run
  stops.
- `program_probe.py`: `probe_program_step(parts, bank_optimizer,
  weighting)`, the step program's probe step (`ProgramEngine.probe_step`,
  before any phase opens): the feeder's device sets hold an empty step
  each (`StepFeeder.write_empty_steps`: fixed shapes, so the memory
  does not depend on what a step holds), a `StepProgram` over the run's
  banks and `BankAdamW` with a fused AdamW of its own over every model
  parameter; graph mode warms the `StepGraph` up and captures it
  without a replay (`StepGraph.capture`: its pool held, nothing
  stepped), eager mode takes `PROBE_STEPS` held runs (every bank
  graded); then, the pool still held, one scoring step in eval mode
  over the scoring set, the validation pass the runway probe missed (at
  B 4,096 a run reserved 17.2 GiB against its 15.2 GiB worst case).
  Held runs move no weight, moment or step count; the model is
  restored through `probe_session`; a probed run trains as an unprobed
  one (`tests/training/resident/test_program_probe.py`).
- `step_composers.py`: `SingleDojoComposer(planner).composed(dojo,
  drafter, cursor, builder, seeds, learning_rates)`, today's one-dojo
  step on the step program's `StepInput` (`plans/archive/step_program.md`): the
  same peek, the examples added through a `StepBuilder`, the dojo's task
  written from the kept ones, then the cursor advanced by the manifest's
  `drawn()`; a `ComposedStep(manifest, draft)`, or None once a pass
  ended. A golden test holds it equal to `DojoStepPlanner.planned` (every
  bay array, the fill, every draft field, the cursor) over the metric
  and contrastive dojo kinds; kept as that golden mirror. The step
  program's own composers, behind the `StepComposer` protocol (`mixes`,
  `open_phase(sampler)`, `compose(order, builder, seeds) -> int` (what
  was added: examples and served lessons)): `DojoOrderComposer(feeds)`
  draws a `DojoOrder`'s dojo, every example its room fits;
  `ReservedShares(feeds, members, serving_order, settings)` fills a
  `MixOrder`'s step: `draws_per_step` (k) draws of the phase's diet
  sampler over the order's dojos, the i-th allowed the i-th of k
  near-equal parts of the step's cards and slots (the first `B mod k`
  one card more, likewise slots); a dojo drawn more than once draws
  once under its summed parts (a `StepLimits` ceiling, through
  `ExampleFeed.draw`); then each active dojo whose feed serves, in
  serving order (bank order, then config order), serves up to
  `serve_limit` lessons from the step's cards. Every draw and serve has
  its own seeds spawned from the step's. A step whose draws filled a
  lesson block with cards left counts in `underfilled_steps`, warned at
  the 1st, 2nd, 4th, ... such step (the budgets' diet shares below the
  window's: `src/training/TODO.md`).
- `step_graph.py`: how a phase's program runs TRAIN steps, the
  `StepRunner` Strategy (`run(lessons)`, `release()`): `EagerRunner`
  calls `StepProgram.run` over the step's lesson dojos' banks;
  `StepGraph(program, inputs, warmups=3)` (`step: mode: graph`, a GPU
  only) warms the real step up on a side stream (held, every bank
  graded; the vector edits' and the default CUDA generators restored
  after, so graph step 1 draws what eager step 1 would), captures one
  run (every bank, the generator registered) and replays it from then
  on, over the feeder's one device set. The model's mode is the
  phase's at capture, gradients live in the graph's pool, and nothing
  may swap a tensor the graph reads while its phase is open. A warm-up or
  capture that raises breaks the graph: `CaptureFault`, a `RunwayFault`
  (the run stops). `capture()` warms up and captures without a replay
  (the first `run` calls it; the VRAM probe calls it alone). Graph and eager steps (every bank graded) are
  bitwise equal under `torch.use_deterministic_algorithms`
  (`tests/training/resident/test_step_graph.py`).
- `step_orders.py`: what one step trains, the trainer's request to its
  engine: `DojoOrder(dojo)` (the round schedule's draw) or
  `MixOrder(active)` (the window's active dojos, non-empty);
  `as_dojo_order` / `as_mix_order` narrow (TypeError for the other
  kind), `dojos_of(order)` names its dojos.
- `step_spec.py`: the `step:` section's types: `StepSettings(composer,
  mode, pad_head_banks)`,
  `composer` a `DojoOrderSettings()` (kind `one_dojo`, the default) or
  a `ShareSettings(draws_per_step=8, serve_limit=128, serve_per_card=1,
  lesson_slack=1.5)` (kind `reserved_shares`; range-checked);
  `pad_head_banks` (default false) pads class readouts and masked
  vectors with MSE regressions into one bank per family
  (`src/dojos/resident/metric/padded_heads.py`). Parsed by
  `config_parsing/step_parsing.py`; a composer other than `one_dojo`,
  graph mode and `pad_head_banks` need `run: engine: program`.
- `lesson_budgets.py`: `lesson_budgets_of_shares(plan, dojos, shapes,
  min_rows, servers, settings, max_cards)`, each head shape's lesson
  block for mixed steps, fixed at assembly: the shape's largest share
  of a phase's diet draws (`SHARE_DRAWS` = 10,000 seeded draws of the
  phase's sampler), `ceil(lesson_slack x share x B / min_rows)` (its
  dojos' fewest card rows an example) plus `serve_limit` per serving
  dojo, clamped to [`MIN_LESSONS` = 16, B]; a shape no phase draws
  keeps 16. A block that fills stops taking lessons.
- `run_chains.py`: `RunChains(chains, indices)` and
  `run_chains_of(dojos)`: the run's chain table, every dojo's
  `chain_for` each game and split, each distinct chain object once;
  `base_depths`.
- `dojo_planning.py`: `PlanningParts(chains, planner, limits,
  max_segments, vector_mods, assembler)` (`drafters(dojos, seed)`, each
  dojo's drafter over its chain-table entries, a dojo with none refused;
  `max_segments` the most games one dojo reads),
  `device_step_bytes`), `PlannedStep(fill, step, draft)`,
  `DojoStepPlanner(parts, pinned=False).planned(drafter, cursor, seeds)`
  (peek `planner.examples_to_peek(min_rows_per_example)`, plan into its
  own bay, pinned when asked, write the kept examples' task, then advance
  past them, so a failure leaves the cursor where it was; None once a
  pass ended) and `PlannedRunner(model, assembler, staging).loss_of(dojo,
  step, draft, generator)` (a bay already on the device, a `DeviceStep`:
  assembled, embedded, `device_task` through one `staging.step()`,
  `task_loss`). The trainer's staging is `task_staging_for(device,
  B_max, SIDE_COPY_SETS + 1)` (`src/utils/task_staging.py`): on a GPU a
  ring of pinned slots, so a staged task stays valid while the step
  copies hold the steps in flight; one staging step per `loss_of`, and
  its backward runs before the next. Scoring
  (`PlannedScoring`) keeps one `DeviceStep` and copies each bay into it
  with a blocking copy on the compute stream.
- `runway.py`: the runway seam. `StepRequest(phase_index, step, dojo,
  window)` (`place` = (phase index, step), the order requests are
  planned in), `training_seeds(seed, phase_index, step)` (a training
  step's mod seeds, for every engine), `RunwayStep(request, planned)`, `RunwayCounts(taken,
  starved, ready_plans)` (`mean_ready`), `RunwayFault` (the runway
  itself failed: stopped, its planner thread died, or asked out of
  order) and the `Runway` protocol: `request(request)`, `take(step)`
  (refused while the last taken step is unreleased), `release(step,
  landed)` (the taken bay is the caller's until then; it is refilled
  only once `landed`, its copy's event, is done; None: at once),
  `cancel_pending()` (drop the queue, rewind each dojo's cursor to its
  earliest dropped plan's start; returns once the planner is idle),
  `send_views(views, window)` (refused while a request is queued),
  `read_counts()` and `stop()` (idempotent). A planner exception
  belongs to its step: `take` raises it, `cancel_pending` discards it.
- `training_cursors.py`: `TrainingCursors(parts, dojos, seed)`, what
  both runways plan from: every dojo's drafter, and per window its TRAIN
  cursor (`send(views, window)`: a new cursor at pass 0 for each named
  dojo, the others dropped); `planned(request, planner)` plans the step
  into that `DojoStepPlanner`'s bay under `SeedSequence((run seed, phase
  index, step))` (another window than the last sent, a dojo with no
  cursor or an ended cursor refused); `position_of(request)` and
  `rewind(dojo, state)`.
- `inline_runway.py`: `InlineRunway(parts, dojos, seed, pinned=False)`,
  the synchronous runway: one request held at a time, planned on the
  training thread when taken, after waiting out the last released copy
  (its one bay); every take counts as starved.
- `threaded_runway.py`: `ThreadedRunway(parts, dojos, seed, depth,
  pinned=False)`: a planner thread (a daemon, started at the first
  request) plans the queued requests strictly in order into `depth + 1`
  bays (free -> filling -> ready -> taken -> in flight -> free: `release`
  puts a bay in flight with its copy event; the planner frees it once
  the event is done, queried without blocking, and when every bay is
  busy waits on one in-flight event outside the lock; `cancel_pending`
  leaves bays in flight alone; `stop` waits out their copies). Each outcome (the
  plan or its exception) is published with its bay's state under one
  lock, so its plans equal the inline runway's whatever the depth or
  timing. While its thread runs the interpreter's switch interval is
  `PLANNER_SWITCH_INTERVAL_S` (5 ms, Python's default; restored by
  `stop`): 0.5 ms cost the training thread host time, and 1-20 ms
  measured alike (`experiments/2026-12-22_planner_contention`). A failure outside a plan halts it: every later call raises
  `RunwayFault` from it.
- `resident_step.py`: `TrainingStep(loss_weighting, generator,
  planned).take(dojo, optimizers, max_grad_norm, ledger, step) -> int`
  (the step's kept examples, a host int), one step: the step taken from
  the runway (`PlannedTraining(runway, copies, runner)`; a step planned
  for another dojo is refused), copied by the step copies and released
  to the runway with the copy's event (with None when no copy was made),
  through `PlannedRunner`; then the total
  (weight x value /
  max(baseline, floor) under loss weighting, the raw value without),
  backward, gradient clipping over the encoder and the dojo's head, and
  the fused AdamW steps with `found_inf` set from the device, so a
  non-finite step leaves every weight and optimizer state as it was;
  the step's fill is counted in the ledger once its bay is copied (so a
  step that raises later still shows in the slot use);
  then (also when the step raised) the copies' `finished`. On a GPU the
  whole step, the bay's copy and the task's included, runs with no host
  sync: tested under `set_sync_debug_mode("error")`, and per dojo kind
  behind a GPU sleep (`tests/dojos/resident/test_sync_free_tasks.py`),
  since sync debug misses a pageable or non-contiguous copy's wait on
  ROCm. Step-path conventions (`plans/step_planner.md`, measured): every
  host-to-device copy comes from pinned, contiguous memory (task arrays
  through the staging, bays pinned at run start); no shape depends on
  device values (no mask indexing, `nonzero`, `unique`, `item`,
  `tolist`, tensor-count `repeat_interleave`). Planned ahead
  with side-stream copies it trains bitwise like the inline runway with
  blocking copies. `StepOptimizers(encoder | None, heads)`.
- `step_program.py`: `StepProgram(model, assembly, banks, shape,
  learning, scoring_shape=None)` (`run` takes StepInputs of `shape`,
  `score` of `scoring_shape`, default `shape`; `run(..., held=True)`
  skips both optimizers as a non-finite step does, weights, moments and
  step counts unchanged; `generator` is the vector edits';
  `make_capturable()` marks the encoder AdamW's groups), the step program run eagerly (`plans/archive/step_program.md`;
  `ProgramEngine` runs it). `run(inputs, dojos=None)` takes one
  `StepInput` device set and the dojos with lessons in it (its
  manifest's `lesson_dojos()`): `PlannedAssembler.assembled_arrays` (its
  decks the attention groups), the model's card embeddings, the grader
  (`grader_of`) of each bank holding one of those dojos over its lesson
  block (every bank when `dojos` is None, the fixed shape graph capture
  needs; an ungraded bank tallies as one without lessons, and
  `BankAdamW` skips it), each dojo's value over its
  floored baseline, the total over dojos with lessons (weight times the
  ratio under loss weighting, the raw value without, as
  `TrainingStep`), backward, clip over the model and the banks, the
  encoder's fused AdamW (lr `learning_rates[ENCODER_RATE]`, `found_inf`)
  and the banks' `BankAdamW` (lr `learning_rates[HEAD_RATE]`), nothing
  read from the device. `tallies()` is the last step's `StepTallies`
  (per dojo: value, baseline, normalized, counted, finite; the step's
  failed flag). `ProgramAssembly(assembler, generator)`,
  `ProgramLearning(encoder, loss, banks)` (`ProgramLoss.of(weighting,
  max_grad_norm)`; the encoder optimizer must hold exactly the model's
  trainable parameters, or be None with none). `score(inputs,
  generator, dojos=None)` is the same forward and graders under `no_grad`, the
  vector edits drawing from generator (a scoring pass's own): no
  backward, no optimizer, the step's `StepTallies`. One-dojo steps train
  as today's path (`tests/training/resident/test_step_program.py`).
  Each part of a step runs inside a named profiler range
  (`step_ranges.py`): assemble, encoder, grade (one range per graded
  bank inside it), loss, backward, clip, encoder_optimizer,
  bank_optimizer, tallies; `ProgramEngine.take` adds compose and ledger.
- `step_ranges.py`: the step's profiler ranges. `StepRange` (the fixed
  parts), `RangeLabel(part, bank=None)` (`text`: `step/<part>`, a bank's
  `step/grade/<shape name>`; `parent`: GRADE for a bank, `ROOT_LABEL`
  for a part), `range_label_of(name)` (a trace name back to its label,
  None for any other event). `step_range(part)` and `bank_range(bank)`
  are `record_function` while a profiler records and a shared null
  context otherwise (one flag read a range). Host-only: a graph capture
  records the same kernels with or without them.
- `step_profiles.py`: a torch.profiler pass read by those ranges
  (`scripts/profile_step.py`). `timed_events_of(profiler.events())`
  parses the CPU events (step windows, ranges, leaf ATen ops: an
  `aten::` event without an `aten::` child, the CPU stand-in for a
  kernel launch; each event's device kernels); `step_profile_of` gives
  each event in a step window to the innermost range open at its start
  (the step's thread, plus any thread inside backward: autograd's
  workers), per step: a range's total host time is its wall time, its
  own that less its children's; its own ops, kernels and device time
  are its events', the total adds its children's; `step`'s own row is
  the work outside every range. `write_step_profile` writes
  `ranges.csv`, `top.csv` (each range's 10 heaviest kernels and ops),
  `steps.csv`; `formatted_ranges` is the logged table.
- `step_feeder.py`: `StepFeeder(planner, feeds, shape, visible, device)`,
  the step program's planning side, inline on the training thread: the
  run's feeds by dojo, one host `StepInput` (pinned on a GPU) and one
  device set (`device_set`; on a CPU the slot itself). `on_window`
  starts each feed once over the window's views.
  `train_step(compose, learning_rates)` builds a TRAIN step with
  `compose(builder) -> int` (a composer's, what it added), finishes it,
  moves every feed by the manifest and copies the slot on a side
  stream. Scoring steps are their own workflow with their own shape
  (`scoring_shape`, default the TRAIN one): a second slot and device set
  (`scoring_set`) when it differs, the training ones when it does not;
  `scoring_step(split,
  draw)` builds a VALIDATION or TEST step from draw (a feed's
  `draw_scored`), moving no feed. Both return the `StepManifest`, or
  None when nothing was drawn. The copy waits for the compute stream's
  queued work (the previous step still reads the set), the compute
  stream waits for the copy, and the slot is rewritten only once its
  copy is done: the host builds step n+1 while the device runs step n.
  A scoring step rewrites the slot and set, so no `train_step` may wait
  for its run then. `write_empty_steps()` writes an empty step (every
  card and lesson block padding) into each device set, the VRAM
  probe's.
- `program_scoring.py`: `ProgramScoring(feeder, program, feeds, dojos,
  seed)` satisfies `StepLosses`: a dojo's scoring pass as
  `PlannedScoring`'s (the same draws, seeds and cuts), each step built
  by `scoring_step` from the dojo's feed and graded by
  `StepProgram.score`, its loss and baseline the dojo's row of the
  tallies. A feed filed under a dojo it does not draw is refused. Sums
  equal `PlannedScoring`'s at the same weights
  (`tests/training/resident/test_program_scoring.py`).
- `bank_optimizers.py`: `BankAdamW(banks, betas, eps, weight_decay)`,
  the head banks' masked AdamW: AdamW state flat per bank (`[H, K]`,
  the bank's parameters' per-head sizes concatenated), a step count per
  head; `step(moved, lr, failed)` moves only heads with lessons (no
  momentum, decay or count otherwise) and none when failed, each bank in
  one flat pass (gradients and parameters concatenated, one
  multi-tensor copy back; the same values as a per-parameter update,
  with fewer kernels; per parameter when some has no gradient);
  `reset_head(bank, dojo)` redraws the head and clears its row; headless
  banks are skipped. `state_dict()` (per-head counts, moments and
  hyperparameters) goes into `latest/state.pt`; `load_state_dict(state)`
  copies one back in place (a resume; refuses other banks, shapes or
  hyperparameters).
- `step_copies.py`: how a training step's bay reaches the device
  (Strategy `StepCopies`: `copied(bay) -> CopiedStep(step, landed)`,
  then `finished(copied)` after the step's last kernel).
  `InlineStepCopies` (a CPU run): one `DeviceStep`, a blocking copy on
  the compute stream, `COPY_DONE`. `SideStepCopies` (a GPU run):
  `SIDE_COPY_SETS` (2) sets used in turn, each copy on a side stream,
  non-blocking from a pinned bay (a pageable one refused), behind the
  set's released event (recorded by `finished` on the compute stream),
  recording a landed event the compute stream waits for; a set copied
  into again before its step finished is refused, and a failure drains
  the side stream before it is raised, so no copy outlives it. The host
  never waits. On this machine's ROCm Windows build a side stream does
  not run beside the compute stream (measured: a 1 GiB pinned copy adds
  its full time to concurrent matmuls), so copies do not overlap compute
  here; the ordering test skips where that is so. `step_copies_for(
  limits, vector_mods, device)` and `bays_pinned_for(device)` make one
  decision (side copies and pinned bays on a CUDA device). `CopyEvent`
  (`done`, `wait`; safe from any thread).
- `step_ledger.py`: `StepLedger`, a phase's per-dojo counters on the
  device: the log window's loss sums (good steps only), and the failure
  runs (per dojo and run-wide, with their round peaks) and per-dojo
  phase totals. `record_step(dojo, loss, normalized, failed)` counts one
  dojo's step; `record_steps(index, stepped, loss, normalized, counted,
  failed)` counts a mixed step's dojos in one call, a fixed number of
  vector ops, over a `RowIndex(positions, rows)` from
  `row_index(dojos)` (built once per dojo order, cached; names the
  ledger does not hold left out), in name order, as one `record_step`
  per counted dojo would (the run-wide run through cumulative ops).
  `stepped` gives the host step counts. Also on the host, each planned step's `StepFill`
  (`record_fill(dojo, fill)`) and examples served from a step's cards
  (`record_served(dojo, examples)`), read as `LogWindow.fills`: per dojo
  a `WindowFill(steps, mean_cards, mean_slots, mean_slots_left,
  topped_up, expansions_refused, examples, served)` (a served-only dojo
  has steps 0). The trainer logs each dojo's examples graded (kept and
  served) and their rate per wall-clock second in its window: the
  signal rate to compare engines by, beside cards per step. `log_window()` and `round_faults()`
  are the only device reads, one copy each. A test runs steps under `torch.cuda.set_sync_debug_mode(
  "error")` on the GPU. `fault_verdict(faults, policy)` applies the object
  trainer's `FaultPolicy` limits (reached at equality).
- `scoring.py`: `scoring_draws(seed, dojo, split, device)`, the fixed
  draws of a dojo's split (`ScoringDraws(host, device)`: the pass's
  permutation and the vector edits' value draws; a blake2b digest seeds
  them, so every round and process scores the same inputs), `scoring_seeds(seed, dojo, split, step)` (a
  planned scoring step's mod seeds: that digest and the step's index in
  its pass), the `StepLosses` protocol (`step_losses(dojo, split,
  max_examples, draws) -> Iterator[ScoredStep]`), `PlannedScoring(parts,
  dojos, runner, seed)` (satisfies it: the dojo's scoring
  pass over its residency now, planned step by step in its own bay, the
  vector edits drawing from the scoring draws' device generator), and
  `SplitScorer(baseline_floor, losses)`: `summed(dojo, split,
  max_examples, draws)` (through its `StepLosses`: `PlannedScoring`
  today, `ProgramScoring` on the step program), a pass's
  `LossSums(loss, baseline, examples)` (example-weighted sums, one read;
  `sum_of(passes)` adds passes) and `loss_of(sums)` (the means,
  baseline floored).
- `resident_trainer.py`: `ResidentTrainer(plan, TrainerParts(model,
  dojos, planning, stage, heads, head_resets, scoring=RoundScoring(),
  selection=DietLossSelection(), engine=None), TrainerSettings(log_every,
  sweep, planner_runway=2), checkpointer, listeners).run(resumed=None)` (`resumed`: a run's
  `latest/` from `load_latest`, below). What a step
  is belongs to the run's `StepEngine` (`step_engines.py`): by default a
  `RunwayEngine` over the parts (`planner_runway` deep), or the
  `ProgramEngine` the parts name. The trainer keeps the step it takes
  and the schedule's next `engine.depth` steps requested, never past the
  schedule, so nothing is queued at round end (sweeps, scoring and unit
  moves never run beside a plan); with a threaded runway the first take
  of each schedule is therefore starved. It numbers every training
  window it enters, run-wide from 0 (`open_phase`'s and each decided
  one; a sweep's re-entry does not count), has the engine drop its queue
  (`leave_window`) before entering a decided window, and gives the
  engine the views of the dojos the window trains (`enter_window`). It
  makes each phase's encoder AdamW and opens the phase in the engine;
  the schedule's `LearningRates` go with each `take`. Each step is a
  `StepOrder`: a `DojoOrder` per dojo the round schedule draws over the
  window's active dojos (ACTIVE in the tracker, trained by the window,
  not quarantined), or, for an engine that `mixes`, a `MixOrder` over
  those dojos every step (no schedule, nothing requested ahead). The
  examples the engine reports per dojo go to `StageManager.record_steps`;
  a step that raises counts as a failure of every dojo of its order. Each log window
  adds the engine's starved takes and mean ready plans; its line counts
  trainer steps (seconds per step) beside dojo-steps (a mixed step
  counts each of its dojos). A `RunwayFault`
  ends the run (it is not a dojo's step failure); the engine stops
  however the run ends. The constructor refuses a dojo without
  chain-table entries (early: the drafters would refuse it at the first
  window), a `head_resets` not naming exactly the dojos, a dojo built
  under another holdout, a plan name that is no dojo, a dojo the engine
  does not know, a head reset policy on a dojo the engine calls
  headless, a phase freezing the encoder that trains a headless dojo
  (its steps would train nothing), a selection scalar no round scorer
  declares. Two private files beside it hold
  parts of a phase: `_phase_checkpoints.py` (the per-round best and
  latest saves) and `_phase_faults.py` (failed steps, fault
  counters and quarantine; `state()` / `restore(state)`: the
  quarantined dojos and the ledger's lasting counters).
- `trainer_state.py`: warm resume's state. `TrainerState` (a Memento,
  saved in `latest/state.pt` under `"trainer"`): the saved phase and
  round, `RoundEnd` (`CONTINUES`, `PHASE_ENDED`, `RUN_STOPPED`), the
  window number, elapsed seconds, the schedule RNG, the earlier phases'
  best, and for a phase that goes on a `SavedPhase` (step attempts, the
  tracker's `DojoTrackState`s, the `FaultState`, the StageManager's
  `StagedPhase`, the phase best; `PhaseBest` lives here too).
  `LatestState(directory, model, trainer, encoder_optimizer,
  head_state)` is `latest/` loaded. `resume_position(trainer)` (the
  next round, or the next phase's first; a stopped run is refused) and
  `stale_bests(run_directory, phases, trainer)` (best directories
  saved after `latest/`). A resume restores the weights, the encoder
  optimizer, the head state, the step count (schedule and step seeds),
  the tracker, quarantines, ledger counters, the StageManager's open
  phase (its staging policy a saved copy, refused when the config's is
  another kind) and the best; it does not restore data positions: the
  resumed window is numbered after the saved one, so every TRAIN cursor
  starts a fresh pass, and the generators restart from the seed. The
  program engine only (`RunwayEngine.load_head_state` refuses).
- `step_engines.py`: the `StepEngine` protocol (`depth`, `scorer`,
  `open_phase(phase, phase_index, encoder)`, `has_head(dojo)`,
  `train_heads()`, `mixes`, `request(StepRequest)`, `take(order, step,
  rates, ledger) -> Mapping[str, int]` (examples kept per dojo that
  drew), `head_state()` (for `latest/state.pt`), `load_head_state(state)`
  (a resume: after `open_phase` and the window's entry, before the
  first `take`),
  `clear_gradients()`, `leave_window()`,
  `enter_window(window, views)`, `read_counts()`, `reset_head(dojo) ->
  bool`, `stop()`; its call order in the module docstring) and
  `LearningRates(encoder, heads)`.
- `runway_engine.py`: `RunwayEngine(model, dojos, planning, heads,
  loss_weighting, seed, planner_runway)`, today's steps: the runway (a
  `ThreadedRunway` of depth `planner_runway`, or at 0 an
  `InlineRunway`) plans each requested dojo step, `TrainingStep` trains
  it over the dojo's own head (`HeadOptimizers`, rates set per step),
  `PlannedScoring` scores; `reset_head` resets the dojo's head and
  renews its optimizer. It never mixes: `take` refuses a `MixOrder`.
- `program_engine.py`: `ProgramEngine(ProgramParts(model, feeder, banks,
  assembly, feeds, dojos, composer, mode=EAGER), loss_weighting, seed)`,
  the step program's steps, inline (`depth` 0; `mixes` is the
  composer's; each phase's TRAIN steps through its `StepRunner` by
  `mode`, the previous phase's released, and the open one's in `stop`):
  `take` builds the order's step with the `StepFeeder` and the composer
  (its seeds `runway.training_seeds(seed, phase index, step)`, the
  runway's cursors' own), the open phase's `StepProgram` runs it over
  the step's lesson dojos' banks, and each lesson dojo's row of the
  tallies goes to the ledger (a skipped step blamed on its non-finite
  dojos, or on all of them when none is). `open_phase` gives the
  composer the phase's diet sampler. One `StepProgram` per phase (its
  encoder optimizer and clip) over the run's banks and one `BankAdamW`
  kept across phases; scoring is `ProgramScoring` through the engine
  (`score`, the open program's, over the feeder's `scoring_set`); `reset_head` is `BankAdamW.reset_head`
  (False for a headless bank); banks hold no mode-dependent layers, so
  `train_heads` does nothing. The dojos must be the trainer's own. A
  short plan trains and scores as the `RunwayEngine` does
  (`tests/training/resident/test_step_engines.py`).
- `program_assembly.py`: `program_engine_of(plan, model, dojos,
  planning, card_snapshots, step)`, the `ProgramEngine` run
  assembly builds for `run: engine: program`: one `ScopeNumbering`, each
  dojo's lesson writer and `DrafterFeed` (the runway's drafters, under
  the plan's seed), one head bank per head shape (dojos in config order,
  stacked from their heads, or from their constants when none has one;
  moved to the device; under `step: pad_head_banks`, padded dojos'
  writers and servers wrapped in `PaddedLessonWriter` /
  `PaddedCardServer` and their heads stacked by `padded_bank` into one
  bank per padding family), the `step:` section's composer and one lesson
  block per bank of the most reads its dojos take (`one_dojo`:
  `DojoOrderComposer`, B lessons a block, the planner's segments;
  `reserved_shares`: `ReservedShares`, `lesson_budgets_of_shares`' budgets
  per dojo head shape (logged), a merged bank's block their sum with a
  `LessonQuota` per member (each `DrafterFeed` names its own head
  shape's), so merging changes no step's lessons, segments for the `draws_per_step` dojos with the most train
  chains, as each draw adds its dojo's), the scoring steps' own shape (B
  lessons a block, the planner's segments: a score never depends on the
  training mix), each metric dojo's `card_server()` on its feed (None for
  one that cannot serve), every split's `VisibleCards` under the
  holdout, the `StepFeeder`, and the assembly generator seeded from the
  plan's seed. `step: mode: graph` is refused off a GPU, and warned
  over `one_dojo` steps (every bank graded at B lessons). It refuses a dojo that writes no lessons (only metric and
  contrastive dojos do), a head shape mixing headed and headless dojos,
  and a writer of another shape than its dojo's. Every drawable deck
  fits one bin: `DeckTable` keeps decks over `MAX_DECK_CARDS` (=
  `BIN_WIDTH`) out of every split. Run assembly's VRAM
  probe still measures the runway's step.
- `resident_records.py`: `ResidentRoundRecord(phase, round_index,
  windows, sweep, tiers, vram_peak_bytes, scores)` (the training windows in
  force during the round, in order; the sweep's `RoundReport` and the
  round scores on a swept round), given each round to listeners that
  are `ResidentRunListener`s (a `RunListener` with
  `on_resident_round`), beside the object path's `RoundReport`.
- `resident_checkpointer.py`: `DirectoryResidentCheckpointer(
  run_directory, spec, dojo_games)` (each checkpoint records the games
  of the diet dojos of every phase up to its round's): `save(model,
  optimizer, plan, report)` writes a phase's new best to
  `<phase>_round<NNNN>/` (the chunked checkpoint files) and deletes the
  previous one; `save_latest(model, head_state, optimizer, plan,
  report)` writes `latest/` with `state.pt` (the encoder optimizer's
  state beside the engine's `head_state`: the dojo heads and their
  optimizers on the runway's path, the head banks and `BankAdamW`'s
  state on the step program's; a head state naming `encoder_optimizer`
  is refused) and the trainer's `TrainerState`. Written through
  `replace_directory`. `load_latest()` reads `latest/` back
  (`LatestState`, on the CPU; None without one; a `state.pt` without a
  trainer state, saved before resume existed, is refused);
  `adopt_best(phase, record)` takes a resumed run's best as the phase's,
  so the next best deletes it.

The `model:` section's shape is read and written in one place,
`../config_parsing/chunked_model_parsing.py`: `parse_chunked_model`
reads a run config's section or a checkpoint's `model_spec.yaml` (the
strict `ConfigSection` rules: unknown or unread keys raise), and
`model_config_of(spec)` writes the same shape back.

```yaml
model:
  chunker: field                       # a ChunkerKind
  chunker_version: 1                   # optional: the code's when absent
  canonical_depth: 1                   # optional: 1 (fields) or 0 (whole card; not under chunker field)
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
  step_budget: 1024             # B_max: card rows per step at most
  log_every: 200
  vram_budget_mib: 14000
  activation_reserve_mib: 2048
  slot_budget: 16384            # P_max: chunk slots per step, shared by its cards
  expansion_reserve: 0.2        # optional: share of P_max kept for ExpandFields
  planner_runway: 2             # optional: steps planned ahead (0: on the training thread)
  engine: runway                # optional: runway (default) or program (the step program's engine)
step:                           # optional, run: engine: program only (step_spec.py)
  mode: eager                   # optional: eager (default) or graph (TRAIN steps captured, a GPU)
  composer: {kind: reserved_shares, draws_per_step: 8, serve_limit: 128, serve_per_card: 1, lesson_slack: 1.5}
seed: 0
eval_examples_per_dojo: 2000
holdout: {seed: 0, tier_ratios: [8, 1, 1], held_out_games: [gwent]}
model: {...}                    # as above
feature_cache: {ram: {capacity_mib: 4096}}   # optional: tiers only (pooled, fp16)
chunk_mods: {jittered: [{kind: shuffle}]}    # optional: named chains, each in stage order
shared_augmentations:           # optional: the shared suites (TRAIN only)
  every_card: none              # a chunk_mods chain, or none (the default)
  games: {gundam: none}         # per game: a chain, or none; unlisted: built-in suite
teachers:                       # optional: named teachers, each a teacher: section
  ppmi: {games: [mtg], method: {kind: ppmi_svd, dim: 128}, neighbours: {kind: top_k, k: 32}}
dojos:
  - name: decks.mtg             # unique
    kind: decks.single_card     # a RESIDENT_DOJO_KINDS kind (step 5)
    augmentation: jittered      # optional: a chunk_mods chain, TRAIN only
    shared_augmentations: off   # optional: this dojo takes neither shared suite
    base_depth: 1               # optional: 1 (fields), 0 (whole card; not under chunker field), k > 1, or -1 (all leaves)
    head_reset: {kind: every_rounds, every: 5}   # optional: never | on_saturation
    game: mtg                   # ...and the kind's own keys
held_out_dojos: []              # optional: scored every round, never trained
phases: [...]                   # as the object config
faults: {...}                   # optional: FaultPolicy
regression_loss: mse            # optional
metric_heads:                   # optional: metric task heads per readout family
  class: {kind: linear}         #   (dojos/resident/metric/README.md); absent: today's
loss_weights: {...}             # optional, with baseline_floor, weight_by_baseline
staging:                        # optional; these are the defaults
  policy: {kind: fixed}         # or {kind: exhaustion_rotation, passes: 2}
  sweep:
    every_rounds: 1             # counted within a phase
    examples_per_dojo: null     # null: the whole VALIDATION tables;
                                #   never below eval_examples_per_dojo
  stage_ahead: true             # stage the expected next window ahead
scoring:                        # optional: round scoring on swept rounds
  games: [mtg]                  # default: the dojos' games less TEST-tier held-out
                                #   ones, plus holdout.validation_games
  decks: {count: 512, seed: 0, min_cards: 4}   # the defaults
  labels:                       # optional: label recovery per game and grouping
    - {game: mtg, grouping: color, parquets: [data/metrics/.../color_mask.parquet]}
  selection: mean.deck_auc.all  # or diet_loss (the default), <game>.<scalar>
```

With the defaults every round sweeps every dojo's whole VALIDATION
tables beside the resident validation's subset, a real cost on large
tables: runs set `every_rounds` above 1.

## How it works

A phase opens in the StageManager (a fresh staging policy; its first
window entered), sets the encoder trainable or frozen (a fused AdamW
over the model only when trainable; heads always have theirs) and opens
its tracker, sampler and ledger. A round is a heartbeat of
`steps_per_round` steps:

1. Draw a schedule from the diet over the training window's ACTIVE,
   unquarantined dojos (`random.Random(plan.seed)`) and take its steps.
   Each step sets the learning rates (the phase's rate times
   `lr_schedule.multiplier(step_attempts, max_steps)`); a step that
   raises counts as its dojo's failure (0 examples), and its gradients
   and memory are freed. Each step's examples go to the StageManager;
   when that changes the window, the rest of the round is drawn over the
   new one. Every `log_every` steps, and once for a round's last partial
   log window, a log line gives each dojo's steps, failures, mean loss
   and normalized loss, and its slot use (the mean share of `P_max`
   laid out, of real slots, and of `B_max` kept; the expansions refused
   and examples topped up), and the seconds per step (wall clock between
   two reads, which synchronize).
2. Read the round's fault counters: quarantine dojos past
   `max_consecutive_dojo_failures` or `max_total_dojo_failures`; past
   `max_consecutive_failures` the run stops there, with no sweep (its
   weights may be corrupt), keeping the last good checkpoint. Faults are
   decided at round end, not mid-step, since a decision per step would
   read the device every step; a dojo failing every step fails for the
   rest of that round. Once past a per-dojo limit, its later failures
   neither advance nor end the run-wide run, so one broken dojo cannot
   make the run give up.
3. Resident validation: every dojo of the training window on its fixed
   subset (`eval_examples_per_dojo`).
4. The sweep, when due (`staging.sweep.every_rounds`): every diet and
   held-out dojo through the validation windows, its subset and the
   rest of the sweep's cap scored once each; the subset's loss serves
   the dojos resident validation did not score.
5. One tracker update: the resident losses and the sweep's subset
   losses. Those of dojos no training window of the round trained are
   idle: they can reactivate a SATURATED dojo but never advance an
   ACTIVE one's patience, so a dojo waiting its turn does not saturate
   before it trains. Then the phase's end is decided (every dojo
   quarantined, `phase_done`, or its round cap); a phase ending on an
   unswept round is swept now (every dojo quarantined included), and
   that sweep no longer updates the tracker.
6. Round scoring, on a swept round with scorers: the scorers' scalars
   (logged, and written to `scores.csv`), every dojo scored at the same
   weights.
7. Reports and listeners: the round's `RoundReport` holds the resident
   losses (its `step` is the phase's step attempts); a swept round's
   sweep `RoundReport` and scores ride in the `ResidentRoundRecord`. One
   log line per batch of copies the round made (kind, GiB, copy ms and
   the compute stream's stall ms). On CUDA, log
   the round's peak allocated and reserved VRAM beside the window's
   planned bytes, the bytes resident and the budget (the peak is reset
   when a phase opens and after each round).
8. Checkpoints: a new phase best only on a swept round, as the
   selection judges its sweep report and scores (the best is stored
   under its sweep report, so sweeps compare with sweeps); a phase
   whose swept rounds never give the selection's scalar saves no best
   (a warning); a new best is logged with the selection and its value.
9. Reset heads by their policies (after the best, so a best holds the
   heads its round scored); a reset head gets a fresh optimizer.
10. Unless the phase ends, the candidates (diet dojos neither SATURATED
   nor quarantined) go to the StageManager, which may change the window;
   a dojo reactivated by the sweep can rejoin at once.
11. `latest/` under the round's report, with the trainer's state: last,
   so a resume starts the next round with nothing to replay.

## How to run

```bash
# Key statistics first, when model.key_normalization names a file
PYTHONPATH=. python scripts/fit_key_statistics.py configs/resident/run.yaml \
    --out data/key_statistics/run.pt --scale-floor 1e-3
# Assemble everything, the VRAM probe included, and stop (nothing written)
PYTHONPATH=. python scripts/run_resident_training.py configs/resident/run.yaml --check
# Train: run_config.yaml, run.log, rounds.csv, checkpoints.csv, scores.csv,
# vram_probe.json (on CUDA) and the checkpoints
PYTHONPATH=. python scripts/run_resident_training.py configs/resident/run.yaml \
    --set run.run_directory=data/runs/resident_2
# Resume a run (program engine) from its latest/: its own config, run.log
# appended, the round CSVs trimmed to latest/'s round, later bests deleted
PYTHONPATH=. python scripts/run_resident_training.py \
    data/runs/resident_2/run_config.yaml --resume
# Profile eager program steps by range (step_ranges.py): 10 steps, one
# profiler warm-up step, 5 recorded; writes ranges.csv, top.csv, steps.csv,
# trace.json into --out (default data/profiles/<config stem>); a GPU run
# adds CUDA kernels. The first phase's round must hold the 16 steps.
PYTHONPATH=. python scripts/profile_step.py configs/resident/run.yaml \
    --warmup 10 --steps 5 --out data/profiles/run
# The final check: TEST, once per checkpoint (data/evaluations/<name>/)
PYTHONPATH=. python scripts/score_encoders.py configs/evaluation/final.yaml
```

The final check's YAML:

```yaml
name: final_2026_12
device: cuda
feature_cache: {disk: {path: data/feature_cache/chunks.sqlite}}  # optional
embed_rows: 4096                     # optional: rows per model call
checkpoints:
  - {label: base_s0, directory: data/runs/resident_2/<phase>_round<NNNN>}
games: [mtg, lorcana, gundam]        # trained, or TEST-tier held out
decks: {count: 1000, seed: 0, min_cards: 4}
labels:
  - {game: gundam, grouping: color, parquets: [data/metrics/...parquet]}
```

The model alone:


```python
from src.training.resident.chunked_checkpoint import load_chunked_checkpoint, save_chunked_model
from src.training.resident.chunked_model_spec import build_chunked_model, build_frozen_chunk_encoder

encoder = build_frozen_chunk_encoder(spec.frozen, device)
torch.manual_seed(seed)
model = build_chunked_model(spec, encoder, tables.registry, statistics, device)
save_chunked_model(run_dir / "latest", model, spec, holdout, trained_games)
model = load_chunked_checkpoint(run_dir / "latest", device)
```
