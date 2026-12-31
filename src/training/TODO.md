# TODO (training)

Open work on the trainer, its data and its run config. Runs and
ablations are in `experiments/TODO.md`. Background from 2026-09-21
(hardware, GPU measurements, the choice of ModernBERT-base, the ROCm
install) is in `Notes.md`.

## Data and dojo readiness

- [ ] **Final gate before heavy training** (from the archived
  pre-training data plan): regenerate `docs/metric_dojo_inventory.csv`
  (`scripts/report_metric_dojo_inventory.py`); delete stale split files
  for every rebuilt key; `run_training.py --check` over every catalog key
  (last done 2026-10-01, before the 10-08 regen); update
  `src/data_refinement/CURRENT_STATUS.md`. The regression label
  spot-check is under "Outlier regression labels" below.
- [ ] **Build a real inventory.** The code half is done:
  `scripts/report_metric_dojo_inventory.py` regenerates
  `docs/metric_dojo_inventory.csv` (every metric class, its output path,
  its dojo and cell; a test keeps it current). Still to add, needs data:
  row count per parquet and whether its cards resolve in the binder.
- [ ] **Report card-loading health per game.** Unresolved names, alias
  collisions, 17lands-name -> Scryfall-UUID resolution rate for MSH and
  KTK. Check STS2: 578 cards against 7.8k decks.
- [ ] **Finish loss normalization across dojos.** Regression labels are
  z-scored from TRAIN statistics, every dojo reports a baseline and its
  normalized loss (loss / baseline, 1.0 = learned nothing), and each
  step's loss is divided by the dojo's baseline and scaled by a per-run
  `loss_weights:` entry (`loss_weighting.py`; `baseline_floor` 0.05 from
  `scripts/survey_dojo_baselines.py`). Still open:
  - a look at the clip rate (each round now logs it, with the
    most-clipped dojos: `GradientClipTally`);
  - a diet whose weights shift over time;
  - two-level diet sampling (below);
  - much later, as experiments: learned per-dojo weights (uncertainty
    weighting, Kendall et al. 2018) and learning-progress task selection
    (Graves et al. 2017).
- [ ] **Outlier regression labels: what Huber does not cover.** z-scoring
  does not tame heavy tails. Built so far: `HuberLoss` in the three
  regression cells (`regression_loss: huber`), and label caps on
  `isotropic.kingdom_game_length` (50) and `NextTurnActionCountDojo`
  (30). The MSE-vs-Huber experiment is listed in `experiments/TODO.md`;
  when it runs, compare both arms with loss weighting on and off on
  RMSE and MAE in label units on VALIDATION plus wall-clock time (normalized
  loss is not comparable across them), then decide the default, whether
  to keep the two caps, and whether the Huber baseline is the
  loss-weighting divisor (Huber baselines, 2026-10-08: 0.49 to 1.0 over
  57 regression keys; 26 more could not build on stale metrics). Still
  open besides:
  - every other regression dojo's label histogram is unchecked;
  - the `sts2_runs` deck labels are unclipped (e.g. total_cards_skipped
    max 209, elites_killed max 28);
  - label transforms (log) for the most extreme labels, and robust
    scaling (median/IQR) for the std inflation that tails cause.
- [ ] **Save each dojo's `LabelStats` with the run.** The TRAIN mean/std
  that z-score a regression dojo's labels are recomputed at every dojo
  construction and only appear in the construction log line. That is
  reproducible while the split files stay put, but a rebuilt split would
  silently pair a checkpoint's head with different stats. Write each
  dojo's stats into the run directory (manifest or `test.json`) and
  read them back for evaluation, so predictions convert to label units
  reliably.
- [ ] **Cache calibrated baselines** (only if dojo startup becomes slow
  again; calibration reads a 20k-row TRAIN prefix today). Keyed by
  split-file identity, stored beside the splits, together with
  `LabelStats` (item above).
- [ ] **Two-level diet sampling: game, then dojo.** Today the diet
  sampler (`src/training/diet/diet_sampler.py`) picks one dojo per step
  with probability proportional to its TRAIN count^alpha. alpha = 0 means
  uniform over dojos; alpha = 1 means proportional. Two imbalances follow:
  - A game with many dojos gets proportionally more steps than a game
    with one (e.g. 20+ isotropic/dominiontabs dojos against Pokemon's
    single contrastive dojo).
  - With alpha > 0, huge dojos crowd out small ones (contrastive.mtg has
    3.85M train decks, a Dominion card-rate dojo about 130 cards).

  Fix: first sample a game (uniform, or temperature over the game's total
  data), then a dojo within that game (temperature over dojo size). This
  is the multilingual-model recipe applied twice, with games standing in
  for languages. See Arivazhagan et al. 2019, "Massively Multilingual
  Neural Machine Translation in the Wild", and Conneau et al. 2020,
  XLM-R, alpha = 0.3.

  Needs a game per dojo (the catalog recipes know it). The table diet
  (`rule: table`, `src/training/diet/README.md`, built 2026-10-09) already
  does this when the per-game sub-tables are written by hand, and already
  drops saturated dojos within their sub-table and an emptied sub-table
  as a whole. What remains is a `group_by: game` option on a `dojos:` row
  that builds one sub-table per game from the catalog.
- [ ] **Generate more metrics only where they pay off.** A few more 17lands
  sets (game and draft) via `scripts/run_metrics.py`; Play-Gwent and FaB
  decklists still need metrics. Defer replay data and Dominion (no raw data
  or binder on disk).
- [ ] **Augmentation tally overcounts on some mask dojos.** On a mask
  dojo whose target is also a row of its game's mask table (e.g.
  `gwent_one.faction_mask`, `spire_codex.color_mask`), that row only
  re-masks the target, so up to half the draws do nothing yet count as
  changed in the tally. Per-dojo mask tables would fix it if it matters.
- [ ] **Experiment: subsample common cards in contrastive pairs.**
  `SingleCardPairConstructor` (`src/dojos/contrastive/styles/single_card.py`)
  samples from a deck's full card multiset, so base cards (basic lands,
  Copper/Estate/Province) fill many positive pairs. They are low-signal
  but not worthless, so the default stays unchanged. Measured 2026-09-30
  on 3,000 decks per game:
  - Dominion: cards in >50% of decks fill 57% of slots, so only ~19% of
    2-card positive pairs have no such card.
  - MTG (17lands): basic lands fill ~20% of slots.
  - Gwent, Flesh and Blood, Slay the Spire 2 and Pokemon: negligible.

  Proposed fix, as an ablation: keep each card with probability
  `min(1, sqrt(t / n))`, where `n` is the card's share of that game's
  decks (document frequency, computed from the deck box). This is
  word2vec's frequent-word subsampling (Mikolov et al. 2013), which
  item2vec (Barkan & Koenigstein 2016) applied to unordered item sets.
  One knob replaces a per-game list of "basic" cards:
  - `t = inf`: no change (the baseline).
  - a moderate `t`: common cards are sampled less.
  - a tiny `t`: common cards are nearly always skipped.

  Optional extra arm: logQ correction of in-batch negatives (subtract the
  log sampling frequency from the logits; Yi et al. 2019). Until this
  runs, give Dominion's contrastive dojo a low weight in a mixed diet.

  **Knob built (2026-10-01, T5); the ablation itself has not run yet.**
  `staple_subsampling: {contrastive.dominion: 0.1}` in a run config sets
  `t`; a dojo left out keeps `t = inf`. See
  `src/dojos/contrastive/staple_subsampling.py`. Document frequency comes
  from 20,000 TRAIN decks, cached under `data/splits/contrastive/`. A deck
  thinned below `items_per_deck` is skipped. Measured on 3,000 Dominion
  TEST decks, as the share of 2-card positive pairs with at least
  one staple (df > 0.5): t = inf 79.8%, 0.3 66.3%, 0.1 53.9%, 0.03 42.5%,
  0.01 42.2% (98.8% of decks kept). It levels off near 42% because decks
  hold many staple copies. Suggested arms: inf, 0.1, 0.01. Every
  contrastive style takes the knob (the multi-card ones through
  `SliceSampler`, `pair_constructor.py`).

## Training driver

- [ ] **Checkpoint size and contents.** Only the best checkpoint per
  phase plus `latest/` are kept, but each holds the frozen LM too (~1.2
  GB, twice: `state.pt` and `encoder.pt`). Each checkpoint's manifest
  stores only `repr(plan)`; the run config is recorded once, as the run
  directory's `run_config.yaml`.
- [ ] **Set `max_batch_cost` sensibly.** It counts cards, not tokens, and a
  40-card deck counts as 40. Start small (~32) and raise it while watching
  VRAM.
- [x] **Decide about resume.** Built 2026-12-31: warm resume from
  `latest/` (`scripts/run_resident_training.py <run>/run_config.yaml
  --resume`; src/training/resident/README.md, `trainer_state.py`).
  Left out: the runway engine (its dojo heads' optimizer state follows
  units between tiers; `RunwayEngine.load_head_state` refuses), exact
  data order, and the generators' states (they restart from the seed).
- [ ] **Learn pre-norm vs post-norm** (`group_attention.norm_first`).
  Defaulted to pre-norm (`true`): LayerNorm before attention and the
  feed-forward block rather than after, the usual choice now because it
  trains stably without a learning-rate warmup (the trainer has one only
  when a phase sets `lr_schedule:`). torch's own default is post-norm. Read up on it, or ask for an
  explanation, and decide whether it deserves an ablation.
- [ ] **Log training loss per round, per dojo.** Without it, a dojo whose
  VALIDATION is worse than the mean predictor can't be told apart as
  overfitting or as a TRAIN/VALIDATION label shift (2026-10-11_model_by_diet_r2,
  Corrections).

## Resident trainer

- [ ] **Mixed steps: speed work (2026-12-29).** The parity pilot
  (experiments/2026-12-29_step_program_parity, open as the speed work's
  record) found mixed graph steps beat the runway on validation loss at
  equal wall time on two seeds, so the refactor stays; they run at 0.25x
  the runway's throughput at B 1,024 (27.5 vs 6.8 ms a step). The
  profile there splits a step's host time: composing 43% (the host
  planner and chunk mods inside the feeds' draws), graph replay 37%
  (the host waits in `replay` for the GPU), the step ledger ~11%. Step
  time is mostly fixed cost (B 4,096: 46 ms, 0.59x the runway's cards/s).
  Candidates, roughly by gain for the work:
  - overlap composing step n+1 with step n's replay (a planner thread or
    process; up to ~10 ms of ~28);
  - ~~vectorize the ledger's per-dojo device counters~~ (built 2026-12-29,
    `StepLedger.record_steps`); its one-dojo path (`record_step`, the
    runway's) now runs the same ~20 small ops and a scan. Measure: one
    runway arm at the parity config, 3 rounds, at 13b9e24 against a
    `git worktree` of its parent 91dc3f8 (training wall per round); if
    slower beyond the noise, give `record_steps` a one-row path (the
    scalar run-wide update, no scan) inside the same method;
  - **next (GPU): profile the mixed step's GPU time by kernel and by
    head bank.** The 2026-12-30 spike (parity notebook) found the graph
    runs ~23.6 ms of a 26.6 ms step at B 1,024, and the step barely grows
    from B 512 (25.9 ms): a large fixed GPU cost per step, likely many
    small kernels (18 head banks, the encoder). One torch.profiler pass
    over a few eager mixed steps (pilot config), kernels grouped by
    encoder, each bank, the optimizers and the ledger; then a graph
    replay's total against the eager sum. Decides which dedup tier in
    `plans/head_bank_dedup_options.md` pays, and whether the encoder or
    optimizer launches dominate instead. **Harness built 2026-12-30**:
    named ranges in the step program (`step_ranges.py`) and
    `scripts/profile_step.py` (eager steps through the trainer; writes
    ranges.csv, top.csv, steps.csv, trace.json). The GPU run, on the
    pilot config (its round of 500 holds the window; a few minutes):
    `PYTHONPATH=. python scripts/profile_step.py
    experiments/2026-12-29_step_program_parity/configs/mixed_graph.yaml
    --warmup 20 --steps 10 --out data/profiles/mixed_graph_gpu`.
    CPU op counts (2026-12-30, the pilot config cut to FaB, Hearthstone
    and Dominion, 13 banks, B 1,024; `data/profiles/parity_cpu/`): ~4,430
    leaf ATen ops a step: backward 1,026, the graded banks 1,565 (85-290
    each), BankAdamW 782, compose 431, clip 167, loss 103, ledger 93,
    tallies 78, encoder forward 69, encoder AdamW 69 (fused), assemble
    49. Leaf ops count views and allocations too (`aten::empty`,
    `as_strided`), so they overstate launches. Eager grades only the
    banks with lessons (0.2-1.0 calls a step here); the graph grades
    all 18, so read the bank rows per call.
    **GPU run (2026-12-30), full pilot config, eager, 10 steps
    (`data/profiles/gpu_base`, `gpu_padded`):** on this Windows ROCm
    build the profiler records no device kernels (the trace has CPU
    events only; FunctionEvent.kernels hold op-named entries, nested
    ops counted again), so its kernel and device-ms columns are not
    GPU time; the ranges and leaf-op counts hold. Ops a step: 4,275
    (17 banks graded), 3,300 with `pad_head_banks` (11): grade 1,366 ->
    1,124, backward 1,273 -> 972, BankAdamW 625 -> 391. GPU time per
    range needs another method (CUDA events per range in graph-sized
    pieces, or a Linux ROCm profiler).
    **Graph-mode timing, one round, same session** (spike_real.py
    timing; `experiments/2026-12-29_step_program_parity/results/
    timing_*_1230.json`): base 27.2 ms a step (graph GPU 24.4 ms),
    `pad_head_banks` 23.5 ms (GPU 21.5 ms): **-14% a step**; round-0
    diet loss 0.807 vs 0.796 (one seed, within the runway-scale
    drift). **Batched BankAdamW built (f73ed73):** flat per-bank state,
    one pass per bank, bitwise equal to the per-parameter update.
    Timing, same method (`results/timing_*_adamw.json`): base 27.2 ->
    25.7 ms (-5.5%), padded 23.5 -> 23.0 ms (-1.8%); both together
    27.2 -> 23.0 ms (-15%) against the morning's base; round-0 diet
    loss 0.802 / 0.793 (the run is not deterministic at a fixed seed).
    The host now spends ~18 ms a step outside replay and the graph
    ~21 ms on the GPU: the two are close, so host-side cuts (composing,
    `plans/compose_ahead.md`) start to matter again;
  - compose step n+1 while step n replays: `plans/compose_ahead.md`
    (on hold 2026-12-30: the step is near GPU-bound, ≤ ~3 ms to gain;
    thread_local capture and GIL release verified);
  - fewer head banks: options in `plans/head_bank_dedup_options.md`;
  - cheaper composing (planner and chunk mods per example);
  - fewer head banks (the item below);
  - the room the shares waste (0.59 examples a card vs 0.67; the two
    watch items below).
- [ ] **Large-run config (2026-12-31, experiments/2026-12-31_large_run_config_sweep,
  concluded).** The first large mixed-graph run uses B 2,048
  (`run.step_budget: 2048`, `run.slot_budget: 65536`) with
  `step.pad_head_banks: true` and the learning rates unchanged (encoder
  3e-4, heads 3e-3): 28.3 ms a step, 72k cards/s, 9.2 GiB reserved.
  Merging pools a merged bank's lesson budgets (`lesson_budgets.py`, per
  head shape), so metric dojos grade ~21% more examples a step: give
  each member its own budget inside the merged block to make merging a
  pure speed knob (then recheck the loss). Tick when the large run's
  config is written.
- [ ] **VRAM probe is not conservative for mixed steps at large B
  (2026-12-29).** In the parity notebook's batch-size survey, B 4,096
  peaked at 17.20 GiB reserved on a 15.98 GiB device against the probe's
  worst case of 15.24 GiB, and evaluation slowed 3x (probably shared
  system memory). The probe measures a runway step; make it measure the
  program engine's step (mixed shares, the captured graph, the scoring
  set) when `run.engine` is program. Until then the trainer stops a run
  past the device's memory (`DeviceMemoryOverrun`, built 2026-12-29). A
  rerun at B 4,096 passed every training window and stopped at round
  0's end: the spill comes from validation and scoring run while the
  graph's pool is held, so the probe must measure both together. Open
  design question (for the architect session): a synthetic full-shape
  `StepInput` valid for every grader, or a probe after the first real
  window. Deferred (user, 2026-12-30): the next large test runs at B
  2,048 (peak 9.12 GiB reserved of 15.98 in the parity survey), under
  the existing stop guard; fix the probe before going past ~B 3,000.
- [ ] **Standardize dojo head shapes (performance, later; 2026-12-28).**
  The step program keeps one head bank per head shape (grader class,
  reduction, hidden, output size) and grades every bank in a captured
  step, so step cost grows with the number of distinct shapes. The
  shake-out config has 18. Fewer shapes means fewer, larger batched
  matmuls: standardize `hidden` per grader class and pad or mask output
  widths where a class allows it (plans/archive/step_program.md, "Head banks: one
  per head shape"). Measure against the step-5 benchmark first.
- [ ] **Mixed steps: examples wider than their share (watch, then
  brainstorm; 2026-12-29).** A `reserved_shares` draw may take B / k
  cards and P / k slots; a first example past that is admitted past its
  share (one example at most) and logged as a WARNING by `StepBuilder`
  ("passed this add's share"). Count those warnings on real runs (which
  dojos, how wide) before choosing a fix: shares floored at a dojo's
  widest example, fewer draws per step for deck dojos, or slicing wide
  decks.
- [ ] **Mixed steps: lesson blocks under the window's shares (watch;
  2026-12-29).** Blocks are sized at assembly from each phase's whole
  diet; a window training fewer dojos draws each more often, so a block
  fills before the step's cards. `ReservedShares` counts those steps
  (`underfilled_steps`) and warns at the 1st, 2nd, 4th, ... Exact sizing
  is due with graph mode (fixed blocks, every bank graded): size per
  window, or from the smallest active subset.
  The count takes any full block with a card left, so a step a few cards
  short of B counts too: read the warnings' cards-left before concluding.
  On the first mixed GPU run, note host and device memory: scoring adds a
  second pinned slot and device set (B lessons a block).
- [ ] **Scoring steps as their own workflow (later; 2026-12-29).**
  VALIDATION and TEST steps already use their own step shape (B lessons a
  block, one dojo a step, no diet shares, no backward, no mods). A later
  step: relaxed mixing for scoring (several dojos' scoring passes
  sharing a step, serving from its cards) where scores stay independent
  of what shares the step.

Folded from `plans/archive/resident_training.md` and
`plans/archive/resident_v2_todo.md` (2026-12-20); the built trainer is in
`src/training/resident/README.md`.

- [ ] **Diet shares across windows.** Inside a window the diet sampler
  renormalizes over the resident dojos. Across windows,
  `ExhaustionRotation` gives each dojo `passes` x its TRAIN examples,
  which is an example-proportional diet whatever the phase's diet rule
  says. Its queue also stops at a dojo that does not fit yet, so the
  window stays under-filled until it does. Decide whether the rotation
  should follow the diet rule's shares (for example, enter the dojo
  furthest behind its share) once a run depends on it.
- [ ] **Rotation stalls on uneven dojo sizes: needs an architect
  session** (found by `experiments/2026-12-23_resident_v2_shakeout`, run
  a6b_rotate, 2026-12-24). With `ExhaustionRotation` at passes 1 and a
  4,700 MiB budget, the first window held 7 deck dojos and shrank to 5
  as small dojos finished. No waiting dojo was let in, the step was
  starved of plans 41% of the time, and ~145 dojos never trained. A window
  waits on its largest dojo (MTG decks 7.2M, Slay the Spire 2 6.0M).
  Today's corpus (~2.2 GiB of units) fits in one window, so nothing
  rotates at the default budget and this blocks nothing yet. Options to
  weigh, not chosen:
  - let a waiting dojo in when one leaves the window;
  - rotate on a step or time quota instead of on exhaustion;
  - split the big dojos into data slices (the StageManager vision's
    windows of dojos + data slices).
  Discuss with the `architect` before building. Deferred by the user on
  2026-12-24: no heavy design review while they are away. Also keep a
  forced-small-budget run as a regression test of the swap path. A
  transfer in that run logged a negative duration (-436 ms) that still
  needs a look.
- [ ] **Validation windows chosen by a policy** (a resident dojo trading
  its TRAIN slice for its VALIDATION data) in place of the sweep's
  first-fit packing. Open until a run needs it.
- [ ] **Shared deck tables under slicing.** Today the shared table stays
  whole and each dojo's usable deck ids are sliced. Slicing the table
  itself (MTG's is 728 MiB) is open if it stops fitting.
- [ ] **Best-checkpoint rule.** A selection metric may replace the
  sweep's mean normalized VALIDATION loss; sweeps would then stay as
  monitoring. Which scalar to use is an experiment ("Selection
  statistic beyond trained-game deck AUC", `experiments/TODO.md`).
- [ ] **`GameEmbeddingScorer` embeds every row of X**, TEST-tier rows
  included, though they are never scored: wasted work about the size of
  the TEST tier. Goes away once round scoring runs as a planned dojo over
  a fixed card list (`plans/step_planner.md`).
- [ ] **The deck-AUC working memory** (about 0.2 GB at 512 decks) sits in
  the activation reserve rather than being counted on its own.
- [ ] **Review `src/utils/device_copy.to_device` once the active plans
  are finished** (step planner, packed slots, chunk forest). On this
  ROCm build a non-blocking copy from pageable or non-contiguous memory
  still waits for the GPU (`experiments/2026-12-21_step_path_profile`).
  The step path no longer uses it (task data goes through
  `src/utils/task_staging.py`, 3c), so it was left general and its docs
  name the wait. Then decide: make it refuse such a source on a GPU, pin
  for its callers, or retire it in favour of the staging, depending on
  which callers are left.
- [x] **Watch for a stale bay read under GPU contention.** (Fixed in
  the tests 2026-12-23, see the last paragraph.) Seen once,
  2026-12-22, during a full `check.sh` in the middle of step planner 3c:
  `test_step_copies.py::test_the_compute_stream_reads_the_copied_bay`
  read 4,096 instead of 1,536, as if the compute stream read the device
  set before the side-stream copy landed. Another test worker was
  holding the GPU in a minutes-long spin at the time (a test-helper bug,
  since fixed). Could not reproduce it while trying to fix it: 5 runs
  alone, 4 beside a GPU hog, and later full runs passed. Development was
  mid-slice, so a later change may have fixed it without our knowing.
  If it recurs, suspect the cross-stream event wait in `SideStepCopies`
  under contention on this ROCm build before the test, since the
  trainer depends on the same wait.
  Seen again 2026-12-22 (MaskedFields wildcard paths slice, which touches
  no stream code): a full `check.sh` failed
  `test_transfer_stream.py::TestSideStream::test_a_boundary_copy_lands_before_compute_reads_it`,
  another side-stream copy read before its wait; it passed 3/3 alone and
  the file passed 8/8. Two sightings in different tests now point at the
  wait under full-suite load, not at either test.
  Seen a third time 2026-12-23 (packed slots step 1, which adds
  `card_offsets` to the copied fields but leaves the streams and events
  alone): the first test again, in two of three full runs (one a plain
  `pytest -n 8`, one `check.sh`). It passed 15/15 alone, its file and
  the resident training files passed under `-n 8`, and
  `test_side_copies_train_like_blocking_copies` passed. Three sightings
  in a week make this worth a look before the next long GPU run.
  Fourth sighting 2026-12-23 (packed slots step 2a, which touches no
  stream or event): the same test, the same 4,096. Likely cause, not yet
  proven: 4,096 is 2.0 x 2,048 slots, and 2.0 is the bay
  `_spun_set_reused` copies while a GPU spin holds the device. Every
  test builds its own `SideStepCopies` (its own stream and device sets)
  and drops them without waiting, so a set freed with its copy still in
  flight goes back to the caching allocator and can become the next
  test's set, where the old copy lands over the new one. A run keeps its
  sets for life (`step_copies.py`, no `record_stream` needed), so that
  path is the tests' alone. Next: synchronize at the end of every GPU
  copy test, then several full-suite runs; if it still shows, it is a
  real ordering bug and blocks long runs.
  Done 2026-12-23: `tests/conftest.py` synchronizes the GPU after every
  test that used it. Three full `pytest -n 8` runs after it were clean
  (7,538 passed each, the timing-based sync-free tests too), where the
  same day's runs before it had failed in four of five. Reopen if a
  stale read is ever seen again.
- [ ] **Plan in a separate process: a `ProcessRunway`.** A second
  implementation of the `Runway` protocol (beside `ThreadedRunway` and
  `InlineRunway`) whose planner runs in its own process and fills bays
  in shared pinned memory, so it shares no GIL with the training thread.
  Measured without building it: a planner-only process beside an inline
  training run cost the training thread 0.64 ms of host time per step,
  against 1.87 ms for the planner thread, so about two thirds of the gap
  goes away (`experiments/2026-12-22_planner_contention`, step 4). That
  twin planned 1.6x as often as needed and held its own CUDA context, so
  a real one should do at least as well. Design points for an architect
  session:
  - no CUDA context in the planner process: it plans into host memory,
    and the training process makes the copy and owns the events;
  - drafter views (`send_views`) and the bay states cross the process
    boundary;
  - start-up and shutdown, and the extra RAM a second interpreter takes.
  Not on the critical path: the threaded runway works; this is
  throughput.
- [ ] **Make planning cheaper per row.** Planning costs ~2.65 ms per
  plan plus ~2.6 us per row (B 512 / 1,024 / 2,048: 3.96 / 5.29 / 7.91
  ms), and at B 1,024 the planner is late on 3-5% of takes. Batching
  several plans at once only shares the first part (~3.2 ms a plan for
  5 at a time), so the per-row path needs work: fewer and larger numpy
  calls, vectorized or device-side mods. While the planner is a thread,
  the switch interval stays at 5 ms (at 0.5 ms the training thread's
  host time per step was 0.34 ms higher and wall 8% longer;
  `experiments/2026-12-22_planner_contention`). A `ProcessRunway`
  (above) makes the interval moot.
- [ ] **One step for several dojos.** Today a bay serves one dojo per
  step, a deliberate first prototype; the goal is one bay shared by all
  the dojos in a step (`plans/batch_routing_vision.md`). The task
  staging is already one run-wide ring rather than per-dojo buffers. With
  several consumers, a slot holds every dojo's task for that step, and
  "one staging step per `loss_of`" becomes one per training step.
- [ ] **V2 items outside the active plans** (`plans/batch_routing_vision.md`
  is the direction):
  - a grouped live path (`ChunkedCardModel.embed_groups`), added when
    evaluation needs it; `embed(cards)` stays the isolated view;
  - packed variable-length group attention, if B grows far past 1,024
    (today it is one `[B, B]` bias; the score matrix kept for backward
    is about 16 MB per layer at 4 heads in fp32);
  - X larger than VRAM: X becomes a StageManager unit, with its rows
    remapped for the dojos' tables. Until then all of X stays resident.
- [ ] **Packed slots: what is left** (`plans/archive/packed_slots.md`,
  built 2026-12-23):
  - measure the VRAM probe at a real config's shapes (`--check` on
    `configs/resident_v2/scale_full.yaml`, now at `slot_budget: 24576`); the
    resident_v2 configs name a whitening stats file
    (`data/whitening/modernbert_tokens_holdout_seed0.pt`) that is not on
    disk, so fit it first;
  - the chunk self-attention reader (its own plan) must work on packed
    slots: variable-length attention over `card_offsets`, or a bucketed
    unpack inside the reader (a `[P, P]` block mask is too large). Its
    cost grows with each card's width squared, so it may bring back a
    per-card width cap, and the probe's even slot spread
    (`full_device_step`) is then no longer its worst case;
  - the default `run.expansion_reserve` (0.2), once depth experiments
    show how much expansion helps;
  - if profiling shows the host stage 2 too slow, see
    `plans/step_planner.md`, "Open".

## Later: dense contrastive lessons (2026-12-28, from the step program plan)

Not in this build. A deck is a rich source of positives and the whole
step is a pool of negatives; standard contrastive methods use both:
- whole-deck lessons with every in-deck pair positive (SupCon, Khosla
  et al. 2020, arXiv:2004.11362): a ragged layout or padding to a max
  k, and a SupCon grader over the same similarity matrix;
- a memory bank of negatives from earlier steps (MoCo, He et al. 2019,
  arXiv:1911.05722): head-bank state, like the temperature buffer;
- hard-negative weighting (Robinson et al. 2020, arXiv:2010.04592):
  grader-internal;
- cost guard: compute similarities once over the step's unique card
  rows and map lessons onto them by masks, so cost scales with unique
  cards, not reads.

## Binder mods

- [ ] **Check mod order at load time.** Reject a config whose
  `binder_mods` renames or moves keys (`key_case`, `flatten_keys`) while
  a dojo uses a mod that finds fields by name or path
  (`MaskTargetKeyMod`, `WeightedFieldMaskMod`, label extraction). Today
  this is only documented.
- [ ] **Deck mods in a bake.** Decide what a deck-level pipeline applied
  once to a deck box would mean. Only card mods for now.
- [ ] **Whitening, baselines and evaluation see clean cards.**
  `scripts/fit_whitening.py` and `scripts/survey_dojo_baselines.py` build
  `CardShelf()` without a run config, and `scripts/run_evaluation.py`
  loads `--binder_path`. Pointing evaluation at a saved bake works, but
  that file loads as a plain `CardBinder` with its own version.

## Housekeeping

- [ ] **Document the ROCm torch install in `requirements.txt`** (command in
  `Notes.md`). `scripts/check.sh` now runs every tool as
  `$PYTHON -m <tool>`, defaulting to the project `venv/`, and needs
  `pytest-xdist` (in `requirements-dev.txt`). On the Windows
  box, either install `requirements-dev.txt` into the ROCm venv and run
  `PYTHON=G:/Projects/venvs/tcg-rocm/Scripts/python.exe ./scripts/check.sh`,
  or make the project `venv/` the ROCm one. Decide which.
- [ ] **Flaky test under xdist** (seen once, 2026-12-05):
  `tests/dojos/file_managers/test_deck_split_index.py::TestCache::test_another_cache_format_is_a_miss[1]`
  passes 15/15 alone. Investigate if it recurs.
