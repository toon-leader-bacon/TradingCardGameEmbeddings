# TODO (resident training)

Open work on `ResidentTrainer`. The plan's Later list
(`plans/resident_training.md`) moves here when v1 closes out.

## Throughput

- [ ] **Capture each source's step as a CUDA (HIP) graph.** Planned and
  prototyped in `plans/graphed_steps.md` (stages A1-A3 done 2026-11-19:
  everything captures, graphed and eager runs are bitwise identical).
  Graphs give 1.6x at B = 512 and 1.2x at B = 1,024, but nothing at
  B >= 2,048, where the eager step is already GPU-bound; a replayed graph
  on this ROCm build carries ~0.6-1.2 ms of GPU time of its own. The batch
  size is now chosen (below), so this can resume at B = 1,024.

- **Batch size: B = 1,024** (`groups_per_batch: 512`, k = 2), chosen
  2026-11-19. A 60 s fixed-time check (MTG and Lorcana, decks and teacher
  neighbours, each source alone, 2 seeds, square-root lr scaling from
  3e-4 at B = 512) found every score within ~0.01 from B = 512 to 4,096,
  about the seed spread, small sources included. The eager step costs the
  same ~2.5 ms at 1,024 as at 512, so 1,024 doubles throughput (~400k
  cards/s) for free; larger B bought nothing measured. MTG teacher
  neighbours peaked at ~15 s and then declined in every arm, so serious
  runs need scoring during training and best-checkpoint selection.

- Built 2026-11-19 (eager): fused AdamW, cached batch-layout masks
  (`_layout_masks`), and a lean `info_nce_on_device` (no -inf, no
  `where` guards). Not worth it, measured 2026-11-17: `randint` slots
  (uniform weights only) and a scaled-`rand` single-neighbour pick
  (k = 2 only) save 1-2% and would fork the code paths the variant-weight
  and larger-k experiments need; `searchsorted` on a cached CDF instead
  of `multinomial` saves only 0.5%.

## Training signal and schedule

Not built; noted 2026-11-22 while designing the hyperparameter sweeps.

- [ ] **Deck cards at their real rate**: `build_deck_groups` drops each
  card's copy count, so a deck group is its distinct cards, each drawn
  equally. A sampler option to draw a deck's members in proportion to
  their copies (or 1 + ln copies, as the teacher's `CopyCountRule`
  offers) would test whether how often a card is played should shape
  its pairs.
- [ ] **Per-deck k: every valid member** (the human, 2026-11-22). Today
  one k is shared by a source, and a deck group with fewer than k
  visible distinct cards is dropped. Deck groups are small: the median
  is 9-27 TRAIN-visible distinct cards by game
  (`experiments/2026-11-22_resident_knob_sweeps`, Log, "Deck group
  sizes"). A dynamic k would take each deck's group whole, so one deck
  gives 13 members and another 9, and nothing is dropped. It needs a
  ragged batch: a variable number of cards per group in one step, and an
  InfoNCE / SupCon loss that masks by group rather than assuming k per
  group. A fixed card budget per batch (B cards) is the natural
  replacement for `groups_per_batch`. Worth building if the knob sweep
  shows larger k helps (the natural end point is the largest k each
  deck supports). The same applies to teacher stars.
- [ ] **A warmup-stable-decay schedule** (MiniCPM, arXiv:2404.06395) in
  `src/training/common/learning_rate_schedule.py` beside `constant` and
  `cosine`: a short decay from any stable-phase checkpoint, so one run
  gives scores at several budgets, and a plateau is told apart from the
  decay.

## Self pairs and misfits

Built 2026-11-20 (README, "Self pairs and misfits"). Default for the
serious run: `self_pairs` at DATA:self_pairs 8:1, in place of `misfits`
(checks and open questions: `experiments/TODO.md`, "Self-pair weight").

- [ ] **Count cards whose V texts are all identical**, per self-pair
  source: their positive pair teaches nothing. Today only per-slot
  `VariantTally` counts exist.
- [ ] **Self pairs inside deck/star batches** (a toggle on those kinds),
  if self pairs as their own source help.
- [ ] **A `--check` warning for a self-pair split with exactly one
  card**: every batch is that card alone (no negatives; loss and
  baseline 0).
- [ ] **A small NamedTuple for assembly's deferred derived sources**, if
  that path grows.
- [ ] **One shared frozen-split-masks helper** for `CardRows`
  (`_frozen_masks`) and `GameCoverage.__post_init__`, which repeat the
  copy, freeze and wrap steps.

## Per-round scoring

Built 2026-11-21 (README, "Per-round scoring").

- [ ] **Head-only checkpoints**: write only the trainable weights (the
  head) plus `model_spec.yaml`; `load_checkpoint_model` rebuilds the
  frozen stages from the spec. Cuts a checkpoint from 576 MB to a few MB,
  so round checkpoints are cheap in sweeps (and `score_encoders.py` loads
  heads only anyway).
- [ ] **Canonical-only X for scored held-out games**: assembly builds a
  TEST-tier held-out game's X with every `inputs:` recipe, but
  `RoundScorer` reads only slot 0, so (V-1)/V of that game's X is unused
  VRAM. Small for Gundam (~1,100 cards); worth it if a large game is
  ever held out at TEST.
- [ ] **A warning when no round ever writes `best/`** (the selection
  scalar absent every round, e.g. a label grouping with no TEST-tier
  rows).

