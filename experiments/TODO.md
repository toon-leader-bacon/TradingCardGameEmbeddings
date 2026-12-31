# Experiments TODO

Training experiments to run, roughly in order, plus ideas not yet
scheduled. Experiments already started have their own folder and
notebook, listed in [`README.md`](README.md). Code work an experiment
needs lives in the relevant container's `TODO.md` or a `plans/` file;
this list is about runs and comparisons.

## Fixed for every series unless an entry says otherwise

- Same seed and `HoldoutSpec` across all runs in a series.
- Equal step budget per run; saturation does not end a run early.
- **Gwent is held out** from every training diet (its contrastive and
  metric dojos alike), as the unseen game for evaluation. From
  2026-11-22 (resident series) **Gundam is held out too**, as a
  TEST-tier game scored during training; Gwent stays VALIDATION-tier,
  for final checks only.
  `cross_game.rarity_tier` is held out too: it is the intrinsic "medium"
  label set. About 10 more keys spread across games and cells are held
  out for extrinsic evaluation.
- Untrained single-card and multi-card models as controls.

## Series

- **1. Model × diet** ran as
  [2026-10-11_model_by_diet_r2](2026-10-11_model_by_diet_r2/NOTEBOOK.md)
  (concluded 2026-10-14; the first attempt,
  [2026-10-09_model_by_diet](2026-10-09_model_by_diet/NOTEBOOK.md), was
  halted). Its follow-ups are under "From model_by_diet_r2" below.
- [ ] **2. Contrastive styles against each other.** Single-card,
  cross-slice card match, slice match, missing card, odd one out
  (`src/dojos/README.md`, contrastive; more style ideas in `src/dojos/TODO.md`). Card in contexts is not an
  arm: it is an evaluation probe (`src/evaluation/TODO.md`).
- [ ] **3. Unfrozen ModernBERT.** Repeat the useful arms of series 1 with
  the language model trainable; needs VRAM measurement and likely
  gradient checkpointing (`src/encoder_model/TODO.md`).

- [ ] **Pooling and whitening** (code built: `model.pooling` / `model.enrichment`
  in `src/training/README.md`; stats from `scripts/fit_whitening.py`).
  Fixed-feature bar from the offline probe
  ([2026-10-10_pooling_probe](2026-10-10_pooling_probe/NOTEBOOK.md)): same-deck AUC ~0.65 (today's
  mean-pooled JSON: 0.54). Arms, all with the same text encoder, head
  and diet:

  | arm | enrichment | pooling | trained? |
  |---|---|---|---|
  | 1 | - | mean (today) | no |
  | 2 | token whitening | mean | no |
  | 3 | - | attention, 1 query | yes |
  | 4 | - | attention, 4-8 queries | yes |
  | 5 | - | transformer (1-2 layers) -> attention | yes |
  | 6 | token whitening | attention, 1 query | yes |
  | 7 | token whitening | attention, 4-8 queries | yes |
  | 8 | token whitening | transformer -> attention | yes |

  Arms 1-2 can be scored offline first (the 0.65 bar is pooled-vector
  whitening; token whitening is not yet measured). To
  decide: diet (contrastive + a few field dojos keeps TEST cheap),
  single- vs. multi-card model (single-card isolates pooling from the
  attention stack's offset), rounds, and the scoring (probe
  `--checkpoint` mode plus TEST loss). Report trainable parameter counts:
  multi-query concatenation widens the head's input.

  **Pilot 2026-10-10** (multi-card, reduced mixed diet, 3 x 1000 steps,
  4 queries; notebook
  [2026-10-10_pooling_pilot](2026-10-10_pooling_pilot/NOTEBOOK.md)): arms 1-4, 6, 7 done; arm 5
  trained but not probed (the probe exhausted system memory twice); arm
  8 not run. Whitening is what moves contrastive off chance (0.81-0.86
  vs 1.00) and lifts deck AUC (0.66-0.70 vs 0.53-0.56); trainable
  pooling adds little on top. Unwhitened 4-query attention alone keeps
  numeric fields (R^2 0.57). Next: arms 5 and 8, then raw + whitened
  tokens (root `TODO.md`).

## From model_by_diet_r2 (concluded 2026-10-14)

[Notebook](2026-10-11_model_by_diet_r2/NOTEBOOK.md), Conclusions.
Premises for the next suite (one seed, so pilot strength):
- metric-only training on a trainable encoder collapses the embedding;
- contrastive is the pre-training direction, but it trades card-text
  fields for deck structure;
- no trained cell met the bar.

The reference encoder is the head-free frozen whitened mean. The trained
pilot default is `single_mixed`.

The goal (human, 2026-10-14): useful embeddings, judged by the
evaluation module, with transfer to unseen cards and games as a major
goal. Field recovery is a nice-to-have. **First decide which evaluation
metrics count as "useful"**: fields that bear on card use, not every
recoverable field.

Evaluation gaps to close first (minutes each, on existing checkpoints and
the feature cache):
- [ ] The frozen whitened mean as an encoder in the held-out and Gwent
  fresh heads and in the intrinsic suite. It was never measured there.
- [ ] Held-out fresh heads on control seeds 1-2 and 2+ head seeds, with
  paired differences against the control mean.
- [ ] A longer head budget for the deck dojos and the four dojos no
  encoder learned. About half the held-out heads peaked in the last of 6 rounds at 3,000 steps.

Proposed experiments:
- [ ] **A. A head that keeps the frozen features.**
  - First, an offline probe of untrained variants: a linear projection, a
    residual skip or a concatenation of the frozen feature, 512/768 wide,
    no output LayerNorm.
  - Then a contrastive pilot, with an anti-collapse term (VICReg, or
    uniformity) as an option.
  - The idea: the contrastive part learns deck structure, and the frozen
    part keeps the text.
  - A learned variant (human, 2026-10-14): an attention head over both
    the whitened text embedding and a contrastive-trained refinement of
    it, instead of a fixed skip or concatenation.
  - **Next experiment** (agreed 2026-11-26). The knob sweeps
    ([2026-11-22_resident_knob_sweeps](2026-11-22_resident_knob_sweeps/NOTEBOOK.md),
    Conclusions, finding 1) found every trained resident head below the
    frozen mean on Gwent (deck AUC 0.578-0.600 against 0.632; faction
    0.48-0.61 against 0.846) and on rarity-tier recovery in the trained
    games (lift over majority +0.026 to +0.169 against +0.300), while
    trained-game deck AUC rose from 0.661 to 0.90. Much of the Gwent
    deck-AUC loss is already there in the untrained head (0.597; trained
    base 0.593), so the random head itself discards information; training
    then costs more label information (rarity lift: untrained +0.176,
    base +0.078). A skip or concatenation addresses both. Cheapest first step,
    no training: concatenate the frozen mean with a trained head's output
    (for example width1024_depth12's `latest/`) and score both measures.
    Options after that: a skip path from the frozen features to the
    output; a penalty keeping the head's similarity structure close to
    the frozen one (CKA, Kornblith et al., arXiv:1905.00414); more self
    pairs (they kept the most label information among the knobs). Select
    with the statistic below, not trained-game AUC alone.
    *Update 2026-11-27:* the cheapest first step is done
    ([transfer_metrics](2026-11-26_transfer_metrics/NOTEBOOK.md), E4 and
    E1, Phase 3): equal-weight frozen ⊕ head concatenations are level
    with or slightly above the frozen mean on Gwent's deck tasks while
    keeping about half the trained-game gain; shallow head taps similar
    with less gain kept. The similarity-structure penalty and weighted
    blends are being tested in
    [transfer_levers](2026-11-27_transfer_levers/NOTEBOOK.md) (arms A, W).
- [ ] **B. Curriculum (multi-stage diet).** Contrastive pre-training, then (i) metric heads on
  the frozen encoder, (ii) a full metric fine-tune, (iii) mixed from the
  start, at equal steps.
- [ ] **C. Why metric training collapses.** Smaller heads; per-card
  against run- and deck-level metric dojos, trained separately.
- [ ] **D. Train from cached frozen features**, for throughput. The
  cache is built and its cheap half measured in
  [2026-10-21_cache_shakeout](2026-10-21_cache_shakeout/NOTEBOOK.md)
  (awaiting review): cached vs uncached TEST losses differ by a median
  0.032, under the 0.056 seed-only gap; TEST passes run 10-12x faster,
  steps only 1.21x (default mods leave most texts uncacheable). Open:
  the review, and a full-length cached run against an uncached one.
- [ ] **E. Seeds** of `single_contrastive`, `multi_contrastive` and
  `single_mixed`, before any model or diet ranking is trusted.
- [ ] **F. A finite pool of augmentations (offline augmentation).**
  Instead of a fresh random seed for noise mods (key shuffle, random key
  mask) on every draw, each card gets one of K fixed seeds. Noise mods
  then become cacheable: K text versions per card, each encoded once
  (`plans/archive/frozen_feature_cache.md`). The question: how small can K be
  before the regularization benefit is lost? Arms: K = 1, 2, 4, 8, 16
  against fresh-per-draw and against mods off, same diet and steps.
  The code is built: D's cache, and bounded variants in the three
  card-field mods (`{kind: ..., variants: N}`,
  `src/dojos/mods/variant_seeds.py`); `src/dojos/TODO.md` has the
  follow-ups.
- [ ] Contrastive-only at 10k steps, to separate "metric hurts" from
  "mixed gets half the contrastive steps".
- [ ] Probe the per-round checkpoints: is the trade between deck AUC and
  linear-cls monotone over training?
- [ ] Centered-cosine deck AUC and nearest-centroid, to separate offset
  from collapse. The code is built (2026-12-03): `run_evaluation.py`
  writes them under `intrinsic/<encoder>.centered/`, and
  `CenteredEmbeddingTable` centers any table for a script of its own.
- [ ] How deck splits interact across dojos built from the same source
  (contrastive decks against FaB hero-from-deck VALIDATION decks), before
  deck-level results are read as transfer.

## Ablations, when a series raises the question

- [ ] Contrastive share of the mixed diet (e.g. 25 / 50 / 75%).
- [ ] Game balance: today's per-dojo diet vs. a per-game two-level diet
  (`src/training/TODO.md`).
- [ ] MSE vs. Huber regression loss (`src/training/TODO.md`).
- [ ] Staple subsampling in contrastive pairs, arms t = inf / 0.1 / 0.01
  (`src/training/TODO.md`).
- [ ] Curriculum: a contrastive phase, then a metric-dojo phase, against
  the mixed diet.

## Ideas, not yet scheduled

Each idea is marked config-only or code. When one is picked up, it
moves to an ablation above or to a series, and any code it needs moves
to the relevant `TODO.md`.

### What the runs so far show

From the first `multi_mixed` run (archived in
[2026-10-09_model_by_diet](2026-10-09_model_by_diet/NOTEBOOK.md)) and the
LayerNorm + `encoder_lr` pilot ([2026-10-10_lr_pilot](2026-10-10_lr_pilot/NOTEBOOK.md)):

- **Most metric heads barely train.** One optimizer step trains one
  batch from one dojo. With 149 trained dojos and the 50/50 diet
  (metric dojos weighted by TRAIN count ** 0.3), steps per dojo per
  1,000-step round:

  | steps per round | dojos |
  |---|---|
  | < 1 | 41 |
  | 1-3 | 42 |
  | 3-10 | 31 |
  | >= 10 | 35 |

  A dojo with a 0.09% share gets about 18 steps in a 20,000-step run.
  Its head (~130k parameters) stays close to its initialization. Its
  TEST loss then mostly measures head noise, and its gradients reach the
  encoder through a near-random head.
- **Adam on a rarely stepped head is close to sign descent.** With bias
  correction, Adam's first steps move every weight by about `lr`,
  whatever the gradient size. A head stepped a few dozen times never
  leaves that regime, so `head_lr` 1e-3 is in effect a fixed 1e-3 step
  per weight each time the head is visited.
- **The embedding scale mattered most.** Without a norm, about 90% of
  each card embedding was one direction shared by all cards, with norm
  60-124. Metric TEST loss swung between 1.5x and 2.5x the mean
  predictor, and 17-42 dojos were above 5x every round. A final
  LayerNorm (no gain, no bias) fixed the scale. Round 0 of the pilot:
  median 1.13x and no dojo above 5x.
- **...but one shared offset still dominates.** Frozen ModernBERT is
  anisotropic: mean-pooled features of cards from five games are at cos
  ~0.98. Once mean-centered they carry real structure (same-game cos
  0.31 vs cross-game -0.15), and by round 1 of the pilot the trained head
  has sharpened it (same-game 0.54). The multi-card attention stack then
  adds a large constant vector: final cos 0.999, with the card-specific
  part 0.40 of norm 16. Metric heads don't care about a constant offset;
  cosine-based contrastive losses do, and every contrastive dojo sits at
  chance. Details: [2026-10-10_lr_pilot](2026-10-10_lr_pilot/NOTEBOOK.md).
- **TEST is expensive.** About 14 of each round's ~37 minutes go to
  scoring all 162 dojos on 128 examples each.

### The shared offset and the contrastive dojos

- **Center the frozen features** (code, small). ModernBERT is frozen, so
  its mean pooled vector over the card binder is a constant: compute it
  once and subtract it (optionally whiten, "all-but-the-top") before the
  head. Removes the anisotropy at the source. **Built** as token
  whitening (`model.enrichment`, before pooling) and measured in the
  pooling pilot; whitening the pooled vector instead is still open
  (`src/encoder_model/TODO.md`).
- **Center before the cosine** (config-only now: built 2026-12-03,
  `contrastive: {centering: batch}` or `running`). Subtract the batch
  mean (or a running mean, as DINO does) from the embeddings inside the
  contrastive losses, so a shared offset added later (the attention
  stack's) cannot hide card differences from them. InfoNCE styles only
  (not odd one out). Not yet tried in a run.
- **Learnable contrastive temperature** (config-only now: built
  2026-12-03, `contrastive: {learnable_temperature: true}`). CLIP's
  `logit_scale`: the loss can sharpen itself when cosines are bunched.
  One per contrastive dojo, trained at the head learning rate. Not yet
  tried in a run.
- **Track geometry every round** (code, small). Log raw and centered
  cos, same-game vs. cross-game, over a fixed card set at each TEST pass.
  The measurement is built as `EmbeddingGeometry`
  (`src/evaluation/intrinsic/embedding_geometry.py`, on an embedding
  table); calling it from the trainer each round waits on the dojo
  refactor.

### Getting more steps to each head

- **Head warm-up phase** (config-only). A first phase with
  `encoder_trainable: false` trains the heads alone, maybe for a few
  thousand steps; then the joint phase. The encoder's first gradients
  then come through heads that already fit something. The warm-up
  steps are cheaper too, since they skip the encoder's backward pass.
  This is the linear-probe-then-fine-tune (LP-FT) idea.
- **More steps per round** (config-only). This does not change any
  dojo's share of steps. It gives more steps between TEST passes, so:
  - less of the run goes to TEST: with 5,000-step rounds, about 14 of
    ~130 minutes instead of 14 of 37;
  - each per-round change in TEST loss reflects more training;
  - the saturation tracker makes fewer, coarser decisions.

  On a fixed budget, the total steps a head gets depends on its share,
  not on round length. Giving a head more training means more total
  steps, a bigger share, or fewer dojos sharing the budget.
- **Flatter metric diet** (config-only). `within: {rule: temperature,
  alpha: 0}` makes the metric half uniform: about 4 steps per dojo per
  round, instead of 0.9-31. A per-dojo floor would need code
  (`src/training/diet/table_diet.py`).
- **Fewer metric dojos per run** (config-only). Drop near-duplicates,
  such as the per-card run statistics that both `sts2_runs` and `sts_gg`
  have, or rotate subsets of dojos across phases.
- **Several dojos per optimizer step** (code). Accumulate gradients
  from k dojos' batches before one step. Every step then touches k
  heads, and each encoder update averages over k tasks instead of
  jumping between tasks. This is standard multi-task practice. It costs
  k forward/backward passes per step (`src/training/trainer.py`,
  `_take_step`).

### Head resets

- **Reset decoder heads occasionally** (code, small). Re-initialize
  every head, and its Adam state, every N rounds or once before the
  final rounds. Why it could help:
  - Heads fitted to an older encoder can pin the encoder in place, and
    fresh heads remove that pull (cf. "primacy bias" / plasticity loss
    in RL, where periodic head resets help).
  - The TEST loss right after a reset shows what the encoder alone
    carries, as the held-out dojos do today.

  The risk is junk gradients reaching the encoder right after a reset.
  To avoid that, follow each reset with a short heads-only stretch, like
  the warm-up phase above. Possible config: a phase flag
  `reset_heads: true`, or `reset_heads_every_rounds: N`.

### Curriculum: easy to hard

- **Start with easier dojos, move to harder ones** (config-only with
  hand-picked phases; code for a diet that shifts gradually). Likely a
  series 2 or 3 experiment. A possible order:
  1. contrastive dojos and single-card field masks and regressions
     (cost, type, rarity: readable straight off the card text);
  2. single-card play statistics (win rates, pick rates);
  3. multi-card and game-outcome dojos (deck win prediction, next buy,
     pool-conditioned pick).

  Hand-written phases work with today's phase list. A smooth version
  would move diet weight from easy dojos to hard ones over the run.
  Difficulty could be measured instead of hand-labeled: each dojo's
  normalized TEST loss after the head warm-up phase, or a self-paced
  diet driven by live TEST loss. A narrower version is already listed
  under Ablations: a contrastive phase, then a metric phase.

### Optimizer

- **LR schedule** (config-only; built as a phase's `lr_schedule:`,
  `src/training/README.md`). Linear warmup over a few hundred steps, then
  cosine decay, is the default for transformers. It limits the two risky
  ends: large early steps through random heads, and thrashing late in the
  run. Not yet tried in a run.
- **`head_lr` sweep** (config-only). Because of the near-sign-descent
  effect above, `head_lr` 3e-4 vs. 1e-3 may matter as much as
  `encoder_lr`.
- **Weight decay** on the encoder group (code, small). Today it is
  AdamW's default, 0.01.

### Architecture

- **Remove the shared direction**: see "The shared offset and the
  contrastive dojos" above (token whitening and centering before the
  cosine are built; whitening the pooled vector is open).
- **Token-level head; thawing ModernBERT's top layers**: see
  `src/encoder_model/TODO.md` and series 3.

### Teacher-student

- **Teacher leakage vs student validation** (to discuss after the
  teacher-student smoke test, `plans/archive/teacher_student_training.md`). How
  do SotA systems handle it (transductive vs inductive graph embedding,
  cold-start evaluation in recommenders)? Arms, all config changes:
  (1) teacher on TRAIN cards only, student validates on a sub-sample of
  teacher rows; (2) teacher on TRAIN + TEST cards, where TEST cards'
  deck statistics leak into TRAIN cards' targets; (3) two teachers per
  card, TRAIN-only and TRAIN + TEST, with TEST cards' rows as held-out
  student targets.

- **Next: teacher-to-student signal, text input and head** (from
  [2026-11-11_teacher_vs_real_pairs](2026-11-11_teacher_vs_real_pairs/NOTEBOOK.md),
  Conclusions and Open questions, where the options and references are
  listed). Rank offline first on cached features: signals (in-batch KL,
  the current best at 0.897 with a 2048-wide head; per-game adapter
  regression; a queue of anchors; ranking distillation; CRD), then text
  inputs by probe C (token embeddings, one vector per card field, an
  embedding-tuned frozen model, mixed layers), then head width and depth
  on the chosen input. Then one real-trainer run of the winner, masking
  on, against R. Code: a distillation dojo or loss (design-recipe).
- **R without augmentation** (config-only): does T beat R when neither
  arm is masked? Only T was ablated.
- **Seeds** (config-only) for whichever arm wins next; the 0.02 margin
  has never been measured against seed spread.
- **Warmup-stable-decay schedule** (config-only now: built 2026-12-03 as
  `lr_schedule: {decay: wsd, decay_fraction: 0.1}`,
  `src/training/learning_rate_schedule.py`; MiniCPM, arXiv:2404.06395),
  so a plateau can be told apart from the decay. Not yet tried in a run.
- **Dominion's deck AUC** (analysis): several unrelated encoders score
  below chance on it, including a near-exact fit of the teacher; check
  the metric before trusting per-game Dominion numbers.
- **Gwent kNN and fresh heads** (`src/evaluation`): the transfer
  measures planned in teacher_vs_real_pairs. kNN is built
  (`KnnLabelAccuracy`, leave-one-out or `query_games` transfer, intrinsic
  `label_agreement/`); Gwent fresh heads are not, and wait on the dojo
  refactor.
- **Throughput gap** (engineering, an `architect` session): the real
  trainer runs 10k steps in 7-30 min where an offline loop on the same
  cached features takes 25-70 s.

### Resident batch composition

- **Deck card counts as member weights** (code, small; config toggle on
  the decks kind). A deck group keeps only its distinct cards
  (`DeckGroups` ignores the snapshot's `card_counts`), so a 4-of staple
  and a 1-of tech card are equally likely deck-mates. Draw members in
  proportion to their count instead, through the weighted path the
  neighbour sampler already uses (Gumbel top-k over log-weights in
  `distinct_member_positions`). Cost: a few more elementwise kernels per
  step over `[G, largest deck]` (a weight gather, logs, Gumbel noise);
  measure ms/step against the uniform draw, though it is likely small.
  Compare deck AUC and Gwent AUC against the uniform draw. Open: raw
  counts or something flatter (sqrt), and whether count-weighted decks
  over-weight basic lands and other filler.
- **Self-pair weight, judged by field probes** (config-only, once
  evaluation can probe resident checkpoints). Scratchpad checks
  (2026-11-20, chat topic 18; Dominion and Lorcana, decks and teacher
  neighbours, 20k steps):
  - `misfits` dissolve the untrained-card clump at any DATA:misfits
    ratio from 4:1 to 32:1, held-out cards included, with deck AUC over
    trained cards unchanged (anchors, positives and negatives all
    trained; an AUC that restricts only negatives shows a false
    0.04-0.05 drop) and no step cost.
  - `self_pairs` (which covers the misfits too) also spreads the trained
    cards on deck sources: Dominion cosine 0.92 -> 0.38 at 4:1,
    effective rank 25 -> 110, variant identification 0.87 -> 1.00; deck
    AUC flat on Lorcana, -0.01/-0.02 on Dominion (one seed, 144 cards).
    No effect on teacher-neighbour sources, which already spread cards.
  - Default for the serious run: `self_pairs` at 8:1 in place of
    `misfits`. Open: whether the spread carries useful information
    (field-recovery probes, Gwent AUC) and the best ratio by those
    measures; fall back to `misfits` 16:1 if the spread costs.

### Why do mixed steps learn so much more per step? (2026-12-29)

`2026-12-29_step_program_parity` (pilot, one seed): mixed graph steps
reach diet loss 0.643 against the runway's 0.893 at 6,000 steps, with
about the same examples graded (3.72M vs 3.92M) in about the same family
shares, and the gap holds over the dojos both trained. The step as built
changes several things at once; separate them, one variant each, on the
pilot's config, against the runway and the mixed step:
- **Head update frequency:** every head takes an optimizer step every
  step, against ~39 visits per dojo on the runway. Variant: the runway
  with head lr scaled, or mixed steps whose heads update only every k
  steps.
- **Encoder gradient diversity:** one step's encoder gradient sums every
  dojo's loss (the multi-task batching question: PCGrad,
  arXiv:2001.06782). Variant: mixed steps over fewer dojos per step
  (k of N), from 1 (the runway) up to all.
- **Per-dojo batch size:** a share of B per dojo, not all of B (smaller
  contrastive scopes, fewer negatives).
- **Loss scaling and clipping:** the summed loss under one shared clip,
  against one dojo's loss per clip.
- **Coverage:** the runway never reached 19 of 152 dojos in 6,000 steps;
  a runway with round-robin dojo order removes that alone.
Judge by diet loss, deck AUC and unseen-game transfer. Understanding is
the aim (academic): the fix already works.

### Negative sampling policies (step program, 2026-12-28)

The step program's contrastive graders compare every unit of a step's
scope, so a candidate that is the anchor's positive in another lesson
(staples above all) is still a negative: the usual large-batch false
negative, kept on purpose, expected to wash out with volume as in CLIP.
Worth a series once the step program trains: measure first (the share of
negatives that are positives elsewhere in a real step, per game and for
staples), then compare policies against today's: masking positives of
other lessons, debiased weighting (arXiv:2007.00224), false negative
cancellation (arXiv:2011.11765), hard-negative weighting
(arXiv:2010.04592), and scope (`step` / `game` / `dojo`). Judge by
unseen-game transfer. Each is a mask or weight inside the graders'
one matrix (src/dojos/resident/contrastive/contrastive_graders.py).

### Batch size against card vocabulary

(2026-12-31, from
[2026-12-31_large_run_config_sweep](2026-12-31_large_run_config_sweep/NOTEBOOK.md):
on the mixed graph at 12 rounds, B 3,072 lost to B 2,048 at equal
training wall time, at 1x learning rate (0.637 against 0.625 / 0.629)
and more at 1.5x (0.693). Untested: a lower rate, a warm-up scaled with
B, a longer run. Seed noise there was 0.004-0.011 diet loss.)

A theory to develop, and possibly a paper: how batch size, a game's
unique card count (its vocabulary, the "unique token count") and how
often each card occurs in decks (token occurrence) interact in in-batch
contrastive training. Raised by the human from
[2026-11-22_resident_knob_sweeps](2026-11-22_resident_knob_sweeps/NOTEBOOK.md)
(2026-11-25): from B = 512 to 8,192 the ranking statistic is flat
(0.8705, base 0.871 on 3 seeds, 0.8707, 0.8667, 0.8686; one seed each,
head_lr scaled by √(B / 1,024)), and B = 4,096 at depth 6 came in 0.009
below depth 6. The theory: once a batch's rows approach a game's
vocabulary, more rows stop adding information and may start to harm.

- **Why it might happen.** A resident batch holds one game and one kind.
  Rows of the same card in different groups are masked (neither positive
  nor negative); every other row is a negative, including cards that are
  deck-mates elsewhere (false negatives). Training cards per game (the
  self_pairs train groups in the B4096 run log): Slay the Spire 2 467,
  Dominion 654, Battle Spirits Saga 901, Dragon Ball Fusion World 1,519,
  Star Wars Unlimited 1,776, Lorcana 2,011, One Piece 2,271, Digimon
  3,519, Flesh and Blood 4,124, Hearthstone 4,916, Dragon Ball Masters
  5,216, Yu-Gi-Oh 11,540, Pokémon 13,544, MTG 27,759. At B = 4,096 a
  Slay the Spire 2 batch holds each card about 9 times on average, an
  MTG batch about 0.15. Deck batches see fewer distinct cards still,
  since play concentrates on staples. Three effects to separate:
  1. distinct negatives saturate at the vocabulary, so B beyond it only
     repeats negatives (a reweighting, not new information);
  2. the same-card mask removes a growing share of each row's negatives;
  3. false negatives grow with B and with a card's popularity: staples
     turn up as negatives most often, the sampling bias recommender
     systems correct with a log-q term (Yi et al., "Sampling-bias-
     corrected neural modeling for large corpus item recommendations",
     RecSys 2019).
- **Variables.** B; vocabulary N per game; the occurrence distribution
  (likely Zipf-like). Candidate summaries: expected distinct cards per
  batch, repeats per card, and false-negative pairs per row, under the
  real sampler.
- **Step 1, offline, no training.** Per-game deck AUC across the knob
  sweeps' B runs (`data/runs/2026-11-22_resident_knob_sweeps/batch2/B*/scores.csv`
  holds every game per round): does each game's best B rise with its N?
  A table and a figure of per-game ΔAUC against B / N. One seed per B,
  so look for a trend across the 13 games, not single cells.
- **Step 2, offline.** Simulate the sampler on each game's deck groups:
  distinct cards, repeats and deck-mate negatives per batch, against B.
- **Step 3, runs, if steps 1-2 support it.** B crossed with game size,
  with head_lr held fixed (the sweep's √B scaling confounds B with the
  learning rate); then the fixes the theory predicts: a per-game B
  proportional to N, masking known deck-mates (a debiased loss, Chuang
  et al., arXiv:2007.00224), a log-q correction, or dropping repeated
  rows.
- **Related work:** word2vec's negative sampling over a unigram^0.75
  distribution (arXiv:1310.4546); SimCLR's batch-size results
  (arXiv:2002.05709); SigLIP's batch-size study (arXiv:2303.15343);
  alignment and uniformity (arXiv:2005.10242).
- **Why it could be publishable.** Contrastive work mostly assumes a
  vocabulary far larger than the batch. Here the 14 trained games span
  vocabularies from about 500 to 28,000 cards under one pipeline, a
  natural range for measuring where B meets N.

### Cross-game training

- **Cross-game batches** (code: the resident step draws groups from
  several sources into one batch; today a batch is one game and one
  kind). Cross-game pairs as negatives give small games more distinct
  negatives (chat topic 19). Risk: with no cross-game positives, the
  cheapest fit is a game-identity direction, so each game becomes an
  island. Measure per-game deck AUC, Gwent AUC, and a game-classifier
  probe on the embeddings (how separable the games are).
- **Cross-game positive pairs** (open research question; code). The only
  thing that ties games together rather than pushing them apart. No
  source exists yet. Candidates: cards sharing a mechanic in their text
  ("draw a card", "destroy target"); analogue pairs labelled by an LLM;
  aligned metric targets across games (cost, type) so the axes line up;
  an adversarial loss against the game-identity direction. Judged by
  Gwent AUC and a cross-game retrieval check (does "the Lorcana card most
  like this MTG card" make sense to a player).

### Card inputs and variants

- **Which input variants help** (research; mostly config, new steps are
  code). `2026-11-22_resident_knob_sweeps` sweeps only V = 1/2/4/8
  built from today's three steps. Open: which kinds of variant help
  (content-dropping vs formatting), how many, the canonical slot's draw
  weight, and new steps (drop rules-text sentences, perturb numbers,
  LLM paraphrase or translation; the factory's boundary is text).

- **Variant self-identification** (small, mostly no training). In raw X
  (pooled text embedding of a rendered card), a card's other variant
  finds the card itself as its nearest neighbour only 24-39% of the
  time (Dominion, Lorcana; V = 4 shake-out recipes; 2026-11-20, chat
  topic 18), so X carries more about the rendering than the card. A
  trained head lifts it to 0.87-1.00. Questions: which mods and
  variant recipes keep a card identifiable, and by how much (first
  check how much of the gap is recipes that drop content rather than
  formatting); can a formula predict a mod pipeline's effect on a
  card's self-pair geometry; does another text encoder, a fine-tuned
  one, or per-field embeddings (one vector per card field, masked on
  the GPU) score higher. The measure is cheap and needs no training,
  so it can screen encoder and X designs before any run. Per-token X
  may carry the same template structure.

- **Numbers as numbers** (code, small; human, 2026-11-28). Numeric fields
  reach the head only as frozen text-encoder vectors of short strings
  like "cost: 3". Text encoders keep number magnitude only roughly
  (Wallace et al., "Do NLP Models Know Numbers?", arXiv:1909.07940). With
  per-field units, a numeric field can also carry its value as an
  explicit channel: the value scaled within its game, or a
  sinusoidal or learned bucket encoding, appended to the field's unit.
  Probe first, no training: how well do the frozen field vectors
  recover the value (R^2 per key) next to the raw value itself? Then a
  field_attn arm with value channels against field_attn.

- **Per-key centring and whitening of field vectors** (small, mostly no
  training; human, 2026-11-29). Field vectors today use one global
  whitening. In [2026-11-27_card_granularity](2026-11-27_card_granularity/NOTEBOOK.md)
  Q2 (descriptive), adjacent values of a short key are nearly the same
  vector against the corpus background (cosine 0.91-0.95 for small
  integers). Centring each key on its own mean separates them far more
  (0.24-0.44): the values differ along directions that are small next to
  the key's shared direction. Arms, cheapest first:
  - per-(game, key) centring;
  - per-(game, key) whitening, where a key has enough distinct values
    (Q1: short keys have PR 2.7-4.6, so a full whitening needs shrinkage
    or a low-rank fit);
  - per-key statistics pooled across games (needs key alignment, below).

  Screen with the Q4 probe and Q2's adjacency cosines, then a field head
  against the same head on globally whitened fields. Watch unseen games:
  their per-key statistics come from their own unlabelled cards, a fit
  on TEST-game text that must be declared.

- **Key alignment across games, learned** (research; human, 2026-11-29,
  not now). The goal: a model that takes arbitrary JSON and needs no
  hand mapping. Evidence from card_granularity:
  - Q3: the frozen encoder doesn't align same-meaning keys spelt
    differently (`cmc` against `play_cost`, 0 of 23; below chance overall);
  - Q6: hand key-class slots beat learned multi-query attention on U5
    (+0.051 against +0.031 over the mean); the shuffled-slot follow-up
    measures how much of that is alignment.

  Ideas:
  - a router from (key vector, value statistics: numeric or not,
    cardinality, length; Q1 found cardinality predicts density) to K
    learned slots, trained end to end;
  - hand classes (`results/key_classes.csv`) only as a diagnostic (how well
    learned groups match them) or as weak supervision, possibly a
    cross-game "same class" contrastive dojo;
  - the test: route a held-out game's keys.

  Related: Set Transformer PMA (arXiv:1810.00825), Slot Attention
  (arXiv:2006.15055), mixture-of-experts routing (arXiv:1701.06538).
  The bar: the hand slots' U5 and Gundam scores.

- **Retest the field-set encoder's shape** (human, 2026-11-30; in about a
  week, after the sprint's sure wins). [2026-11-27_card_granularity](2026-11-27_card_granularity/NOTEBOOK.md)
  Q7 (seed 0, 1 SA block, deck-only objective) left the choice open: SA
  alone, SA then PMA-8, and a per-field block then PMA-8 came 60-80% of
  the way from PMA-8 to the hand slots on U5, and SA alone and the
  per-field block reached the slots on Gundam (0.70), but no arm passed
  at one seed, and the gains sat on One Piece and Lorcana. PMA then SA
  gave nothing and is dropped. Retest on the new pipeline, once it has:
  - resident metric dojos and a mixed diet (they reward the field
    retention these heads lost under deck-only training);
  - per-field X and the pluggable FieldSetEncoder (`plans/per_field_x.md`);
  - 2-3 more clean held-out games besides Gundam, and the evaluation
    module's updates beyond AUC.

  Arms: PMA-8 alone (control), SA + mean, SA + PMA-8, per-field MLP +
  PMA-8 (built as an MLP, not masked attention, so it's cheap), at 3
  seeds each; 1 and 2 SA blocks if the cost allows (2 blocks at width 768
  was about 2.6 h a run on the RX 6800).

### Explainability: which fields a card's embedding relies on

Human, 2026-11-28 (prior Grad-CAM work), after the attention readout in
[2026-11-27_card_granularity](2026-11-27_card_granularity/NOTEBOOK.md)
(Q5 follow-up). Per-field X makes field-level explanations cheap: a field
can be removed, masked or scaled on the GPU without re-encoding. Question:
which fields (and key classes) does a trained head rely on for a card's
deck behaviour, per game; is the ranking shared across games (cost-like
and colour-like keys everywhere?), and does it differ between trained
and unseen games, and between training objectives (deck-only against a
mixed diet; see "Mixed diet on the resident trainer")? Doubles as a transfer diagnostic: an unseen game's
heads should lean on the classes that carry over.

Methods, cheapest first, each on the field set heads (field_attn,
valuekey_attn and any Q6 head):
- **Attention weights** (done once for Q5's heads: `results/attention_by_key.csv`).
  Known to be a weak explanation on its own: attention can be changed
  without changing the output (Jain & Wallace, "Attention is not
  Explanation", arXiv:1902.10186; Wiegreffe & Pinter, arXiv:1908.04626).
- **Occlusion, leave one field out** (Zeiler & Fergus, arXiv:1311.2901):
  drop each field and measure the change in the card's embedding and in
  deck tasks (pair similarity to deck partners, deck AUC). No gradients;
  one forward pass per field.
- **Gradient methods on the unit vectors:** gradient × input and
  Integrated Gradients (Sundararajan et al., arXiv:1703.01365) of a
  target (cosine to a deck partner, or the contrastive logit) with
  respect to each unit, summed over channels. The field-level analogue
  of Grad-CAM (Selvaraju et al., arXiv:1610.02391): units are the
  positions, the pooled vector the layer.
- **Shapley values over fields** (SHAP, Lundberg & Lee, arXiv:1705.07874):
  ~5-20 fields a card, so exact or sampled coalitions are affordable;
  field masking is the natural "absent" value.
- For token-level heads: attention rollout (Abnar & Zuidema,
  arXiv:2005.00928).

Faithfulness check, so methods can be compared: deletion and insertion
curves (Petsiuk et al., RISE, arXiv:1806.07421): remove fields in each
method's order and track the deck metric; better attributions fall
faster than random order and than equal-weight order. Cost: no training,
minutes to an hour per head on cached unit vectors.

- **Chunk depth below the fields** (needs the step planner:
  `ExpandFields`, base depth -1). Depth 0 (whole card) against depth 1
  (fields) is settled: the two are similar and depth 1 wins. What is
  still open is whether going deeper helps: expansion rates, a nested
  field opened against the field kept whole, a field-vs-expanded self
  pair, each with and without a self-attention chunk reader
  (`src/encoder_model/TODO.md`). The field + PMA reader is the control.
  Deeper chunks cost slots per card (step time).
- **Token whitening refit on chunk texts** in place of whole cards.

### Selection statistic beyond trained-game deck AUC

The most important follow-up of the knob sweeps (human, 2026-11-26).
Trained-game deck AUC, the statistic those sweeps ranked on, picked the
heads that transfer worst: across the 8 Gwent finalists it has Spearman
ρ −0.07 with Gwent deck AUC and −0.29 with Gwent faction recovery
([2026-11-22_resident_knob_sweeps](2026-11-22_resident_knob_sweeps/NOTEBOOK.md),
`results/metric_correlations.csv`). Gundam, the one TEST-tier game, does
not predict Gwent either (ρ −0.46). Candidates, cheapest first, each to
be checked against the finalists' Gwent numbers already on file:

- **Effective rank of the trained games** (label-free, already recorded
  every round): ρ +0.52 with Gwent deck AUC, +0.62 with Gwent faction,
  +0.61 with rarity lift (17 encoders). Its use for model selection
  without labels is RankMe (Garrido et al., arXiv:2210.02885). Risk: it
  rewards spread for its own sake (τ ≥ 0.14 lowers it, self pairs raise
  it).
- **Retention of the frozen structure**, label-free: CKA or k-NN overlap
  between the head's output and the frozen features on TEST cards
  (Kornblith et al., arXiv:1905.00414). Measures directly what training
  throws away.
- **Held-out label recovery per round**: a closed-form ridge (linear
  probe) on TEST cards for the held-out label sets (`cross_game.rarity_tier`
  and the other held-out keys in the holdout), scored as lift over the
  majority label. Cheap on the device; nearest-centroid accuracy is a
  weaker version already in `device_scoring/`.
- **More than one TEST-tier game**: one held-out game is too noisy a
  transfer measure; hold out two or three small games at TEST tier (or
  rotate them), so the transfer term is a mean over games. Costs those
  games' training data.
- **Missing-card recall@k** (`src/evaluation/TODO.md`), a task closer to
  deck building than deck AUC.
- **A combined statistic**: trained-game deck AUC plus transfer terms,
  each expressed as gain over the frozen mean (and the untrained head),
  so no term can win by destroying another. Weighting is the human's
  call; report the parts beside the sum.

Gwent has now been scored once (2026-11-26); keep it out of any
selection, or it becomes a TEST game.

### Few-shot adaptation to a new game

The next measure proposed by `2026-11-27_transfer_levers` (human,
2026-11-27; drafted before the architect session on the GPU tensor
architecture, and best built on top of it, see "Code needed" below).
Not yet a notebook: when it is picked up, it becomes
`experiments/<date>_few_shot_adaptation/` with this entry as the
starting design, and goes through `experiment-critic` in design mode
before launch.

**Why.** Both overnight experiments found that zero-shot transfer to a
new game comes from the frozen text features, not from the trained
head:
- `2026-11-26_transfer_metrics`: on Gwent, no trained head beats the
  frozen mean on any task.
- `2026-11-27_transfer_levers`: anchors toward frozen X and training on
  1-10 games both sit below the frozen/head blend frontier on the five
  unseen games (U5). Co-occurrence training lifts the games it trains
  on (U5 deck AUC 0.59 → 0.86 when four of the five are trained) and
  not the others.

Zero-shot may be the wrong test of "pre-training", though. The BERT
pattern (Devlin et al., arXiv:1810.04805) is pre-train, then adapt with
a little task data: the pre-trained model's value is that it **adapts
faster**, not that it works untouched. The practical case matches. A
new game arrives with few or no decks, and we want good embeddings
after its first few hundred.

**Aim (draft).** Problem and hypothesis together; understanding
matters more than a fix this time.
- **Hypothesis HF:** a head pre-trained on deck co-occurrence in other
  games adapts to a new game from k of its decks better than a head
  trained from scratch on the same k decks, **on cards that are not in
  those k decks**.
- **Refuted if** at k ≤ 300 the pre-trained head's unseen-card deck
  AUC and completion are within 2 SD of the fresh head's, or below
  them, on the U5 mean and on Gundam alone.
- **Problem:** report the k at which each start first beats the frozen
  mean on the target game (the zero-shot result is "never at k = 0").

**What would change a decision.**
- HF holds on unseen cards: pre-training followed by adaptation is the
  training plan. Few-shot adaptation becomes the transfer term of the
  resident evaluation suite. Metric dojos are judged by whether they
  speed adaptation, not by zero-shot transfer.
- HF holds on seen cards only: the pre-trained head is a faster
  memoriser of co-occurrence. That is useful for onboarding new games,
  but it is not evidence of card judgment that crosses games. Transfer
  work moves to the input side (per-field pooling, token-level X, the
  text encoder).
- HF is refuted: the co-occurrence head adds nothing that carries
  across games. The frozen mean plus a small per-game adapter is the
  new-game recipe. Head capacity goes to in-game quality, judged
  separately.

#### Target games and data

The five U5 games from `transfer_levers`, none of them trained by the
10-game pool heads. Each game's deck counts are from the knob-sweeps
`base_s0` run log, after the trainer's filters. Gundam's are from
`data/final/decks/gundam.db`.

| game | support pool (draw k from) | scoring decks | max k | leak note |
|---|---|---|---|---|
| Gundam | 1,938 (all 2,450 minus the scoring set) | the 512 TEST-tier decks already used by the scorer (seed 0) | 1,000 | clean: in neither the whitening fit nor the teacher build |
| Hearthstone | 660,911 TRAIN | 512 TEST decks (the parent's set) | 1,000 | in the whitening fit and the teacher build |
| Flesh and Blood | 635,612 TRAIN | 512 TEST decks | 1,000 | same |
| One Piece | 36,956 TRAIN | 512 TEST decks | 1,000 | same |
| Lorcana | 562 TRAIN | 79 TEST decks (all of them) | 300 | same; the scoring set is small, so its SD will be large |

- **Gundam is the headline result**, because it is the only clean
  game. The U5 mean is the larger-sample result, read with the leak in
  mind. The levers experiment found the anchors' U5 gain came only from
  the four leaked games, so a result that appears on the U5 mean but
  not on Gundam is suspect.
- **Gundam's support draws must exclude the scoring set.** Those 512
  decks are already the Gundam TEST panel, and Gundam keeps its
  TEST-tier role. Gwent (VALIDATION) is not touched. At most one final
  Gwent check, on the human's say-so, after the design is frozen.
- Unseen-card coverage per draw has to be measured: Gundam decks
  average about 16 distinct cards (38,779 deck-card rows over 2,450
  decks) out of 1,088 cards.

#### Starting points (arms)

| start | what is trained on the k decks | role |
|---|---|---|
| F0: frozen mean | nothing | the floor; one number per game, constant in k |
| FA: frozen mean + adapter | a linear 768 → 256 adapter, or a small residual adapter, on frozen X | "a probe on the frozen mean": the cheapest adaptable baseline |
| R: fresh head | the base-recipe head (width 512 × depth 3, out 256), random init, all weights | the untrained head; the main comparison for HF |
| P: pool control head | `games10_d0`, `_s1`, `_s2` (3 seeds), all weights | the pre-trained head being tested |
| PA: pool control + adapter | the head frozen, a linear 256 → 256 adapter on its output (seed 0 only) | is the pre-trained structure usable as is (the LP-FT question)? |
| PL: LP-FT | adapter first for a fixed share of steps, then all weights (seed 0 only) | LP-FT (Kumar et al., arXiv:2202.10054): fine-tuning after a probe distorts pre-trained features less |
| A: best anchor head | `anchor_recon_b1`, all weights | do anchors help adaptation even though they did not help zero-shot? |

**References, not arms:**
- The zero-shot (k = 0) points for every head are already in
  `transfer_levers` `results/levers_encoders.csv`. Re-score them with
  the new seen/unseen-card split (below), so k = 0 is on the same
  footing.
- **Ceiling for the four leaked games:** knob-sweeps `base_s0..s4`,
  which trained on all of those games' TRAIN decks. They are 14-game
  heads, so this is a rough ceiling, not a paired one.
- **Ceiling for Gundam:** none exists. Optionally, one R run on all
  1,938 support decks.
- **Free extra at scoring time:** blend every fine-tuned head with the
  frozen mean at a = 0.25, 0.5 and 0.75 (the levers W arm's
  arithmetic). Report it as secondary. It shows whether the blend dial
  still matters after adaptation.

All starts share whitening and canonical X; the scorer checks the
enrichment digest.

#### Shots and draws

- **k ∈ {30, 100, 300, 1,000} decks**, capped at 300 for Lorcana.
- **Three draws per (game, k):** seeds 0, 1 and 2, sampled without
  replacement from the support pool. Every start sees the identical
  decks for a given draw, so arms are paired by draw.
- **Draws are nested** (the 30 decks are inside the 100, which are
  inside the 300, and so on). The learning curve is then not confounded
  with which decks were drawn.
- Record per draw: distinct cards covered; the share of the game's
  cards covered; the share of scoring-deck card slots that fall on
  covered cards.

#### Fine-tuning protocol (held constant across starts)

- **Loss:** the base recipe's deck InfoNCE (group size 2, τ 0.07), on
  the target game's k decks only.
  - **Main arm:** no teacher neighbours, because Gundam has no teacher
    and the other four games' teachers are part of the leak.
  - **Variant (secondary):** add self pairs (label-free, available for
    any game) at the base ratio, since self pairs raised Gundam in the
    knob sweeps.
- **Batch size: decide in the pilot. This is the main design risk.**
  B 1,024 in-batch negatives from 30 decks (perhaps 300 distinct
  cards) means many repeated cards in a batch. Repeats become false
  negatives unless the trainer masks same-card collisions.
  - **Option 1:** a fixed small B, e.g. 128, for every k, so B is not
    confounded with k.
  - **Option 2:** draw negatives from the whole target-game card pool,
    not only from cards in the k decks.
  - Check which the trainer supports. Use the same choice for every
    start.
- **Step budget:** fixed, the same for every start and k, with no
  early stopping, because with 30 decks any selection peeks at the
  score.
  - The pilot picks it from the **support-set loss** plateau of R at
    k = 1,000 on One Piece, so no TEST score feeds the choice.
  - For orientation: 1,000-3,000 steps.
- **Learning curve:** score at fixed checkpoints (for example 0, 10%,
  25%, 50% and 100% of the budget) and report the whole curve. The
  final checkpoint is the pre-registered primary; the curve is
  descriptive.
- **Learning rate:** the pilot tries the base LR and base LR / 10 for
  R and for P on One Piece, chosen by the support-set loss at the end
  of the budget. Every start gets the same two-LR tuning, so no start
  is tuned more than another.
  - If R and P prefer different LRs, each uses its own and the
    notebook says so: fresh heads usually want a higher LR than
    fine-tuned ones, and forcing one LR handicaps one side.
- **Schedule and optimizer:** the base recipe's, scaled to the budget.
  No warm restart tricks.
- **Seeds:** the fine-tune seed equals the draw seed. P's three
  pre-training seeds give the pre-training noise, and the draws give
  the data noise; report both SDs.

#### Outcomes (TEST tier only)

Scored with the parent's scorer (`score_population.py`) plus one new
split.
- **Primary: target-game completion recall@10 and deck AUC (`all`
  view), restricted to unseen cards.** These are cards that appear in
  none of the k support decks:
  - completion: the held-out card is unseen;
  - deck AUC: the positive is unseen.
  - This split is the test of HF. Gain there means the head judged a
    card it never saw co-occur in the new game, using its text and
    what it learned elsewhere.
- **Secondary:**
  - the same metrics on seen cards;
  - the same metrics on all cards;
  - intruder AUC (all, seen, unseen);
  - Gundam's inference probe (log(1 + deck count)), cold and few-shot,
    as in the parent.
- **Data efficiency.** The "effective data transferred" of Hernandez
  et al. (arXiv:2102.01293): the number of decks R needs to match P
  at k, by interpolation along R's k curve in log k. Report it at
  k = 100 and k = 300, for example "pre-training is worth 3× the
  decks". If R never reaches P inside k ≤ 1,000, report a lower bound.
- **Forgetting (P, PA, PL and A only):** pool completion and deck AUC
  on the 10 pool games after fine-tuning, minus before. This is cheap
  and tells whether adaptation is per game or needs a per-game copy of
  the head.
- **Frozen-similarity diagnostics** (from the transfer_metrics panel):
  CKA and 10-NN overlap with frozen X on target-game cards, before and
  after fine-tuning. Does adaptation pull the head toward or away from
  the frozen structure?

**Chance and baselines:**
- deck AUC chance is 0.5;
- completion recall@10 chance is about 10 / (game cards);
- F0 is the frozen mean per game. At k = 0 it is the levers U5 value:
  completion 0.123, deck AUC 0.641.

**Noise:**
- **SD per (game, k, metric):** the larger of the 3-draw SD (with the
  start fixed) and P's 3-pre-training-seed SD.
- **Paired difference P − R:** the per-draw difference, averaged over
  draws. Its SD comes from the draws.
- **"Clear" means above 2 SD.** That is the transfer_levers rule; the
  diff SD is SD·√(4/3) where the seed counts differ.

#### Predictions (to be re-stated in the notebook before launch)

- **HF supported:** P − R on unseen cards is above 2 SD at k = 30 and
  k = 100 on Gundam and on the U5 mean, and the gap shrinks as k grows,
  the usual pre-training curve. PA close to P would mean the
  pre-trained structure is usable without touching the head.
- **Faster memoriser only:** P − R is clear on seen cards and within
  noise on unseen cards.
- **HF refuted:** P − R is within noise or negative on unseen cards at
  every k. FA (frozen + adapter) matching or beating R and P would
  mean the frozen features plus a per-game linear map are the new-game
  recipe.
- **A vs P:** if A adapts better than P on unseen cards, anchoring
  earns a place through adaptation even though it failed zero-shot.
  Prior: no difference (levers found no anchor gain on Gundam).
- **My prior** (2026-11-27, for the record): HF is partly supported.
  Clear gains on seen cards at k ≤ 100. Small gains on unseen cards,
  clearer on the leaked games than on Gundam. FA competitive at
  k ≤ 100.

#### Known confounds

- **Leak:** four of the five targets are in the whitening fit and the
  teacher build. Gundam is reported separately.
- **Batch size and false negatives at small k** (above). Fixed
  per-design, identical across starts.
- **Steps vs k:** a fixed step budget means k = 30 is seen many more
  epochs than k = 1,000, so overfitting is part of the small-k
  result. That is intended: it is the real few-shot situation. The
  learning curve shows it.
- **LR asymmetry** between fresh and pre-trained starts (see
  protocol).
- **Capacity:**
  - FA and PA train far fewer parameters than R, P and A;
  - report trainable parameter counts beside each start.
- **The ceiling heads differ in training set** (14 games), so they
  bound the result but are not paired with anything.
- **Lorcana's 79 scoring decks** make its per-game numbers noisy.
  Report it, and weight the U5 mean equally per game as before.

#### Cost (estimate; the pilot replaces it)

- **Fine-tunes:** 5 games × 4 k (3 for Lorcana) × 3 draws × about 9
  trained starts (FA, R, P ×3, PA, PL, A, and the self-pairs variant
  of P and R at k = 100 only). That is roughly 450 fine-tunes, plus
  the k = 0 re-scores.
- **Per fine-tune:** a few thousand steps at small B on the resident
  path, about 0.5-1 min, plus target-game scoring at 5 checkpoints
  (time to be measured in the pilot) and a pool forgetting score
  at the end for the pre-trained starts.
- **Total:** about 5-8 h, one overnight queue. Disk is small: save
  final heads only, plus a per-checkpoint score CSV.
- **Pilot first:**
  - One Piece and Gundam, k = 100, one draw, R and P;
  - both LRs and both batch-size options;
  - measures time per fine-tune, the support-loss plateau, the
    seen/unseen coverage and the false-negative rate per batch.

#### Code needed (preferably on the new GPU tensor architecture)

The planned architect session on the GPU tensor architecture rebuilds the cache, X,
masking, label and neighbour tensors. This experiment needs:
- **Deck-subset sources:**
  - a deck source restricted to a seeded subset of one game's decks,
    with nested draws;
  - the Gundam support pool excludes the scoring set by construction.
- **Card masks per draw:** seen and unseen card masks on the device,
  feeding the scorer's completion, deck-AUC and intruder metrics.
  These are the same masks the "unseen cards" panel uses.
- **Initialising from a checkpoint:** start the trainer from an
  existing head (drop `anchor_decoder.` keys, as `score_levers.py`
  does) and optionally freeze it.
- **Adapters:** a linear or residual adapter module on frozen X or on
  a head's output, and the LP-FT two-phase schedule.
- **Duplicate masking:** same-card masking in InfoNCE negatives, if
  the trainer lacks it.
- **Learning-curve scoring:** score at fixed fractions of the budget,
  as the resident trainer's per-round TEST scoring already does.
- **Pool forgetting:** a pool score after fine-tuning (exists in the
  scorer).

If it is run before the rebuild, it is a proof-of-concept driver in
the experiment's `analysis/`, like `anchored_training.py`, wrapping
the resident trainer's sources.

#### If HF holds: the cheap version for the evaluation suite

A per-checkpoint few-shot probe for the resident evaluation suite:
- Gundam only;
- k = 100, one fixed draw;
- the adapter-only start (PA), which needs no copy of the head's
  optimizer state;
- a few hundred steps;
- score unseen-card completion.

It would be logged next to TRAIN-tier label recovery, CKA or 10-NN
overlap with frozen X, and trained-game completion and deck AUC.
Before adopting it, check that this cheap version ranks the
transfer_levers heads the same way the full grid does (Spearman ρ
across starts).

#### Related

- `transfer_levers` Open questions, first bullet.
- The "Selection statistic" entry above.
- "Mixed diet on the resident trainer" (metric dojos judged by
  adaptation speed).
- Tian et al., "Rethinking few-shot image classification: a good
  embedding is all you need" (arXiv:2003.11539). A frozen embedding
  plus a linear probe is a strong few-shot baseline, which is why FA
  is an arm.

### Mixed diet on the resident trainer

Contrastive plus metric dojos on the resident trainer (human,
2026-11-26), the resident counterpart of series 1's mixed diet. The
resident trainer runs contrastive kinds only, so each metric dojo needs a
resident implementation (targets as device tensors, a loss per kind):
an `architect` session first. The question: do metric targets keep the
card information that contrastive-only training loses (knob sweeps,
finding 1)? Compare on the selection statistic above.

More motivation (human, 2026-11-28, after the attention readout in
[2026-11-27_card_granularity](2026-11-27_card_granularity/NOTEBOOK.md)):
deck-only heads weight set, colour and MTG `legalities` up and cost, power
and health down to 0.2-0.3x an equal share. Much of the MTG deck data is
limited (draft and sealed), where a deck is one set, so the objective
rewards set identity. Set names don't carry over to a new game, while
cost, stats and rules text are what players judge a card on and may
transfer best. Deck co-occurrence also gives cost little to reward:
a deck spreads over the mana curve, so similar cost doesn't predict
co-membership. Candidate targets that do reward it: card stats (cost,
power, health) as regression dojos, and card-strength signals where the
data exists (draft pick order, win rate when drawn, play rate). Read-out:
re-run `analysis/attention_readout.py` (or occlusion, see Explainability)
on a mixed-diet head. Prediction: the numeric and text classes gain weight,
and set loses it, with unseen-game transfer as the judge.

### Measuring training

- **Deck AUC over trained cards only** (code; part of in-training
  scoring). Restrict anchors and positives to trained cards, not only
  negatives, or report untrained deck members separately: once
  untrained cards leave the clump, an AUC that restricts only negatives
  drops 0.04-0.05 with no change among trained cards (2026-11-20).
- **Cheaper, less noisy TEST** (config-only). Use fewer, longer rounds
  (above), or raise `eval_examples_per_dojo` for the final round only.
  At 128 examples, one dojo's ratio can swing by tens of percent from
  sampling alone. Compare single rounds by medians and counts across
  dojos instead, as `2026-10-10_lr_pilot/analysis/compare.py` does.
