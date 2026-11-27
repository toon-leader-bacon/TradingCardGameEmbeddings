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

- [ ] **1. Model × diet (first real series).** Single-card and multi-card
  models, each trained on three diets: contrastive only, metric dojos
  only, and 50/50 (per-dojo diet weights, so the contrastive keys
  together are drawn half the time in expectation). ModernBERT frozen,
  `residual_mlp` head, both models about 2.9M trainable parameters (sizes
  in the series notebook). Both models get the same
  contrastive dojos: all five training styles, each style equally often
  (series 2 then separates them). Configs and notebook: [2026-10-09_model_by_diet](2026-10-09_model_by_diet/NOTEBOOK.md). 6 runs
  plus 2 controls, evaluated together (8 encoders fit the learning-curve
  plots).
- [ ] **2. Contrastive styles against each other.** Single-card,
  cross-slice card match, slice match, missing card, odd one out
  (`plans/multi_card_contrastive_dojos.md`). Card in contexts is not an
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
- [ ] **D. Train from cached frozen features**, for throughput. Check the
  results match an uncached run.
- [ ] **E. Seeds** of `single_contrastive`, `multi_contrastive` and
  `single_mixed`, before any model or diet ranking is trusted.
- [ ] **F. A finite pool of augmentations (offline augmentation).**
  Instead of a fresh random seed for noise mods (key shuffle, random key
  mask) on every draw, each card gets one of K fixed seeds. Noise mods
  then become cacheable: K text versions per card, each encoded once
  (`plans/frozen_feature_cache.md`). The question: how small can K be
  before the regularization benefit is lost? Arms: K = 1, 2, 4, 8, 16
  against fresh-per-draw and against mods off, same diet and steps.
  Needs D's cache, plus a per-card seed pool in the mods
  (`src/dojos/mods/`).
- [ ] Contrastive-only at 10k steps, to separate "metric hurts" from
  "mixed gets half the contrastive steps".
- [ ] Probe the per-round checkpoints: is the trade between deck AUC and
  linear-cls monotone over training?
- [ ] Centered-cosine deck AUC and nearest-centroid, to separate offset
  from collapse.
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

- **Contrastive-only control first** (config-only). `multi_contrastive`
  with the LayerNorm, 2-3 rounds. If contrastive cannot leave chance
  even alone, mixing is not the cause; if it can, the mixed diet is
  starving it (20 steps per contrastive dojo per round today).
- **Center the frozen features** (code, small). ModernBERT is frozen, so
  its mean pooled vector over the card binder is a constant: compute it
  once and subtract it (optionally whiten, "all-but-the-top") before the
  head. Removes the anisotropy at the source. **Built** as token
  whitening (`model.enrichment`, before pooling) and measured in the
  pooling pilot; whitening the pooled vector instead is still open
  (`src/encoder_model/TODO.md`).
- **Center before the cosine** (code, small). Subtract the batch mean
  (or a running mean, as DINO does) from the embeddings inside the
  contrastive losses, so a shared offset added later (the attention
  stack's) cannot hide card differences from them.
- **Learnable contrastive temperature** (code, small). CLIP's
  `logit_scale`: the loss can sharpen itself when cosines are bunched.
- **Track geometry every round** (code, small). Log raw and centered
  cos, same-game vs. cross-game, over a fixed card set at each TEST pass
  (`2026-10-09_model_by_diet/analysis/embedding_scale.py` does it offline).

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

- **Remove the shared direction** (code). The LayerNorm fixes the scale
  but does not stop all cards sharing one direction. One fix: center
  the pooled ModernBERT features with a running mean before the head,
  as in whitening / "all-but-the-top". Track it with mean pairwise cos
  (`2026-10-09_model_by_diet/analysis/embedding_scale.py`). Token
  whitening is built; see "Center the frozen features" above.
- **Token-level head; thawing ModernBERT's top layers**: see
  `src/encoder_model/TODO.md` and series 3.

### Teacher-student

- **Teacher leakage vs student validation** (to discuss after the
  teacher-student smoke test, `plans/teacher_student_training.md`). How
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
- **Warmup-stable-decay schedule** (code, small:
  `src/training/learning_rate_schedule.py`; MiniCPM, arXiv:2404.06395),
  so a plateau can be told apart from the decay.
- **Dominion's deck AUC** (analysis): several unrelated encoders score
  below chance on it, including a near-exact fit of the teacher; check
  the metric before trusting per-game Dominion numbers.
- **Gwent kNN and fresh heads** (code, `src/evaluation`): the transfer
  measures planned in teacher_vs_real_pairs but never built.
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

### Batch size against card vocabulary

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

### Mixed diet on the resident trainer

Contrastive plus metric dojos on the resident trainer (human,
2026-11-26), the resident counterpart of series 1's mixed diet. The
resident trainer runs contrastive kinds only, so each metric dojo needs a
resident implementation (targets as device tensors, a loss per kind):
an `architect` session first. The question: do metric targets keep the
card information that contrastive-only training loses (knob sweeps,
finding 1)? Compare on the selection statistic above.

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
