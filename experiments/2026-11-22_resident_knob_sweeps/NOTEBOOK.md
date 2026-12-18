# Resident trainer knob sweeps: what each hyperparameter does

**Status:** concluded (2026-11-26)
**Dates:** 2026-11-22 - 2026-11-26
**Parent:** [2026-11-11_teacher_vs_real_pairs](../2026-11-11_teacher_vs_real_pairs/NOTEBOOK.md) · **Branch:** residency_training

> Sweep each of the resident trainer's knobs, one at a time, from clearly
> too small to clearly too large around one base point, to learn what
> each knob does to quality, time and memory, and to pick about four
> starting configurations for a full run and a later local search.

## Aim

**Problem (industry R&D first, understanding close behind).** No
full-size resident run has been tuned. Every knob sits at a guess carried
over from the object trainer or the shake-out. Before spending GPU nights
on a full run or a search (TPE, Hyperband), we want:

1. **A trend per knob.** For each knob, a curve of quality, wall time and
   peak VRAM against its value. The curve should bracket the knob's
   optimum: worse at both ends, best inside. A knob whose best value
   sits at an end of its range is extended (see Method, "Edge rule")
   until it falls off, or flagged as unbracketed.
2. **About four starting configurations**, combining the winners, that
   beat the base point on TEST deck AUC (cold start) by more than the
   seed-to-seed noise. Each must also be confirmed on VALIDATION (the
   trained games' VALIDATION tier and Gwent) with the full evaluation
   module.

**Answered when:** every swept knob is bracketed or flagged, and the
finalists have been confirmed on VALIDATION. If they beat the base on
TEST but not on VALIDATION, the problem is not met, and we record that
the TEST gains did not generalise.

**There is no single score.** Knobs trade quality for time or memory, or
improve one view of the embedding at another's cost (Gundam vs the
trained games, effective rank vs deck AUC). Every probe records the full
set of numbers in Method, "Measurements". Probes are sorted first by
TEST `mean.deck_auc.heldout_anchor`; the rest are read as trends.

## Background

- **The resident trainer.** It keeps X (pooled, whitened ModernBERT text
  for every card, V variant texts each) on the GPU and trains only the
  head. Measured at about 3.4 ms/step, about 18× the object trainer
  (`src/training/resident_training/README.md`; shake-out
  `data/runs/resident_shakeout`: 3.46 ms/step flat for 58 min, VRAM
  2.2 GiB, host-bound). Batch size B = 1,024 was chosen on 2026-11-19
  by a 60 s fixed-time check. It found B from 512 to 4,096 within ~0.01
  on every score, and 1,024 costing the same ms/step as 512
  (`src/training/resident_training/TODO.md`).
- **Per-round scoring and `best/`** (built 2026-11-21). An `evaluation:`
  block scores every trained game on TEST after each round, in the four
  deck AUC views, plus effective rank and mean cosine. It keeps the best
  round's checkpoint (README, "Per-round scoring"). This experiment is
  its first real use.
- **The parent experiment** (2026-11-11_teacher_vs_real_pairs, one
  seed, object trainer). Teacher neighbours vs real decks: no clear
  difference on deck AUC; teacher-only lost field information. A graded
  KL target helps only with a wider head (0.897 offline, finding 3).
  Head width is mostly not the limit within a game (finding 4). Masking
  augmentation helped the unseen game (finding 6). Dominion's deck AUC
  looks unreliable (finding 8).
- **Self pairs** (built 2026-11-20). Each card is paired with its own
  variant text: instance discrimination. Scratchpad checks spread the
  clump of untrained cards, with deck AUC flat on Lorcana
  (`experiments/TODO.md`, "Self-pair weight"). The default is
  DATA:self_pairs 8:1.
- **Literature.**
  - Temperature sets how hard the negatives are, and so the balance of
    uniformity and tolerance (Wang & Liu 2021, arXiv:2012.09740).
  - More positives per anchor help supervised contrastive learning
    (SupCon, Khosla et al. 2020, arXiv:2004.11362). Here, though, k
    trades positives for groups at a fixed B.
  - Learning rate and batch size interact (Goyal et al. 2017,
    arXiv:1706.02677).
  - The best learning rate moves with width under standard
    parametrisation (μP, Yang et al. 2022, arXiv:2203.03466).
  - One-knob sweeps find main effects but miss interactions. Random
    search and TPE cover a space better (Bergstra & Bengio 2012, JMLR
    13; Optuna, Akiba et al. 2019, arXiv:1907.10902; Hyperband, Li et
    al. 2016, arXiv:1603.06560). That is the planned follow-up.

## Method

### Terms

- **Probe:** one training run that differs from the base point in one
  knob (or, in batch 1, in learning rate and temperature together).
- **Base point:** the configuration every probe starts from.
- **Batch:** a queue of probes run in one sitting (usually one night).
- **Finalist:** one of the ~4 configurations taken to batch 3.

### Data and holdout

- **Games trained (14):** MTG, Yu-Gi-Oh, Pokemon, Hearthstone, Flesh and
  Blood, Digimon, One Piece, Slay the Spire 2, Star Wars: Unlimited,
  DB Masters, DB Fusion World, Lorcana, Battle Spirits Saga, Dominion.
  Deck counts and coverage are in `plans/teacher_full_test_readiness.md`
  (local only; plans/ is gitignored).
- **Holdout:** seed 0, tier ratios 8:1:1, two held-out games (decided
  2026-11-22):
  - **Gundam, TEST-tier held-out game.** 1,088 cards, 2,450 Limitless
    decks, 74% of cards in some deck, decks across every set. It is
    scored inside training every round, as the transfer column of the
    sweep. Caveat: Bandai siblings train (One Piece, Digimon, both
    Dragon Ball games, BSS), so this is transfer within a family.
  - **Gwent, VALIDATION-tier held-out game.** 1,261 cards, 60,292
    decks, a digital game unlike the others. Touched only in batch 3.
  - Config: `held_out_games: {test: [gundam], validation: [gwent]}`
    (built 2026-11-22, Prerequisite 1). Every Gundam card is TEST-tier
    and every Gundam deck a TEST deck, so Gundam has only the
    `deck_auc.all` and `deck_auc.heldout_anchor` views; `train_tier`
    and `played` are always empty for it.
- **Tiers as used here** (the project's names are the reverse of the
  literature's; a rename is in the root `TODO.md`):
  - TRAIN: fits the head.
  - **TEST** (the literature's dev or validation set): picks `best/`
    within a run and ranks probes across runs.
  - **VALIDATION** (the literature's test set): finalists only.
- **Why Gundam:** chosen over Star Wars: Unlimited and Lorcana, whose
  decks cover only their first few sets (32% and 28% of cards), and
  DB Fusion World, whose sibling DB Masters shares its characters.

### Base point

The shake-out configuration (`configs/resident/shakeout.yaml`), changed
as follows:

| Knob | Base value |
|---|---|
| Diet | 14 games × {decks, teacher_neighbours} at equal weight within a game; game weights as the shake-out (about √card count: MTG 160, Yu-Gi-Oh 106, Pokemon 78, Hearthstone 66, FaB 62, Digimon 54, One Piece 40, StS2 21, SWU 20, DBM 19, DBFW 18, Lorcana 16, BSS 16, Dominion 12) |
| Self pairs | one `self_pairs` source per game, weight = (decks + teacher weight) / 8, i.e. DATA:self_pairs 8:1 |
| Teacher | `ppmi_svd` dim 128, `top_k` k = 32, `inverse_size` deck weighting; refit without Gundam |
| Teacher loss | `info_nce`, `weighted_neighbours: false` |
| Inputs | V = 4 ladder: canonical, mask 1 key, mask deck fields, deck fields + 1 key + shuffle; equal weights |
| Model | frozen ModernBERT-base, mean pooling, whitening (refit without Gundam); `residual_mlp` hidden 512 × 3 blocks, output 256 |
| Sampler | B = 1,024: `groups_per_batch: 512`, `cards_per_group` k = 2 |
| Loss | temperature τ = 0.07 |
| Optimizer | AdamW, `head_lr` 3e-4, weight decay 0.01, no clipping |
| Schedule | 10 rounds × 10,000 steps (100k steps), warmup 2,000, cosine to 0.1 |
| Scoring | `evaluation: {decks_per_game: 512, seed: 0, selection: mean.deck_auc.heldout_anchor}` |
| Teacher games | the 14 trained games (Gundam and Gwent removed) |
| Feature cache | new disk tier `data/feature_cache/2026-11-22_resident_knob_sweeps.sqlite` (the refit whitening changes the cache fingerprint, so the parent's cache cannot serve), `storage_dtype: fp16`, RAM tier 4,096 MiB as the shake-out |
| Other | `precision: fp16` (X); `test: {batches_per_source: 8}`; `recording: {log_every: 2000, keep_round_encoders: false}` |
| Seed | 0 (head init and sampling); holdout seed 0 throughout |

**The ranking statistic (one for every rule).** The **final round's**
TEST cold-start deck AUC, averaged over the trained games **except
Dominion** (13 games; parent finding 8: Dominion's deck AUC is
unreliable, and a ±0.2 swing there moves a 14-game mean by ±0.014, the
size of the effects expected here). `collect_probes.py` computes it from
`scores.csv`. The best round's value is reported beside it as a
secondary column, never used by the rules: a maximum over 10 rounds is
biased upwards, more so for noisy curves. `best/` itself is still chosen
by the trainer's `mean.deck_auc.heldout_anchor`, which includes
Dominion, because `selection` cannot leave out one game. The seed
spread (batch 0) is computed on the same statistic.

**Re-centring (decided before launch).** After batch 1, the base's
(learning rate, τ) moves to the grid's best cell by the ranking
statistic, but only if that cell beats the base by more than 2× the
seed spread. The winning cell is first re-run on 2 more seeds, and the
move is made only if its 3-seed mean still clears the bar. A single
seed's best of 24 cells would clear a 2σ bar on noise alone about two
times in three if the surface is flat. Otherwise the base stays. This is
the only time the base moves. A dated Log entry records the decision.

### What is swept

Ranges run from clearly too small to clearly too large, in powers of 2
(half-decades for learning rate). Base values are in bold.

**Batch 0: noise floor and controls**

| Probe | What | Runs |
|---|---|---:|
| base, seeds 0-4 | the seed-to-seed spread of every measurement (5 seeds, so the spread itself is not too uncertain) | 5 |
| untrained head, frozen mean | controls: scored on TEST before the first step (see Prerequisites) | 0 extra |

**Batch 1: learning rate × temperature grid** (they interact, so not one at a time)

| Knob | Values | Runs |
|---|---|---:|
| `head_lr` × `temperature` | {3e-5, 1e-4, **3e-4**, 1e-3, 3e-3} × {0.0175, 0.035, **0.07**, 0.14, 0.28} | 24 |

**Batch 2: one knob at a time around the (re-centred) base**

| Knob | Values | Runs | Note |
|---|---|---:|---|
| Batch size B (k = 2) | 128, 256, 512, **1,024**, 2,048, 4,096, 8,192 | 6 | learning rate scaled with √(B / 1,024), the rule the B = 1,024 check used (and the square-root rule for adaptive optimisers); more cards per step at equal steps; compare at equal steps and at equal wall time |
| Group size k (B fixed) | **2**, 4, 8, 16 (32 cut 2026-11-22, see Log) | 3 | self pairs off at k ≥ 8 (need V ≥ k slots); groups smaller than k are dropped, and a source left empty is dropped from that probe and logged |
| DATA:self_pairs | off, 16:1, **8:1**, 4:1, 2:1, 1:1, 1:4 | 6 | 1:4 = four times as many self-pair batches as data batches |
| decks : teacher per game | decks only, 4:1, **1:1**, 1:4, teacher only | 4 | |
| Teacher `top_k` | 4, 8, 16, **32**, 64, 128 | 5 | |
| Teacher `cosine_threshold` (max 128) | 0.99, 0.95, 0.9, 0.8, 0.6, 0.4 | 6 | one threshold for every game; see the neighbour table below |
| Teacher loss | **`info_nce`**, `teacher_kl` | 1 | `teacher_kl` also limits neighbour lists to covered cards (a second change) |
| Teacher loss × width | `teacher_kl` at width 2,048 | 1 | the parent's lead needed both together (finding 3); the one planned two-knob probe |
| `weighted_neighbours` | **off**, on | 1 | |
| Width `mlp_hidden_dim` | 128, 256, **512**, 1,024, 2,048, 4,096 | 5 | report parameter count and ms/step |
| Depth `mlp_num_blocks` | 1, 2, **3**, 6, 12 | 4 | |
| Output dimension `card_embedding_size` | 64, 128, **256**, 512, 1,024 | 4 | |
| Teacher `method.dim` | 32, 64, **128**, 256, 512 | 4 | each refits the teacher |
| Game balance | **≈ √cards**, ∝ cards, uniform | 2 | |
| Input variants V | 1, 2, **4**, 8 | 3 | ladder below; V = 1 forces self pairs off |
| Learning-rate check at width extremes | width 128 and 4,096 × learning rate ×⅓ and ×3 | 4 | the best learning rate moves with width (μP) |
| **Total** | | **59** | plus 2 confirmation seeds each time the edge rule fires |

**Teacher neighbourhoods at a fixed cosine** (measured 2026-11-22 on the
cached teachers, confident cards only, old holdout). The first three
columns are the median cosine of a card's 1st, 8th and 32nd neighbour.
The last three are the median count of neighbours at or above a cosine.

| Game | @1 | @8 | @32 | ≥ 0.8 | ≥ 0.6 | ≥ 0.4 |
|---|---:|---:|---:|---:|---:|---:|
| MTG | 0.91 | 0.82 | 0.73 | 11 | 107 | 339 |
| Yu-Gi-Oh | 0.96 | 0.90 | 0.72 | 19 | 60 | 163 |
| Pokemon | 0.93 | 0.82 | 0.71 | 11 | 67 | 182 |
| Hearthstone | 0.95 | 0.85 | 0.67 | 13 | 45 | 94 |
| One Piece | 0.95 | 0.80 | 0.38 | 7 | 17 | 30 |
| Star Wars: Unlimited | 0.75 | 0.51 | 0.27 | 0 | 4 | 14 |
| Lorcana | 0.77 | 0.45 | 0.17 | 0 | 3 | 10 |
| Dominion | 0.64 | 0.44 | 0.31 | 0 | 1 | 12 |

At 0.99 and 0.95, most cards in every game have no neighbour. At 0.8 the
small games mostly drop out as anchors. A fixed threshold therefore
shifts the diet towards the big games. That shift is part of what this
sweep measures; per-game thresholds are an Open question. A teacher
source left with no anchors may be refused at assembly. Such a source
is dropped from that probe and logged.

**Input variant ladder** (built only from today's steps; two slots with
the same steps differ, because each slot draws its masks with its own
random seed):

| Slot | Recipe | V=1 | V=2 | V=4 | V=8 |
|---|---|:-:|:-:|:-:|:-:|
| 0 | canonical (the TEST slot) | ✓ | ✓ | ✓ | ✓ |
| 1 | mask 1 key | | | ✓ | ✓ |
| 2 | mask deck fields | | ✓ | ✓ | ✓ |
| 3 | deck fields + 1 key + shuffle | | | ✓ | ✓ |
| 4 | shuffle only | | | | ✓ |
| 5 | mask 2 keys | | | | ✓ |
| 6 | mask 1 key + shuffle | | | | ✓ |
| 7 | deck fields + 2 keys + shuffle | | | | ✓ |

V = 2 keeps deck-field masking, because the parent's finding 6 ties it to
transfer. Equal draw weights everywhere.

**Batch 3: finalists.** About 4 configurations, chosen with the human
from the batch 1-2 trends: the winners combined, and any trade-off worth
keeping, such as a cheaper or smaller configuration within noise of the
best. **The base runs beside them as the control**: the re-centred base
(the original base if batch 1 did not move it), and the original base
too if they differ. Each runs 3 seeds at 3× the budget (300k steps), to
check that the short-budget ranking holds. Then, once only, the full
evaluation module runs on VALIDATION: the trained games' VALIDATION tier
and Gwent. The aim's bar compares finalists with this batch-3 base, at
equal budget.

### Edge rule

If a knob's best value is at an end of its range (better than its
neighbour by more than 2× the seed spread on the ranking statistic),
that end value is first re-run on 2 more seeds. If its 3-seed mean
still clears the bar, two more values are added beyond that end in the
next batch, with a Log entry. The exception is a
value the machine cannot run (VRAM, time). Such a knob is reported as
unbracketed, with the reason.

### Measurements (every probe)

- **Quality, TEST, every round** (`scores.csv`): per game and macro mean,
  over the trained games:
  - `deck_auc.all`, `deck_auc.heldout_anchor` (cold start),
    `deck_auc.train_tier`, `deck_auc.played`;
  - `effective_rank`, `mean_cosine`;
  - Gundam's scalars, reported on their own and kept out of `mean.*`.
- **Quality, TEST, controls:** the untrained head and the frozen mean,
  scored once by `scripts/score_encoders.py` (Prerequisite 2), on the
  same decks as the runs' per-round scoring.
- **Loss:** TEST loss / baseline per source (`rounds.csv`).
- **Time:** wall, host and GPU-stream ms/step and the device backlog
  (`timing.csv`); wall time per round and for the whole run, including
  the X build and scoring.
- **Memory:** peak and reserved VRAM (`samples.csv`, every 10 s).
- **Size:** trainable parameter count.
- **Structure:** groups dropped per source (k and the neighbour rules);
  anchors per teacher source.

An `analysis/collect_probes.py` script joins these into
`results/probes.csv`, one row per probe and round. It plots each knob's
curves:
- final-round values against the knob;
- quality against wall time across rounds, so that B and model size are
  compared at equal time as well as equal steps.

### Noise and claims

- One seed per probe, except the base (5 seeds), the finalists
  (3 seeds each) and the confirmation seeds of the re-centring and edge
  rules (2 more each).
- Batch 0 gives each measurement's seed spread (SD over the 5 base
  seeds). A probe within 2× that spread of the base is "no clear
  difference".
- Every trend claim names the batch, seed count and budget.
- Per-game Dominion numbers are not trusted until its metric is checked
  (parent finding 8).

### Predictions (written before any results)

| Knob | Prediction |
|---|---|
| Learning rate × τ | An interior optimum. Learning rate 3e-4 to 1e-3 (3e-5 under-trains in 100k steps; 3e-3 is unstable or worse). τ 0.035-0.14. Lower τ gives higher effective rank and lower mean cosine (Wang & Liu). |
| B | At equal steps, deck AUC rises with B to 2,048-4,096, then flattens. ms/step flat up to about 1,024-2,048 (host-bound), then rising. VRAM grows with B. At equal wall time, the best B is 1,024-2,048. |
| k | k = 4 equal to or slightly above k = 2; k ≥ 16 worse (decks dropped, few groups per batch). k = 32 drops most decks. |
| Self pairs | Cold-start AUC and effective rank rise with more self pairs up to about 4:1. At 1:1 and 1:4, `deck_auc.all` and `played` fall. Gundam rises a little with more self pairs. |
| decks : teacher | Mixed equal to or above either alone, by a small margin (parent: no clear difference). Teacher-only is lowest on effective rank. |
| `top_k` | Inverted U, best at 16-64. 4 is too sparse; 128 includes weak neighbours. |
| `cosine_threshold` | 0.99 and 0.95 clearly worse (most anchors gone). Best at 0.8-0.6 on the big games, but the macro mean is hurt by the small games dropping out. 0.4 behaves like top-128 in the big games. |
| `teacher_kl` | No clear difference at width 512 (parent: KL alone adds about 0.003). |
| `weighted_neighbours` | No clear difference. |
| Width | 128 worse; small gains, if any, above 512 (parent finding 4); ms/step and VRAM rise past 2,048. |
| Depth | Flat from 2 to 6; 1 slightly worse; 12 equal or worse (harder to optimise). |
| Output dimension | 64 worse; flat from 256 to 1,024 on AUC; effective rank grows with dimension. |
| Teacher dim | Inverted U, flat from 64 to 256. |
| Game balance | Uniform raises the macro mean (it weights games equally, as the macro mean does) and lowers MTG. ∝ cards does the reverse. |
| V | V = 1 equal or higher on TEST (scored on the canonical slot), lower on Gundam (parent finding 6). V = 8 about equal to V = 4. |

### Known confounds

- **Equal steps, unequal everything else.** B changes cards per step.
  Width, depth and output dimension change parameter count and ms/step.
  V changes the X build. Equal-time comparisons come from the per-round
  curves.
- **Game balance and the metric.** `mean.*` weights games equally,
  while the diet does not. Re-weighting games partly optimises the
  metric's own weighting.
- **Self pairs are off at k ≥ 8 and at V = 1.** Those probes change two
  things.
- **Large k drops data.** A deck group is the deck's distinct
  TRAIN-tier cards: copies collapse, and about 20% of cards are not
  TRAIN-tier. So median groups are 9-27 cards (Log, 2026-11-22,
  "Cutting k = 32"). At k = 16 the 4-of games (One Piece, DBFW, BSS)
  keep only their most varied 13-15% of decks, so k = 16 is also a
  selection of decks, not only a group size.
- **B probes also change the learning rate** (√B scaling), by design.
- **Dominion is in `best/`'s selection** but not in the ranking
  statistic, so a probe's `best/` round may differ from the round that
  is best on the ranking statistic.
- **Fixed cosine thresholds change the diet** (which games keep
  anchors), not only the neighbourhood size.
- **Short budget.** Optima for learning rate, τ and size may shift at
  longer training. Batch 3 re-runs the finalists at 3× budget.
- **Re-centring.** Batch 2 is measured around a base that batch 1 may
  have moved. It is not comparable to batch 1's curves except through
  the shared cell.
- **New holdout.** Gundam leaves training, and the whitening and
  teachers are refit. Numbers are not comparable to earlier
  experiments.
- **Code changes during the series** (if any) are logged with their
  diffs and the runs before and after them.

### Cost

- **Per probe:** about 10 min at the base: 100k steps at about 3.5 ms is
  about 6 min, plus a warm X build of about 1 min, plus 10 rounds of
  scoring (time unmeasured; batch 0 measures it). Large B, wide or deep
  heads and teacher refits take longer; batch 0's measured figure
  replaces this estimate before batch 2 is queued.
- **Batches:**

  | Batch | Runs | Time |
  |---|---:|---|
  | 0 | 5, after a one-off cache warm-up | about 1 h, plus about 35-45 min warm-up |
  | 1 | 24, plus 2 confirmation seeds | about 4.5 h |
  | 2 | 59, plus any confirmation seeds | about 10-12 h, maybe split over two nights |
  | 3 | 5-6 configurations × 3 runs at 3× budget, plus the evaluation module | about 8-10 h |

  Each batch stays under the ~24 h gate. Overall, about 3-4 nights.
- **Disk:** about 1.2 GB per run (`latest/` and `best/` at about 576 MB
  each), so about 110 GB in all. G: had 879 GB free on 2026-11-22.
- **One-off costs:**
  - whitening and teacher refits under the new holdout;
  - **re-encoding all of X into the new cache**: the refit whitening
    changes the cache fingerprint, so every V = 4 slot of every game is
    encoded again, Gundam included. That is about 25-35 min (the shake-out's cold V = 4 build took about 22 min). It runs as a
    warm-up before batch 0, so the first probe's time is not taken as
    the per-probe figure;
  - V = 8's four new slots encoded once (about 25 min, then cached);
  - one teacher refit per `method.dim` probe.

## Prerequisites (before batch 0)

1. **Option (c): TEST-tier held-out games** (an `architect` session,
   2026-11-22). **Built 2026-11-22**, uncommitted; not yet run on the GPU. `HoldoutSpec` gains held-out games per tier, e.g.
   `held_out_games: {test: [gundam], validation: [gwent]}`, with the
   plain list still meaning VALIDATION. Nothing trains on a held-out
   game: not the sources, teacher, whitening or self pairs. The
   per-round scorer scores the TEST held-out game every round, outside
   `mean.*`. `score_encoders` scores each game on its tier.
2. **Scores for the controls**, from config, not from the trainer. A
   `score_encoders` config in `configs/` scores the frozen mean and the
   untrained head on TEST (no `--final`), with `holdout_from` set to the
   base config, so they can be scored before any run exists. They
   compare with the runs' per-round scores when `decks_per_game` (512),
   `seed` (0) and `min_cards` match the base's `evaluation:` block. Run
   once, after the cache is warm (7).
3. **Refit whitening** under the new holdout (`scripts/fit_whitening.py`
   excludes held-out games). Its `--holdout-from` parses only object
   trainer configs today; it needs a small edit to read a resident
   config's `holdout:` and `model.checkpoint`. Teachers refit on first
   use.
4. **Commit** the uncommitted resident and evaluation work, so every
   probe records a clean commit (EXPERIMENT_PRINCIPLES §4).
5. **The sweep tooling** (`analysis/`): a script that writes one launch
   config per probe from the base plus overrides into `configs/`, and
   `collect_probes.py` (including the 13-game ranking statistic).
   `lab_technician` runs the queue.
6. **`--check` every structural probe** (k = 4-16, every
   `cosine_threshold`, every `top_k`). Structure counts are logged
   first, but `--check` goes on to build X, so it is cheap only once the
   cache is warm (7). Record the groups kept and dropped per source in
   the Log, and drop any source left empty from that probe's config.
7. **Warm the new feature cache** before batch 0 with a short pilot of
   the base (about 2 rounds × 2,000 steps). It is also the first GPU
   run with a TEST-tier held-out game. Check that Gundam's rows appear
   in `scores.csv`, outside `mean.*`, and that `best/` is written.

Order: 3, 4, 5 (base config first), 7, 2, 6, then batch 0.

## Recipe

All commands run from the project root in the ROCm venv
(`G:/Projects/venvs/tcg-rocm/Scripts/python.exe`, written `python`
below) with `PYTHONPATH=.`. `$E` is
`experiments/2026-11-22_resident_knob_sweeps`.

**Files.**
- `configs/base.yaml`: the base point (Method table), launch version.
- `configs/batch<N>/<probe>.yaml` and `configs/batch<N>/probes.csv`
  (batch, probe, knob, value): written by
  `analysis/make_probe_configs.py`, which checks that each config parses.
  Batch 2 is regenerated around the re-centred (learning rate, τ) once
  batch 1 is in. Each launch version is replaced by its run's recorded
  `resident_config.yaml` once it has run.
- `configs/controls.yaml`: the `score_encoders` config for the frozen
  mean and the untrained head (seed 0).
- Runs land in `data/runs/2026-11-22_resident_knob_sweeps/<batch>/<probe>/`;
  the pilot in `.../pilot/`.

**1. Whitening** (GPU, minutes). Fitted on TRAIN-tier cards of the 14
trained games, 1,000 per game (the parent's practice of naming the
games):

```
python scripts/fit_whitening.py --holdout-from $E/configs/base.yaml \
    --games mtg yugioh pokemon hearthstone flesh_and_blood digimon one_piece \
            slay_the_spire_2 star_wars_unlimited dragon_ball_masters \
            dragon_ball_fusion_world lorcana battle_spirits_saga dominion \
    --out data/whitening/2026-11-22_resident_knob_sweeps.pt
```

Teachers are fitted on first use by the first run (CPU) and cached
under `data/teachers/`; each `tdim` probe fits its own.

**2. Pilot and cache warm-up** (GPU, about 35-45 min, mostly the X
encode):

```
python scripts/run_resident_training.py $E/configs/base.yaml \
    --set run_directory=data/runs/2026-11-22_resident_knob_sweeps/pilot \
    --set schedule.steps_per_round=2000 --set schedule.max_rounds=2 \
    --set schedule.warmup_steps=500
```

Check: `scores.csv` has `gundam` rows and `mean` rows, the means
leaving Gundam out; `best/` exists; `holdout.json` names both tiers.

**3. Controls** (GPU, minutes): `python scripts/score_encoders.py $E/configs/controls.yaml`
writes `data/evaluations/2026-11-22_resident_knob_sweeps_controls/`.

**4. Structural `--check`** (k, `top_k`, `cosine_threshold` probes):
`python scripts/run_resident_training.py $E/configs/batch2/<probe>.yaml --check`.

**5. Batches.** `lab_technician` runs `configs/batch<N>/*.yaml` in
order with `python scripts/run_resident_training.py <config>`. After
each batch: `python $E/analysis/collect_probes.py` writes
`results/probes.csv` (one row per probe and round) and
`results/probe_summary.csv` (one row per probe, with `final_rank_stat`,
the ranking statistic). Re-centring (two more seeds of the two leading batch 1 cells) used
`configs/recentre/`; `results/recentre_summary.csv` holds their means.
Figures: `analysis/plot_batch3.py` and `analysis/plot_batch4.py` (and the
earlier batch plots named in the Log) write `results/*.png`.

**6. Scoring pass and Gwent check** (GPU, about 23 min in all). The
scorer is run in parts of 4 encoders (one process each), because one
process with more encoders tripped the memory check
(`src/evaluation/TODO.md`):

```
python $E/analysis/run_scoring_parts.py $E/configs/eval_styles.yaml 4
python $E/analysis/run_scoring_parts.py $E/configs/eval_final.yaml 4 --final
python $E/analysis/eval_tables.py            # results/eval_styles.csv, eval_final.csv
python $E/analysis/metric_correlations.py    # results/metric_correlations.csv
```

`eval_final.yaml` is the one use of Gwent (VALIDATION): run it once.
Outputs land in `data/evaluations/2026-11-22_resident_knob_sweeps_styles/`
and `..._final/`.

**Hardware.** AMD Ryzen 7 3700X, 32 GB RAM, AMD RX 6800 (16 GB VRAM),
ROCm venv (torch 2.10); each run's `provenance/<run>/versions.txt` has
the exact versions.

**Data sizes** (training groups per game and kind, from the run log
`data/runs/2026-11-22_resident_knob_sweeps/logs/width1024_depth12.log`;
self-pair groups = training cards; decks = training deck snapshots;
teacher = cards with a neighbour list):

| game | cards | decks | teacher |
|---|---:|---:|---:|
| mtg | 27,759 | 5,719,236 | 25,518 |
| pokemon | 13,544 | 355,396 | 6,033 |
| yugioh | 11,540 | 150,178 | 11,340 |
| dragon_ball_masters | 5,216 | 287 | 370 |
| hearthstone | 4,916 | 660,911 | 4,335 |
| flesh_and_blood | 4,124 | 635,612 | 3,825 |
| digimon | 3,519 | 23,185 | 2,880 |
| one_piece | 2,271 | 36,956 | 1,594 |
| lorcana | 2,011 | 562 | 265 |
| star_wars_unlimited | 1,776 | 1,453 | 391 |
| dragon_ball_fusion_world | 1,519 | 1,723 | 329 |
| battle_spirits_saga | 901 | 567 | 243 |
| dominion | 654 | 425,639 | 144 |
| slay_the_spire_2 | 467 | 2,576,570 | 451 |

## Log

### 2026-11-22 · Design (PI, with the human)

What: designed the sweep over three discussions. The human's direction:
a touch point for many small probes before any full run; learn what
each knob does; ranges from too small to too large in powers of 2 or
10; measure VRAM, wall time and quality.

Decisions and why:
- **Final held-out game: Gundam** (see Method, "Data and holdout").
- **Tiers.** The human pointed out that sweeps must rank on TEST, and
  that VALIDATION (including Gwent) is for the finalists only. The PI
  had first proposed ranking on VALIDATION, mixing the literature's
  names with the project's. Recorded in the root `TODO.md` as a rename
  for later.
- **Gundam as a TEST-tier held-out game**, scored inside training every
  round. The human chose to build this (option (c)) over scoring Gundam
  offline under the existing roles, or not until the end.
- **One knob at a time around a fixed base**, not hill climbing. Each
  curve then shares a reference point, the probes are independent (a
  night runs unattended), and each curve answers "what does this knob
  do". Learning rate and temperature are the exception: a grid,
  because they interact and are the knobs most likely to make the base
  a bad reference. Then a single re-centring by a rule fixed in
  advance. Interactions are left to the later TPE or Hyperband search.
- **No single score.** Sort by TEST cold-start deck AUC; read the rest
  as trends; finalists go to the full evaluation module.
- **Self pairs:** dropped 32:1 and added 1:4 (the human), to explore
  more self pairs than data.
- **Cosine thresholds:** the human proposed 0.99, 0.95, 0.9, 0.8, 0.6,
  0.4, after the PI's measurement of the teacher neighbourhoods (Method
  table). One threshold for every game, to see how a fixed rule behaves.
  The measured fall-off in small games already suggests per-game rules
  (Open questions).
- **k = 8 and 16:** self pairs off (the human); revisit if self pairs
  and larger k both look promising.
- **Input variants:** V = 1, 2, 4, 8 from combinations of today's three
  steps. Which variants help is a research topic of its own
  (`experiments/TODO.md`, "Card inputs and variants").
- **Kept fixed:** warmup, weight decay, gradient clipping,
  `min_lr_fraction` and decay shape (until warmup-stable-decay exists);
  the teacher's `context_smoothing`, `deck_size_rule` and
  `copy_count_rule`; X precision.
- **Not built, recorded in `src/training/resident_training/TODO.md`:**
  deck cards at their real copy rate; a warmup-stable-decay schedule.

Seen: no runs yet. Launch waits for the Prerequisites and the human's
go.

### 2026-11-22 · Design review (experiment-critic) and changes (PI)

What: one design-mode review. Verdict: sound, launchable once concerns
1-4 are fixed. All ten concerns were taken; the changes are in Method,
Cost and Prerequisites:
1. **No equal-budget control in batch 3.** The base now runs beside the
   finalists (3 seeds, 300k steps, VALIDATION evaluation). The aim's bar
   compares against it.
2. **The rules would fire on noise.** Batch 0 now has 5 base seeds.
   Re-centring and the edge rule re-run their winner on 2 more seeds
   before acting.
3. **No named statistic.** One statistic for every rule: the final
   round's TEST cold-start deck AUC; the best round is a secondary
   column only.
4. **Dominion was in the ranking mean.** It is left out of the ranking
   statistic (13 games); `best/` still includes it (named as a
   confound).
5. **The refit whitening empties the feature cache.** A new cache path,
   a one-off re-encode in the cost, and a warm-up before batch 0.
6. **The B sweep's learning rate was unstated.** It now scales with √B,
   as the B = 1,024 check did; named as a confound.
7. **Large k can empty sources.** `--check` every structural probe
   first; empty sources are dropped and logged.
8. **The parent's KL lead was untested.** One probe added: `teacher_kl`
   at width 2,048.
9. **Arithmetic.** The batch-2 total is now 60.
10. **Missing base rows.** Test batches, recording, precision, feature
    cache and teacher games added.

Why: concerns 1-4 bear on whether the verdict can be trusted; 5-10 on
cost, provenance and the configs generated from the base table.

### 2026-11-22 · Prerequisites 1-2 settled; readiness check (PI)

What: the human ran an `architect` → `design-recipe` session for
option (c). It was built the same day, and is uncommitted:
- `held_out_games` takes a game → tier mapping.
- The per-round scorer scores each TEST-tier held-out game outside
  `mean.*`.
- `score_encoders` takes each game's role and split from the holdout
  and writes a `split` column.

The human decided that controls are a config matter, not trainer code,
so Prerequisite 2 became a `score_encoders` config (above).

Re-read the design before launch and fixed stale text:
- Method still said option (c) was unbuilt.
- "Noise and claims" still said 3 base seeds; batch 0 has 5.
- Prerequisite 6 called `--check` cheap, but it builds X.

Found one new gap: `fit_whitening.py --holdout-from` cannot read a
resident config (Prerequisite 3).

Seen: nothing run. Not ready to launch: Prerequisites 3-7 remain.

### 2026-11-22 · Tooling and configs (PI)

What: the non-GPU prerequisites, done before the commit.
- **Prerequisite 3 (code part).** `scripts/fit_whitening.py
  --holdout-from` now reads only `holdout:` and `model.checkpoint`, so
  either trainer's config serves.
- **Prerequisite 5.** Added `configs/base.yaml`,
  `analysis/make_probe_configs.py` (89 configs: batch 0: 5, batch 1:
  24, batch 2: 60, each checked by the config parser) and
  `analysis/collect_probes.py` (checked on a synthetic run: ranking
  statistic, Gundam kept apart, status, timing and parameter columns).
  The Recipe above is filled in.
- **Prerequisite 2 (config).** `configs/controls.yaml`; it parses, and
  without `--final` it scores the 14 trained games and Gundam on TEST,
  with Gwent skipped.

Choices made in the generator that the Method tables left open:
- **"∝ cards" game balance** is the square of each game's base weight,
  since the base weights are about √cards. "Uniform" is 50 per kind per
  game. Both keep each game's decks : teacher : self-pairs mix.
- **decks : teacher probes** keep each game's data total (decks +
  teacher) fixed; the self-pair weights stay at the base's.
- **V = 2** is ladder slots 0 and 2. V = 8's new slots are: shuffle
  only, mask 2 keys, mask 1 key + shuffle, and deck fields + 2 keys +
  shuffle.
- **k ≥ 8 and V = 1** drop the `self_pairs` sources, as designed.
- **The feature cache's disk tier** is raised to 40 GiB. The parent's
  V = 4 cache took 1.8 GB; V = 8 adds four slots.

Plots are not written yet. They will be added to `collect_probes.py` once
batch 0's real outputs exist to check them against.

Seen: nothing run on the GPU. Halted before the whitening fit, at the
human's request.

### 2026-11-22 · Whitening refit and pilot (PI, inline)

At commit `6af40e1`, with the human's go.

**Whitening** (Recipe step 1; log
`data/runs/2026-11-22_resident_knob_sweeps/fit_whitening.log`). It fit
768 → 768 on 13,022 TRAIN-tier cards of the 14 games in about 3 min.
That is fewer than 14,000 because some games have fewer than 1,000
TRAIN-tier cards. Saved to
`data/whitening/2026-11-22_resident_knob_sweeps.pt`.

**Pilot** (Recipe step 2;
`data/runs/2026-11-22_resident_knob_sweeps/pilot/`, console log
`pilot_console.log` beside it). 2 rounds × 2,000 steps, exit 0, in
39 min wall time:
- **Teachers refit** for the new holdout (one-off, now cached), with
  structures: 10 min. MTG's two views took 154 s and 215 s.
- **Cold X encode** of every game at V = 4 (one-off): 28.5 min at
  about 200-400 texts/s. The new feature cache now holds 1.86 GB.
- **Training:** 6.9 s and 6.1 s per 2,000 steps, about 3.1-3.5 ms per
  step, as the shake-out measured. Scoring and TEST losses add about
  5 s per round.
- **Peak VRAM:** 2.47 GiB allocated, 3.72 GiB reserved.

**The TEST-tier held-out game works on the GPU:**
- `holdout.json` names both tiers.
- Gundam has its own `scores.csv` rows. `deck_auc.all` equals
  `deck_auc.heldout_anchor` (0.592 at round 1), and it has no
  `train_tier` or `played` rows.
- `mean.deck_auc.heldout_anchor` (0.8165) equals the plain mean over the
  14 trained games recomputed from the per-game rows, so Gundam is
  outside the means.
- `best/` was written.

The 13-game ranking statistic at round 1 is 0.821. These are only
4,000 steps, so none of the numbers is a result.

**Structure counts at the base** (k = 2):
- Decks dropped as too small are under 0.2% everywhere (Hearthstone
  797 of 661k, StS2 4,825 of 2.58M).
- No source is empty.

**Revised per-probe cost.** Teachers and the cache are now warm, so a
base probe should take about 7 min of training plus about 1 min of
scoring, plus assembly and a warm X load. Batch 0 measures this.

### 2026-11-22 · Controls and structural checks (PI, inline)

**Controls** (Recipe step 3;
`data/evaluations/2026-11-22_resident_knob_sweeps_controls/scores.csv`).
Scored on TEST, on the same deck samples as the runs' per-round scoring
(512 decks per game, seed 0, min_cards 4). Gwent was skipped, as it is
without `--final`. Values are `deck_auc.heldout_anchor`; 0.5 is chance.

| Encoder | mean (14 trained games) | Gundam | effective rank (mean) |
|---|---:|---:|---:|
| untrained head, seed 0 | 0.621 | 0.562 | 77.9 |
| frozen mean (whitened ModernBERT) | 0.661 | 0.575 | 112.8 |
| pilot, 4,000 steps (for scale only) | 0.817 | 0.592 | 47.9 |

A first sign worth watching: training lifts the trained games far more
than Gundam (+0.16 vs +0.02 over the frozen mean after 4,000 steps).

**Structural `--check`** (Recipe step 4; logs in
`data/runs/2026-11-22_resident_knob_sweeps/checks/`). All 15 ran.
Train groups dropped as too small, by source:

| Probe | Result | Sources losing ≥ 20% of train groups |
|---|---|---|
| k = 4; `top_k` 4-128; cos 0.4 | pass | none |
| k = 8 | pass | Dominion decks 24% |
| k = 16 | pass | decks: Hearthstone 57%, Digimon 41%, One Piece 85%, StS2 55%, DBFW 87%, Lorcana 55%, BSS 87%, Dominion 99% |
| k = 32 | **failed**: 4 empty sources | decks: every game 76-100%; DBM, DBFW, Lorcana and BSS empty; Yu-Gi-Oh keeps the most (24%) |
| cos 0.6 | pass | teacher: SWU 27%, Lorcana 21%, BSS 23%, Dominion 42% |
| cos 0.8 | pass | teacher: StS2 34%, SWU 65%, DBM 39%, DBFW 38%, Lorcana 58%, BSS 56%, Dominion 87% |
| cos 0.9 | pass | teacher: every game, 25% (Digimon) to 96% (Dominion); MTG 48% |
| cos 0.95 | **failed**: Dominion teacher empty | teacher: every game 39-96% |
| cos 0.99 | **failed**: StS2, SWU and Dominion teacher empty | teacher: every game 63-94% |

As the design says, the empty sources were dropped from those three
probes. `make_probe_configs.py` now has an `EMPTY_AT_CHECK` table, and
the three were re-checked; all pass (`*_rerun.log`).

How to read these probes:
- **k = 32 is almost a decks-free diet.** Even the deck sources it keeps
  lose most of their groups. Its point on the k curve mixes "larger
  groups" with "nearly no decks", so it should be read beside
  `teacher_only`, not as a clean k effect. k = 16 is partly so too.
- **cos ≥ 0.9 removes most teacher anchors** in the small games, as the
  2026-11-22 neighbourhood table predicted. Read these probes as
  diet-shifting (Method, "Known confounds").

Seen: every structural probe is now launchable. Batch 0 waits for the
human's go.

### 2026-11-22 · Deck group sizes; cutting k = 32 (PI, with the human)

The human asked whether 50-90% of decks in 8 games really hold fewer
than 16 cards. They do not. A deck group is the deck's **distinct**
cards that are **visible in the split**: card counts collapse, and a
TRAIN group keeps only TRAIN-tier cards. Measured over every deck of
each game (`DeckSnapshot`, base holdout; analysis script kept in the
session scratchpad, not committed):

| Game | cards (median) | distinct p10/p50/p90 | TRAIN-visible distinct p10/p50/p90 | < 16 TRAIN-visible | < 16 distinct |
|---|---:|---|---|---:|---:|
| Hearthstone | 30 | 16/18/26 | 12/15/20 | 57% | 4% |
| Digimon | 54 | 17/20/24 | 13/16/20 | 41% | 2% |
| One Piece | 51 | 15/17/19 | 11/13/16 | 85% | 16% |
| Slay the Spire 2 | 25 | 8/18/27 | 6/15/22 | 55% | 38% |
| DB Fusion World | 51 | 15/17/20 | 10/13/16 | 87% | 14% |
| Lorcana | 60 | 16/18/21 | 13/15/18 | 55% | 3% |
| Battle Spirits Saga | 50 | 15/17/20 | 11/13/16 | 86% | 23% |
| Dominion | 31 | 8/11/14 | 6/9/12 | 99% | 96% |
| MTG | 40 | 20/23/28 | 15/19/23 | 14% | 0% |
| Yu-Gi-Oh | 55 | 25/34/44 | 19/27/36 | 3% | 1% |
| Pokemon | 60 | 22/27/32 | 16/20/26 | 9% | 0% |
| Flesh and Blood | 67 | 26/29/33 | 19/22/26 | 0% | 0% |
| SW: Unlimited | 52 | 20/22/26 | 16/19/22 | 4% | 0% |
| DB Masters | 62 | 23/27/31 | 19/22/26 | 1% | 0% |

The "< 16 TRAIN-visible" column equals the k = 16 `--check` drop rates,
so the check counts what it should.

Why groups are small:
- **4-of and 2-of games collapse copies.** A 50-card One Piece deck
  holds about 17 distinct cards; a 30-card Hearthstone deck about 18.
- **The TRAIN tier then removes about a fifth** of what is left.
- **Dominion "decks" are kingdoms** of about 10 cards.

Decision (the human): **k = 32 is cut.** It exceeds almost every
deck's group. Batch 2 is now 59 probes; the k row reads 2, 4, 8, 16.
The k = 32 prediction is left as written, since it was made before
launch.

k = 16 stays, read as a selection of the most varied decks in the 4-of
games, not only a larger group (Known confounds, updated).

### 2026-11-22 · Batch 0 (lab_technician)

- 15:25 · [base_s0 done](bench_notes/2026-11-22_1525_base_s0.md): exit 0, 7.7 min; final ranking statistic 0.8504; Gundam 0.574 (peak 0.606 at round 1)
- 15:33 · [base_s1 done](bench_notes/2026-11-22_1533_base_s1.md): exit 0, 7.9 min; final ranking statistic 0.8556; Gundam 0.538 (peak 0.576 at round 2)
- 15:41 · [base_s2 done](bench_notes/2026-11-22_1541_base_s2.md): exit 0, 7.9 min; final ranking statistic 0.8547; Gundam 0.562 (peak 0.590 at round 3)
- 15:50 · [base_s3 done](bench_notes/2026-11-22_1550_base_s3.md): exit 0, 7.9 min; final ranking statistic 0.8609; Gundam 0.576 (peak 0.593 at round 2)
- 15:58 · [base_s4 done](bench_notes/2026-11-22_1558_base_s4.md): exit 0, 7.8 min; final ranking statistic 0.8521; Gundam 0.554
- 16:05 · [batch 0 wrap-up](bench_notes/2026-11-22_1605_batch0_wrapup.md): 5/5 runs done, 41 min. Ranking statistic 0.8547 ± 0.0040 (SD, n = 5), so the bar is 0.008. Gundam 0.561 ± 0.016, below the frozen mean (0.575)

### 2026-11-22 · Batch 1 (lab_technician)

- 17:05 · [lr3e-5_t0.0175 done](bench_notes/2026-11-22_1705_lr3e-5_t0.0175.md): exit 0, 7.7 min; final ranking statistic 0.8419; Gundam 0.589 (peak 0.604 at round 2)
- 17:13 · [lr3e-5_t0.035 done](bench_notes/2026-11-22_1713_lr3e-5_t0.035.md): exit 0, 7.9 min; final ranking statistic 0.8341; Gundam 0.580 (peak 0.602 at round 0)
- 17:21 · [lr3e-5_t0.07 done](bench_notes/2026-11-22_1721_lr3e-5_t0.07.md): exit 0, 8.0 min; final ranking statistic 0.8347; Gundam 0.596 (peak 0.610 at round 0)
- 17:28 · [lr3e-5_t0.14 done](bench_notes/2026-11-22_1728_lr3e-5_t0.14.md): exit 0, 7.5 min; final ranking statistic 0.8276; Gundam 0.572 (peak 0.605 at round 0)
- 17:36 · [lr3e-5_t0.28 done](bench_notes/2026-11-22_1736_lr3e-5_t0.28.md): exit 0, 7.9 min; final ranking statistic 0.8092; Gundam 0.559 (peak 0.584 at round 0)
- 17:44 · [lr0.0001_t0.0175 done](bench_notes/2026-11-22_1744_lr0.0001_t0.0175.md): exit 0, 7.8 min; final ranking statistic 0.8559; Gundam 0.566 (peak 0.604 at round 0)
- 17:52 · [lr0.0001_t0.035 done](bench_notes/2026-11-22_1752_lr0.0001_t0.035.md): exit 0, 7.8 min; final ranking statistic 0.8511; Gundam 0.573 (peak 0.597 at round 0)
- 18:01 · [lr0.0001_t0.07 done](bench_notes/2026-11-22_1801_lr0.0001_t0.07.md): exit 0, 7.9 min; final ranking statistic 0.8498; Gundam 0.576 (peak 0.605 at round 0)
- 18:09 · [lr0.0001_t0.14 done](bench_notes/2026-11-22_1809_lr0.0001_t0.14.md): exit 0, 8.1 min; final ranking statistic 0.8283; Gundam 0.567 (peak 0.592 at round 0)
- 18:18 · [lr0.0001_t0.28 done](bench_notes/2026-11-22_1818_lr0.0001_t0.28.md): exit 0, 8.7 min; final ranking statistic 0.8060; Gundam 0.539 (peak 0.562 at round 1)
- 18:21 · [correction to the lr0.0001_t0.28 page](bench_notes/2026-11-22_1821_correction_lr0.0001_t0.28.md): rounds 0-3 were slow (36.7-40.3 s), not one round; cause unknown; results unaffected
- 18:26 · [lr0.0003_t0.0175 done](bench_notes/2026-11-22_1826_lr0.0003_t0.0175.md): exit 0, 8.5 min; final ranking statistic 0.8566; Gundam 0.572 (peak 0.602 at round 0)
- 18:35 · [lr0.0003_t0.035 done](bench_notes/2026-11-22_1835_lr0.0003_t0.035.md): exit 0, 8.7 min; final ranking statistic 0.8487; Gundam 0.574 (peak 0.601 at round 0)
- 18:45 · [lr0.0003_t0.14 done](bench_notes/2026-11-22_1845_lr0.0003_t0.14.md): exit 0, 9.1 min; final ranking statistic 0.8248; Gundam 0.571 (peak 0.596 at round 2)
- 18:53 · [lr0.0003_t0.28 done](bench_notes/2026-11-22_1853_lr0.0003_t0.28.md): exit 0, 8.4 min; final ranking statistic 0.8042; Gundam 0.545 (peak 0.599 at round 2)
- 19:02 · [lr0.001_t0.0175 done](bench_notes/2026-11-22_1902_lr0.001_t0.0175.md): exit 0, 8.8 min; final ranking statistic 0.8675; Gundam 0.594 (peak 0.611 at round 1)
- 19:11 · [lr0.001_t0.035 done](bench_notes/2026-11-22_1911_lr0.001_t0.035.md): exit 0, 8.4 min; final ranking statistic 0.8650; Gundam 0.568 (peak 0.596 at round 2)
- 19:20 · [lr0.001_t0.07 done](bench_notes/2026-11-22_1920_lr0.001_t0.07.md): exit 0, 8.8 min; final ranking statistic 0.8640; Gundam 0.584 (peak 0.611 at round 0)
- 19:28 · [lr0.001_t0.14 done](bench_notes/2026-11-22_1928_lr0.001_t0.14.md): exit 0, 8.3 min; final ranking statistic 0.8412; Gundam 0.564 (peak 0.608 at round 0)
- 19:37 · [lr0.001_t0.28 done](bench_notes/2026-11-22_1937_lr0.001_t0.28.md): exit 0, 8.6 min; final ranking statistic 0.8170; Gundam 0.522 (peak 0.574 at round 1)
- 19:46 · [lr0.003_t0.0175 done](bench_notes/2026-11-22_1946_lr0.003_t0.0175.md): exit 0, 8.4 min; final ranking statistic 0.8684; Gundam 0.581 (peak 0.614 at round 2)
- 19:54 · [lr0.003_t0.035 done](bench_notes/2026-11-22_1954_lr0.003_t0.035.md): exit 0, 8.1 min; final ranking statistic 0.8652; Gundam 0.576 (peak 0.611 at round 2)
- 20:03 · [lr0.003_t0.07 done](bench_notes/2026-11-22_2003_lr0.003_t0.07.md): exit 0, 8.3 min; final ranking statistic 0.8522; Gundam 0.595 (peak 0.623 at round 1)
- 20:11 · [lr0.003_t0.14 done](bench_notes/2026-11-22_2011_lr0.003_t0.14.md): exit 0, 8.4 min; final ranking statistic 0.8419; Gundam 0.552 (peak 0.621 at round 2)
- 20:19 · [lr0.003_t0.28 done](bench_notes/2026-11-22_2019_lr0.003_t0.28.md): exit 0, 8.1 min; final ranking statistic 0.8045; Gundam 0.529 (peak 0.590 at round 1)
- 20:25 · [batch 1 wrap-up](bench_notes/2026-11-22_2025_batch1_wrapup.md): 24/24 runs done, 3 h 23 min, no retries. Five cells beat the base past the bar on one seed, all at learning rate 1e-3 or 3e-3 with τ ≤ 0.07; best lr0.003_t0.0175 0.8684 (+0.014). τ 0.14 and 0.28 are worse at every learning rate. Gundam peaks at round 0-2 in every cell

### 2026-11-23 · Re-centring after batch 1 (PI, with the human)

Batch 1's best cell by the ranking statistic is lr0.003_t0.0175 (0.8684,
+0.014 on seed 0; [wrap-up](bench_notes/2026-11-22_2025_batch1_wrapup.md)).
The rule fixed before launch re-runs only that cell on 2 more seeds.

**Deviation, agreed with the human:** the runner-up, lr0.001_t0.0175
(0.8675), is also re-run on seeds 1 and 2. Reasons:
- the two cells are 0.0009 apart on one seed each, far inside the seed
  SD (0.0040), so the rule's "best cell" is a coin toss between them;
- lr 3e-3 is the edge of the grid;
- lr0.001_t0.0175 is also past Gundam's bar (0.594).

The bar is unchanged. A cell qualifies only if its 3-seed mean beats
the base (0.8547) by more than 0.008, so it needs at least 0.8627. If
both qualify, the base moves to the higher 3-seed mean. If neither does,
the base stays. Picking the better of two qualifying cells adds a little
of the selection bias the rule was written to limit. Both cells are
reported with their 3-seed means and SDs, so a reader can judge.

Runs: `configs/recentre/` (4 configs: batch 1's launch configs with
`seed` 1 or 2 and their own run directories; the holdout and evaluation
seeds stay 0, as in batch 0). Queue order: lr0.003_t0.0175_s1, _s2, then
lr0.001_t0.0175_s1, _s2; about 35 min.
- 08:56 · [lr0.003_t0.0175_s1 done](bench_notes/2026-11-23_0856_lr0.003_t0.0175_s1.md): exit 0, 21.7 min; final ranking statistic 0.8748; Gundam 0.608 (peak 0.616 at round 7)
- 09:05 · [lr0.003_t0.0175_s2 done](bench_notes/2026-11-23_0905_lr0.003_t0.0175_s2.md): exit 0, 8.6 min; final ranking statistic 0.8692; Gundam 0.564 (peak 0.596 at round 5)
- 09:13 · [lr0.001_t0.0175_s1 done](bench_notes/2026-11-23_0913_lr0.001_t0.0175_s1.md): exit 0, 7.8 min; final ranking statistic 0.8684; Gundam 0.591 (peak 0.591 at round 9)
- 09:21 · [lr0.001_t0.0175_s2 done](bench_notes/2026-11-23_0921_lr0.001_t0.0175_s2.md): exit 0, 7.8 min; final ranking statistic 0.8672; Gundam 0.580 (peak 0.592 at round 2)
- 09:25 · [re-centring seeds wrap-up](bench_notes/2026-11-23_0925_recentre_wrapup.md): 4/4 runs done, 47 min. 3-seed means: lr0.003_t0.0175 0.8708 ± 0.0035, lr0.001_t0.0175 0.8677 ± 0.0006; both clear the bar (0.8627). Gundam 0.585 and 0.589, neither past its bar (0.592)

### 2026-11-23 · Base moved; batch 2 regenerated and split into chunks (PI, with the human)

**Base move.** Under the re-centring rule, both cells qualify. The base
moves to the higher 3-seed mean, **lr0.003_t0.0175**: `head_lr` 3e-3, τ
0.0175, ranking statistic 0.8708 ± 0.0035
([wrap-up](bench_notes/2026-11-23_0925_recentre_wrapup.md)). The human
agreed on 2026-11-23 ("Ok, let's start working our way through the
Batch 2"). Recorded for the reader:
- lr0.001_t0.0175 is within noise of the new base (0.8677 ± 0.0006,
  0.0031 lower) and has a tighter seed spread;
- **the edge rule does not fire for learning rate or τ.** Both are at
  an end of batch 1's grid, but neither beats its neighbour by more
  than 2 × the seed spread (0.008): lr 3e-3 against 1e-3 is +0.0031 on
  3 seeds; τ 0.0175 against 0.035 at lr 3e-3 is +0.003 on 1 seed. So
  no extra values are added, and both knobs are reported as flat at
  the edge, not as bracketed.

**The reference for batch 2.** Each probe is compared with the new
base's 3-seed mean, 0.8708 on the ranking statistic and 0.585 on
Gundam. A probe within 2 × batch 0's seed SD (0.0040 and 0.016) is
"no clear difference".

**Configs.** `analysis/make_probe_configs.py --batch 2 --head-lr 0.003
--temperature 0.0175`. The 55 probes that kept their names changed
only `head_lr` and `temperature` (2 lines each). The four width ×
learning-rate checks are renamed for the new centre, ×⅓ and ×3:
`width{128,4096}_lr0.001` and `_lr0.009`. The old `_lr0.0001` and
`_lr0.0009` files are removed. The B probes scale to
3e-3 × √(B / 1,024), so 1.06e-3 at B = 128 up to 8.5e-3 at B = 8,192.
The structural `--check` results (empty sources) do not depend on the
learning rate or τ, so they stand.

**Divergence watch.** Gradient clipping is off (`max_grad_norm: null`),
and two probes run above any learning rate tried so far: B8192
(8.5e-3) and width4096_lr0.009 (9e-3). Each runs first in its chunk,
and its log is checked after its first rounds. If the loss is NaN, or
rising past round 0's, the run is stopped and recorded as a result
(the learning rate the probe cannot train at), not retried.

**Cost, re-estimated.** The 8.2 h figure in the batch 1 wrap-up was a
flat 8.3 min per probe. Large B and wide heads are slower. The
B-check of 2026-11-19 measured 2.5 ms/step at B = 1,024, 5.3 at 2,048
and 13.5 at 4,096. Width 4,096 has about 54.5M parameters, 41 × the
base. V8 encodes four new slots once (about 25 min). The new estimate
is about 12-13 h, in line with the Method's 10-12 h. Each probe's
estimate is replaced by its measured time as runs finish.

**Chunks** (the human's request: about 2 h each, not one night). Each
chunk is run by `lab_technician` and ends with a chunk wrap-up bench
note (`collect_probes.py`, with a table per finished knob). The next
chunk starts only when the human says so. Chunks are grouped by knob,
so each wrap-up covers whole knobs:

| chunk | probes | estimate |
|---|---|---|
| 1 | B8192, B128, B256, B512, B2048, B4096 | about 2 h 10 min |
| 2 | k4, k8, k16, self_off, self_16to1, self_4to1, self_2to1, self_1to1, self_1to4, decks_only, decks_teacher_4to1, decks_teacher_1to4, teacher_only | about 1 h 50 min |
| 3 | topk4, topk8, topk16, topk64, topk128, cos0.99, cos0.95, cos0.9, cos0.8, cos0.6, cos0.4, teacher_kl, weighted_neighbours | about 1 h 50 min |
| 4 | width4096, width128, width256, width1024, width2048, teacher_kl_w2048 | about 2 h |
| 5 | depth1, depth2, depth6, depth12, out64, out128, out512, out1024, balance_cards, balance_uniform, tdim32, tdim64, tdim256, tdim512 | about 2 h 10 min |
| 6 | V1, V2, V8, width128_lr0.001, width128_lr0.009 | about 1 h 10 min |
| 7 | width4096_lr0.009, width4096_lr0.001 | about 1 h 50 min |

Chunks 6 and 7 are re-packed once chunks 1-5 have measured the slow
probes.
- 11:14 · [B8192 done](bench_notes/2026-11-23_1114_B8192.md): exit 0, 90.0 min; final ranking statistic 0.8686; Gundam 0.585 (peak 0.605 at round 2)
- 11:22 · [B128 done](bench_notes/2026-11-23_1122_B128.md): exit 0, 7.8 min; final ranking statistic 0.8511; Gundam 0.589 (peak 0.615 at round 3)
- 13:41 · [B256 done](bench_notes/2026-11-23_1341_B256.md): exit 0, 7.7 min; final ranking statistic 0.8547; Gundam 0.598 (peak 0.599 at round 8)
- 13:49 · [B512 done](bench_notes/2026-11-23_1349_B512.md): exit 0, 7.8 min; final ranking statistic 0.8705; Gundam 0.588 (peak 0.615 at round 1)
- 14:01 · [B2048 done](bench_notes/2026-11-23_1401_B2048.md): exit 0, 11.9 min; final ranking statistic 0.8707; Gundam 0.580 (peak 0.598 at round 2)
- 14:28 · [B4096 done](bench_notes/2026-11-23_1428_B4096.md): exit 0, 26.2 min; final ranking statistic 0.8667; Gundam 0.606 (peak 0.612 at round 2)
- 14:40 · [batch 2 chunk 1 wrap-up (batch size B)](bench_notes/2026-11-23_1440_batch2_chunk1_wrapup.md): 6/6 runs done, 151 min of runs. B128 and B256 below the base past the bar (−0.020, −0.016); B512-B8192 within noise (−0.004 to +0.000). Above B = 1,024 each step is slower (5.2-51 ms) and behind the base at equal time. Gundam: no trend. Figure `results/batch2_batch_size.png`
- 14:36 · Chunk 2 launched (the human, 2026-11-23: "Yes please start"): 13 probes (group size k, `self_pairs` ratio, decks : teacher), queue estimate 121 min. The human asked that the per-knob figures be kept for later review: each is committed in `results/` as `batch2_<knob>.png` and each chunk wrap-up embeds its figures.
- 14:43 · [k4 done](bench_notes/2026-11-23_1443_k4.md): exit 0, 7.7 min; final ranking statistic 0.8532; Gundam 0.585 (peak 0.593 at round 7)
- 14:51 · [k8 done](bench_notes/2026-11-23_1451_k8.md): exit 0, 7.7 min; final ranking statistic 0.8050; Gundam 0.555 (peak 0.589 at round 0)
- 14:59 · [k16 done](bench_notes/2026-11-23_1459_k16.md): exit 0, 7.7 min; final ranking statistic 0.8102; Gundam 0.546 (peak 0.578 at round 0)
- 15:07 · [self_off done](bench_notes/2026-11-23_1507_self_off.md): exit 0, 7.7 min; final ranking statistic 0.8217; Gundam 0.572 (peak 0.582 at round 1)
- 15:15 · [self_16to1 done](bench_notes/2026-11-23_1515_self_16to1.md): exit 0, 7.7 min; final ranking statistic 0.8545; Gundam 0.585 (peak 0.597 at round 2)
- 15:23 · [self_4to1 done](bench_notes/2026-11-23_1523_self_4to1.md): exit 0, 7.8 min; final ranking statistic 0.8686; Gundam 0.572 (peak 0.610 at round 2)
- 15:31 · [self_2to1 done](bench_notes/2026-11-23_1531_self_2to1.md): exit 0, 7.7 min; final ranking statistic 0.8612; Gundam 0.635 (peak 0.638 at round 6)
- 15:39 · [self_1to1 done](bench_notes/2026-11-23_1539_self_1to1.md): exit 0, 7.6 min; final ranking statistic 0.8614; Gundam 0.607 (peak 0.625 at round 2)
- 15:47 · [self_1to4 done](bench_notes/2026-11-23_1547_self_1to4.md): exit 0, 7.6 min; final ranking statistic 0.8534; Gundam 0.600 (peak 0.627 at round 2)
- 15:55 · [decks_only done](bench_notes/2026-11-23_1555_decks_only.md): exit 0, 7.7 min; final ranking statistic 0.8691; Gundam 0.564 (peak 0.587 at round 2)
- 16:03 · [decks_teacher_4to1 done](bench_notes/2026-11-23_1603_decks_teacher_4to1.md): exit 0, 7.7 min; final ranking statistic 0.8694; Gundam 0.577 (peak 0.609 at round 2)
- 16:11 · [decks_teacher_1to4 done](bench_notes/2026-11-23_1611_decks_teacher_1to4.md): exit 0, 7.8 min; final ranking statistic 0.8603; Gundam 0.562 (peak 0.598 at round 0)
- 16:19 · [teacher_only done](bench_notes/2026-11-23_1619_teacher_only.md): exit 0, 7.5 min; final ranking statistic 0.8107; Gundam 0.583 (peak 0.586 at round 2)
- 16:20 · [batch 2 chunk 2 wrap-up (group size k, self-pairs, decks : teacher)](bench_notes/2026-11-23_1620_batch2_chunk2_wrapup.md): 13/13 runs done, 103 min. k: k4 −0.018, k8 −0.066, k16 −0.061 (k = 2 best, at the edge). Self-pairs: bracketed at 8:1-4:1; off −0.049; self_2to1 Gundam +0.051 (the only Gundam past its bar above). Decks : teacher: 4:1 and decks only within noise, 1:4 −0.010, teacher only −0.060. Figures `results/batch2_group_size.png`, `batch2_self_pairs.png`, `batch2_decks_teacher.png`
- 16:40 · **The human on batch 2's purpose and the k edge** (2026-11-23): "Generally the goal is to understand the low precision results of these various knobs. Then we'll pick a few key points we want to explore deeply and do a grid search around them in higher precision." So batch 2 stays a one-seed survey: no k = 3 is added although k = 2 is at the edge, and edge cases are noted for the later high-precision grid rather than filled in now.
- 16:40 · Chunk 3 launched (the human: "Go for the next chunk"): 13 probes (neighbour top-k, cosine threshold, teacher_kl, weighted_neighbours), queue estimate 105 min, from chunk 2's measured 7.5-7.8 min per probe.
- 18:45 · [topk4 done](bench_notes/2026-11-23_1845_topk4.md): exit 0, 7.9 min; final ranking statistic 0.8508; Gundam 0.574 (peak 0.618 at round 2)
- 18:53 · [topk8 done](bench_notes/2026-11-23_1853_topk8.md): exit 0, 8.2 min; final ranking statistic 0.8623; Gundam 0.574 (peak 0.632 at round 2)
- 19:02 · [topk16 done](bench_notes/2026-11-23_1902_topk16.md): exit 0, 8.4 min; final ranking statistic 0.8630; Gundam 0.602 (peak 0.607 at round 8)
- 19:11 · [topk64 done](bench_notes/2026-11-23_1911_topk64.md): exit 0, 8.3 min; final ranking statistic 0.8713; Gundam 0.584 (peak 0.609 at round 5)
- 19:19 · [topk128 done](bench_notes/2026-11-23_1919_topk128.md): exit 0, 8.3 min; final ranking statistic 0.8634; Gundam 0.589 (peak 0.611 at round 5)
- 19:28 · [cos0.99 done](bench_notes/2026-11-23_1928_cos0.99.md): exit 0, 8.1 min; final ranking statistic 0.8618; Gundam 0.588 (peak 0.596 at round 7)
- 19:36 · [cos0.95 done](bench_notes/2026-11-23_1936_cos0.95.md): exit 0, 8.4 min; final ranking statistic 0.8654; Gundam 0.576 (peak 0.615 at round 1)
- 19:45 · [cos0.9 done](bench_notes/2026-11-23_1945_cos0.9.md): exit 0, 8.4 min; final ranking statistic 0.8617; Gundam 0.568 (peak 0.597 at round 2)
- 19:54 · [cos0.8 done](bench_notes/2026-11-23_1954_cos0.8.md): exit 0, 8.5 min; final ranking statistic 0.8622; Gundam 0.577 (peak 0.586 at round 1)
- 20:02 · [cos0.6 done](bench_notes/2026-11-23_2002_cos0.6.md): exit 0, 8.4 min; final ranking statistic 0.8597; Gundam 0.598 (peak 0.607 at round 8)
- 20:11 · [cos0.4 done](bench_notes/2026-11-23_2011_cos0.4.md): exit 0, 8.5 min; final ranking statistic 0.8576; Gundam 0.603 (peak 0.610 at round 7)
- 20:20 · [teacher_kl done](bench_notes/2026-11-23_2020_teacher_kl.md): exit 0, 8.7 min; final ranking statistic 0.8494; Gundam 0.597 (peak 0.614 at round 6)
- 20:28 · [weighted_neighbours done](bench_notes/2026-11-23_2028_weighted_neighbours.md): exit 0, 7.7 min; final ranking statistic 0.8585; Gundam 0.590 (peak 0.619 at round 2)
- 20:29 · [batch 2 chunk 3 wrap-up (teacher neighbours: top-k, cosine threshold, loss, weighting)](bench_notes/2026-11-23_2029_batch2_chunk3_wrapup.md): 13/13 runs done, 111 min (started 2 h after the launch line). top_k: 4 −0.020, 8 −0.009, 16 −0.008, 64 +0.001, 128 −0.007 (plateau at 32-64). Cosine thresholds 0.99-0.4: all −0.005 to −0.013. teacher_kl −0.021; weighted_neighbours −0.012. Gundam within its bar for all 13. Figures `results/batch2_teacher_top_k.png`, `batch2_teacher_cosine_threshold.png`, `batch2_teacher_loss.png`, `batch2_weighted_neighbours.png`
- 2026-11-24 08:10 · Chunk 4 launched (the human: "Ok, go for chunk 4 now please"): 6 probes (head width 128, 256, 1024, 2048, 4096; teacher_kl at width 2048), queue estimate 120 min. width4096 runs first, so its measured time checks the estimates for the wide heads.
- 09:08 · [width4096 done](bench_notes/2026-11-24_0908_width4096.md): exit 0, 57.0 min; final ranking statistic 0.8978; Gundam 0.617 (peak 0.627 at round 2)
- 09:16 · [width128 done](bench_notes/2026-11-24_0916_width128.md): exit 0, 7.8 min; final ranking statistic 0.8346; Gundam 0.582 (peak 0.608 at round 6)
- 09:24 · [width256 done](bench_notes/2026-11-24_0924_width256.md): exit 0, 7.8 min; final ranking statistic 0.8486; Gundam 0.567 (peak 0.611 at round 2)
- 09:34 · [width1024 done](bench_notes/2026-11-24_0934_width1024.md): exit 0, 10.1 min; final ranking statistic 0.8827; Gundam 0.605 (peak 0.609 at round 4)
- 09:55 · [width2048 done](bench_notes/2026-11-24_0955_width2048.md): exit 0, 20.3 min; final ranking statistic 0.8911; Gundam 0.597 (peak 0.605 at round 1)
- 10:16 · [teacher_kl_w2048 done](bench_notes/2026-11-24_1016_teacher_kl_w2048.md): exit 0, 20.6 min; final ranking statistic 0.8881; Gundam 0.590 (peak 0.608 at round 5)
- 10:17 · [batch 2 chunk 4 wrap-up (head width; teacher_kl at width 2048)](bench_notes/2026-11-24_1017_batch2_chunk4_wrapup.md): 6/6 runs done, 125 min. width: 128 −0.036, 256 −0.022, 1024 +0.012, 2048 +0.020, 4096 +0.027 (rising over the whole range, best at the widest end). At about 300 s of training (the base's whole run) width1024 matches the base and 2048/4096 are below it. teacher_kl at 2048: 0.003 below info_nce at 2048 (−0.021 at 512). Gundam within its bar except width4096 (+0.032). Figure `results/batch2_width.png`
- 2026-11-24 11:26 · **The human on chunk 4** (2026-11-24): "Seems like larger is better on head width. Noted." Chunk 5 launched ("Let's move on to chunk 5 now please"): 14 probes (depth 1, 2, 6, 12; output size 64, 128, 512, 1024; balance by cards or uniform; teacher dimension 32, 64, 256, 512), queue estimate 125 min. depth12 runs first, so its measured time checks the estimate.
- 11:39 · [depth12 done](bench_notes/2026-11-24_1139_depth12.md): exit 0, 12.5 min; final ranking statistic 0.8914; Gundam 0.590 (peak 0.596 at round 0)
- 11:46 · [depth1 done](bench_notes/2026-11-24_1146_depth1.md): exit 0, 6.8 min; final ranking statistic 0.8456; Gundam 0.573 (peak 0.611 at round 2)
- 11:54 · [depth2 done](bench_notes/2026-11-24_1154_depth2.md): exit 0, 7.3 min; final ranking statistic 0.8548; Gundam 0.604 (peak 0.605 at round 6)
- 12:03 · [depth6 done](bench_notes/2026-11-24_1203_depth6.md): exit 0, 9.2 min; final ranking statistic 0.8802; Gundam 0.604 (peak 0.604 at round 9)
- 12:11 · [out64 done](bench_notes/2026-11-24_1211_out64.md): exit 0, 7.7 min; final ranking statistic 0.8726; Gundam 0.575 (peak 0.620 at round 1)
- 12:19 · [out128 done](bench_notes/2026-11-24_1219_out128.md): exit 0, 7.7 min; final ranking statistic 0.8635; Gundam 0.582 (peak 0.594 at round 0)
- 12:27 · [out512 done](bench_notes/2026-11-24_1227_out512.md): exit 0, 7.9 min; final ranking statistic 0.8660; Gundam 0.576 (peak 0.612 at round 2)
- 12:36 · [out1024 done](bench_notes/2026-11-24_1236_out1024.md): exit 0, 8.9 min; final ranking statistic 0.8670; Gundam 0.588 (peak 0.607 at round 4)
- 12:44 · [balance_cards done](bench_notes/2026-11-24_1244_balance_cards.md): exit 0, 7.8 min; final ranking statistic 0.8371; Gundam 0.587 (peak 0.619 at round 2)
- 12:52 · [balance_uniform done](bench_notes/2026-11-24_1252_balance_uniform.md): exit 0, 7.7 min; final ranking statistic 0.8723; Gundam 0.568 (peak 0.599 at round 1)
- 13:05 · [tdim32 done](bench_notes/2026-11-24_1305_tdim32.md): exit 0, 12.1 min; final ranking statistic 0.8631; Gundam 0.600 (peak 0.626 at round 2)
- 13:18 · [tdim64 done](bench_notes/2026-11-24_1318_tdim64.md): exit 0, 12.8 min; final ranking statistic 0.8646; Gundam 0.597 (peak 0.604 at round 6)
- 13:46 · [tdim256 done](bench_notes/2026-11-24_1346_tdim256.md): exit 0, 27.6 min; final ranking statistic 0.8586; Gundam 0.599 (peak 0.607 at round 2)
- 13:50 · [batch 2 chunk 5 wrap-up (depth, output dimension, game balance, teacher dimension)](bench_notes/2026-11-24_1350_batch2_chunk5_wrapup.md): 13/14 runs done, 139 min; **tdim512 not launched** (teacher builds grow with dimension: 1,192 s at 256; 512 could take 40-80 min), left queued for the human. depth: 1 −0.025, 2 −0.016, 6 +0.009, 12 +0.021 (rising over the whole range; ties the base at matched training time). Output dimension 64-1,024: all within the bar. Game balance: ∝ cards −0.034, uniform +0.001; per-game scores move as predicted. Teacher dim: 32 −0.008, 64 −0.006, 256 −0.012. Gundam within its bar for all 13. Figures `results/batch2_depth.png`, `batch2_output_dimension.png`, `batch2_game_balance.png`, `batch2_teacher_dim.png`
- 2026-11-24 14:01 · Chunk 6 launched with tdim512 (the human: "Ok, let's go for chunk 6 now with tdim512 please"): 6 probes (tdim512; V = 8, 1, 2; width128 at head_lr 0.001 and 0.009), queue estimate 135 min. tdim512 runs first, estimated at 70 min (teacher builds 40-80 min, from the tdim256 trend); its hang limit is 3 × that.
- 14:50 · [tdim512 done](bench_notes/2026-11-24_1450_tdim512.md): exit 0, 48.5 min; final ranking statistic 0.8712; Gundam 0.579 (peak 0.601 at round 1)
- 15:27 · [V8 done](bench_notes/2026-11-24_1527_V8.md): exit 0, 37.0 min; final ranking statistic 0.8694; Gundam 0.584 (peak 0.600 at round 2)
- 15:34 · [V1 done](bench_notes/2026-11-24_1534_V1.md): exit 0, 7.0 min; final ranking statistic 0.8494; Gundam 0.539 (peak 0.607 at round 0)
- 15:42 · [V2 done](bench_notes/2026-11-24_1542_V2.md): exit 0, 7.3 min; final ranking statistic 0.8740; Gundam 0.580 (peak 0.585 at round 5)
- 15:50 · [width128_lr0.001 done](bench_notes/2026-11-24_1550_width128_lr0.001.md): exit 0, 7.9 min; final ranking statistic 0.8330; Gundam 0.568 (peak 0.589 at round 0)
- 15:58 · [width128_lr0.009 done](bench_notes/2026-11-24_1558_width128_lr0.009.md): exit 0, 7.8 min; final ranking statistic 0.8307; Gundam 0.570 (peak 0.598 at round 3)
- 16:00 · [batch 2 chunk 6 wrap-up (teacher dimension 512, variants V, width128 learning rates)](bench_notes/2026-11-24_1600_batch2_chunk6_wrapup.md): 6/6 runs done, 117 min. tdim512 +0.000 (teacher dim 32-512: no trend; only 256 past the bar). V: 1 −0.021 (Gundam −0.046, no self pairs), 2 +0.003, 8 −0.001. width 128 at head_lr 0.001/0.003/0.009: 0.833/0.835/0.831. The four probes without self pairs share the lowest spread of batch 2. Three corrections to the V1 page. Figures `results/batch2_teacher_dim.png` (redrawn), `batch2_variants.png`
- 16:20 · Chunk 7.1 launched (the human: "Ok, do just 7.1 in ~1 hour please"): width4096_lr0.009 only, estimated 57 min from width4096's measured time; its hang limit is 3 × that. The highest head_lr tried at the widest head, so its log is checked for NaN or a loss rising past round 0's after the first rounds. width4096_lr0.001 (7.2) stays unqueued until the human asks.
- 17:58 · [width4096_lr0.009 done](bench_notes/2026-11-24_1758_width4096_lr0.009.md): exit 0, 57.1 min; final ranking statistic 0.8940; Gundam 0.598 (peak 0.617 at round 2). No divergence. The page also notes that the 16:20 launch line above has the wrong time: the run started at 17:01.
- 2026-11-25 · **Batch 3 designed and launched (PI).** The human, after reviewing batch 2: chunk 7.2 (width4096_lr0.001) dropped as unlikely to separate from one-seed noise (learning rate moved the final by ≤ 0.004 at every width tried); then "do whatever experiments you think are useful for helping to learn more about how to improve the training / models going forward", unattended for several hours. No hill climbing: one seed's 0.008 bar is as large as every non-capacity effect left, so a greedy climb would follow noise. Batch 3 instead targets the questions whose answers change a decision. Same centre as batch 2 (lr0.003_t0.0175); configs `configs/batch3/` from `make_probe_configs.py --batch 3`; 17 runs, queue estimate 272 min; hang limit 3 × each estimate.
  - **(A) Depth × training length** (the main question: width and depth beat the base only with more training time, and the base is still rising at 100k steps). Depth 3, 6, 12 at 200k and 300k steps (`schedule.max_rounds` 20 and 30; the cosine decay spans the whole run), plus depth 24 at 100k (depth was still rising at 12). With batch 2's 100k points this gives a frontier of final ranking statistic against training seconds, one line per depth. One seed per point; the reading rests on the trend across points.
  - **(B) Seeds 1 and 2** of depth6 (the likely new centre, +0.009, just past the bar), decks_only (does the teacher earn its place?) and self_2to1 (the one Gundam value past its bar, +0.051).
  - **(C) The two open edges** from batch 1, where the best value sat at the end of the range tried: temperature 0.00875 (half the lowest tried) and head_lr 0.009 (3 × the highest), each at the centre.
  - **(D) Two flat knobs on a deeper head** (were they flat because the head is small?): decks_only at depth 12, and B = 4,096 at depth 6 (head_lr scaled by √(B / 1,024), as in batch 2).
  - **Predictions, written before any run:** (A1) the base keeps rising with steps: steps300k is above the base's 3-seed mean by more than the bar. (A2) At equal training time, more depth wins over more steps: depth6_steps200k (about 740 s of training) is at or above steps300k (about 840 s). (A3) The depth gain survives longer training: depth12_steps300k is the highest final of the batch. (A4) depth24 is within the bar of depth12 (the depth gain flattens). (B1) depth6's 3-seed mean is at least 0.005 above the base's. (B2) decks_only's 3-seed mean is within 0.008 of the base's. (B3) self_2to1's 3-seed Gundam mean falls back to within 0.031 of the base's. (C) Both edges are within the bar of the centre or below it. (D) decks_only_depth12 is within the bar of depth12, and B4096_depth6 within the bar of depth6. If D's knobs separate on the deeper head, "the head was too small" explains batch 2's flat knobs; if not, it does not.
  - **Run order:** A, then B, C, D, so the main question is answered first if the queue stops early.
- 06:40 · [steps200k done](bench_notes/2026-11-25_0640_steps200k.md): exit 0, 19.4 min; final ranking statistic 0.8732; Gundam 0.599 (peak 0.610 at round 10)
- 07:02 · [steps300k done](bench_notes/2026-11-25_0702_steps300k.md): exit 0, 20.9 min; final ranking statistic 0.8728; Gundam 0.594 (peak 0.601 at round 26)
- 07:20 · [depth6_steps200k done](bench_notes/2026-11-25_0720_depth6_steps200k.md): exit 0, 18.2 min; final ranking statistic 0.8862; Gundam 0.579 (peak 0.623 at round 11)
- 07:47 · [depth6_steps300k done](bench_notes/2026-11-25_0747_depth6_steps300k.md): exit 0, 26.3 min; final ranking statistic 0.8879; Gundam 0.586 (peak 0.610 at round 1)
- 08:11 · [depth12_steps200k done](bench_notes/2026-11-25_0811_depth12_steps200k.md): exit 0, 24.5 min; final ranking statistic 0.8931; Gundam 0.591 (peak 0.626 at round 2)
- 08:47 · [depth12_steps300k done](bench_notes/2026-11-25_0847_depth12_steps300k.md): exit 0, 35.8 min; final ranking statistic 0.8904; Gundam 0.579 (peak 0.617 at round 8)
- 09:08 · [depth24 done](bench_notes/2026-11-25_0908_depth24.md): exit 0, 19.8 min; final ranking statistic 0.8925; Gundam 0.602 (peak 0.619 at round 2)
- 09:18 · [depth6_s1 done](bench_notes/2026-11-25_0918_depth6_s1.md): exit 0, 10.2 min; final ranking statistic 0.8821; Gundam 0.604 (peak 0.613 at round 5)
- 09:28 · [depth6_s2 done](bench_notes/2026-11-25_0928_depth6_s2.md): exit 0, 9.7 min; final ranking statistic 0.8795; Gundam 0.580 (peak 0.593 at round 6)
- 09:36 · [decks_only_s1 done](bench_notes/2026-11-25_0936_decks_only_s1.md): exit 0, 8.0 min; final ranking statistic 0.8648; Gundam 0.573 (peak 0.603 at round 1)
- 09:45 · [decks_only_s2 done](bench_notes/2026-11-25_0945_decks_only_s2.md): exit 0, 8.2 min; final ranking statistic 0.8672; Gundam 0.593 (peak 0.612 at round 3)
- 09:53 · [self_2to1_s1 done](bench_notes/2026-11-25_0953_self_2to1_s1.md): exit 0, 8.3 min; final ranking statistic 0.8605; Gundam 0.624 (peak 0.638 at round 5)
- 10:02 · [self_2to1_s2 done](bench_notes/2026-11-25_1002_self_2to1_s2.md): exit 0, 8.3 min; final ranking statistic 0.8603; Gundam 0.607 (peak 0.612 at round 0)
- 10:10 · [t0.00875 done](bench_notes/2026-11-25_1010_t0.00875.md): exit 0, 8.1 min; final ranking statistic 0.8706; Gundam 0.565 (peak 0.591 at round 2)
- 10:19 · [lr0.009 done](bench_notes/2026-11-25_1019_lr0.009.md): exit 0, 8.4 min; final ranking statistic 0.8598; Gundam 0.587 (peak 0.596 at round 8)
- 10:33 · [decks_only_depth12 done](bench_notes/2026-11-25_1033_decks_only_depth12.md): exit 0, 13.3 min; final ranking statistic 0.8819; Gundam 0.576 (peak 0.613 at round 5)
- 10:36 · **Batch 3 extended by two runs (PI).** decks_only_depth12 came out 0.0095 below depth12 (one seed each), against 0.004 on 3 seeds at depth 3, which would mean the teacher's share grows with the head's depth (prediction D said within the bar). Seed 1 of depth12 and of decks_only_depth12 (`configs/batch3/`, about 13 min each) are queued after B4096_depth6, so the wrap-up can say whether the gap repeats. Covered by the human's instruction to run whatever is useful while away; the queue grows from 272 to about 300 min.
- 11:05 · [B4096_depth6 done](bench_notes/2026-11-25_1105_B4096_depth6.md): exit 0, 31.8 min; final ranking statistic 0.8717; Gundam 0.548 (peak 0.616 at round 2)
- 11:19 · [depth12_s1 done](bench_notes/2026-11-25_1119_depth12_s1.md): exit 0, 13.7 min; final ranking statistic 0.8884; Gundam 0.621 (peak 0.626 at round 2)
- 11:33 · [decks_only_depth12_s1 done](bench_notes/2026-11-25_1133_decks_only_depth12_s1.md): exit 0, 13.4 min; final ranking statistic 0.8845; Gundam 0.590 (peak 0.603 at round 5)
- 11:40 · [batch 3 wrap-up (depth × training length, seeds, edges, deeper-head interactions)](bench_notes/2026-11-25_1140_batch3_wrapup.md): 19/19 runs done, 312 min. Longer training does not lift the base (depth 3: 0.871, 0.873, 0.873 at 100k, 200k, 300k); each depth levels off at its own height (6: about 0.888; 12-24: 0.890-0.893), and depth 12 at 100k beats every longer, shallower run at less training time. 3 seeds: depth 6 +0.010; decks only −0.004 (−0.007 at depth 12 on 2 seeds); self pairs 2:1 −0.010 on the trained games and +0.037 on Gundam, both past their bars. Edges closed: temperature 0.00875 ±0.000, head_lr 0.009 −0.011. B4096 at depth 6 −0.009 (one seed, head_lr confound). 6 of 10 predictions hold. Figures `results/batch3_frontier.png`, `batch3_seeds.png`
- 2026-11-25 · **Interim takeaways after batch 3 (PI, agreed with the human).** Not yet Conclusions: the experiment stays open for one more step (below, once designed). From the [batch 3 wrap-up](bench_notes/2026-11-25_1140_batch3_wrapup.md) and batch 2:
  1. **Head capacity is the limit, not training time.** The base gains 0.002 from 2-3 × the steps (0.871, 0.873, 0.873), and each depth levels off at its own height.
  2. **Depth 12 at 100k steps is the working default:** 0.890 on 2 seeds, 3.7M head parameters, about 10 min a run. Width 2048 at depth 3 reaches the same 0.891 with 14.7M parameters and about twice the training time, so depth buys more per parameter than width. Depth gains stop between 12 and 24. Width 4096 (54.6M) is the best single run, 0.898.
  3. **Set aside:** teacher neighbours (≤ 0.007 at depth 3 and 12, within the bar), more variants V, batch size above 512, temperature and head_lr. None moves the ranking statistic past its bar at the centre, and the two re-checked on a deeper head (teacher, B) did not separate either.
  4. **Self-pair ratio is a trade, to be chosen on purpose:** 2:1 gives −0.010 on the trained games and +0.037 on Gundam (3 seeds each, both past their bars). Whether that is transfer in general or Gundam alone needs a second held-out game.
  5. **Batch size, the human's reading:** no gain above B = 512 may come from batches that approach a game's card vocabulary (at B = 4,096 a Slay the Spire 2 batch holds each of its 467 training cards about 9 times). Not tested here; recorded as a theory to develop in `experiments/TODO.md` ("Batch size against card vocabulary").
  6. **Ceiling about 0.89-0.90 with today's input.** Open here: whether width and depth add together. Beyond that, gains likely need a richer head input (token-level or per-field X) or the multi-card model.
- 2026-11-25 · **Batch 4, the scoring pass and the Gwent check designed and launched (PI).** The human: "go for this research over night starting now". The closing step before Conclusions. Same centre (lr0.003_t0.0175); configs `configs/batch4/` from `make_probe_configs.py --batch 4`; 7 runs, queue estimate about 205 min; hang limit 3 × each estimate.
  - **(A) Width × depth**, one seed each, in this order: width 1024 × depth 12, width 2048 × depth 12, width 1024 × depth 6, width 2048 × depth 6. With batch 2-3 this fills widths 512-2048 × depths 3-12. Two pairs match in head parameters (a residual block is about width² parameters): width 1024 × 12 (about 14M) against width 2048 × 3 (14.7M, 0.8911), and width 2048 × 12 (about 52M) against width 4096 × 3 (54.6M, 0.8978). They separate "more parameters" from "depth against width".
  - **(B) Self-pair ratio on the depth-12 default:** 2:1 at depth 12, seeds 0 and 1 (against depth12's 2 seeds), and 4:1 at depth 12, seed 0 (the base is 8:1).
  - **Predictions, written before any run:** (A1) width and depth add: width1024_depth12 is above both depth12's 2-seed mean (0.8899) and width1024 (0.8827), by at least 0.004 over the higher. (A2) At matched parameters depth beats width: width1024_depth12 ≥ width2048 (0.8911) and width2048_depth12 ≥ width4096 (0.8978); one seed each, so a gap under 0.008 is a lean, not a result. (A3) The gains flatten: no batch 4 run passes 0.905. (B1) The trade holds at depth 12: self_2to1_depth12's 2-seed mean is below depth12's 2-seed ranking statistic (0.8899) and above its 2-seed Gundam (0.6055). (B2) 4:1 at depth 12 lands between 8:1 and 2:1 on both measures.
  - **(C) Scoring pass** after the queue (no training): `scripts/score_encoders.py` with `configs/eval_styles.yaml`, evaluation `2026-11-22_resident_knob_sweeps_styles`, TEST split only (no `--final`). It scores each run's final head (`latest/`), so the numbers are on the same footing as the final ranking statistic, plus label recovery (nearest label centroid) on `cross_game.rarity_tier` (held out from training; MTG, Pokémon, Hearthstone, Flesh and Blood, Slay the Spire 2). Encoders fixed now: the frozen mean, untrained, base, V1, decks_only, teacher_only, teacher_kl, self_off, self_2to1, B4096, depth12, width4096 and all 7 batch 4 runs. The question: do the styles that are flat on deck AUC (teacher, V, self pairs) differ on labels?
  - **(D) The Gwent check**, the experiment's one use of the VALIDATION game: a separate evaluation `2026-11-22_resident_knob_sweeps_final` (`configs/eval_final.yaml`), scored once with `--final`, deck AUC plus Gwent faction, type and rarity tier labels. Finalists fixed now, by rule, before any batch 4 result: frozen mean; untrained; base; depth12 and depth12_s1; decks_only_depth12 and decks_only_depth12_s1; self_2to1_depth12 and self_2to1_depth12_s1; and the batch 4 width × depth run with the highest final ranking statistic. Nothing is tuned on Gwent afterwards. **Predictions:** (G1) every trained finalist beats the frozen mean and untrained on Gwent deck AUC. (G2) self pairs 2:1 at depth 12 beats depth 12 on Gwent deck AUC (2-seed means), so Gundam's transfer gain is not Gundam alone. (G3) Teacher neighbours do not help transfer: decks_only_depth12 is within 0.02 of depth12 on Gwent deck AUC (2-seed means).
- 21:44 · [incident: scoring check stopped for low memory](bench_notes/2026-11-25_2144_incident_scoring_memory_stop.md): the pre-queue check of the scoring pass was stopped by Claude Code's memory check while loading the text model; nothing scored. Not retried without the human; batch 4 goes ahead.
- 22:10 · [width1024_depth12 done](bench_notes/2026-11-25_2210_width1024_depth12.md): exit 0, 25.8 min; final ranking statistic 0.9008; Gundam 0.587 (peak 0.608 at round 2)
- 23:14 · [width2048_depth12 done](bench_notes/2026-11-25_2314_width2048_depth12.md): exit 0, 63.0 min; final ranking statistic 0.8974; Gundam 0.606 (peak 0.629 at round 2)
- 23:30 · [width1024_depth6 done](bench_notes/2026-11-25_2330_width1024_depth6.md): exit 0, 15.2 min; final ranking statistic 0.8923; Gundam 0.607 (peak 0.624 at round 2)
- 00:05 · [width2048_depth6 done](bench_notes/2026-11-26_0005_width2048_depth6.md): exit 0, 35.1 min; final ranking statistic 0.9001; Gundam 0.598 (peak 0.619 at round 1)
- 00:19 · [self_2to1_depth12 done](bench_notes/2026-11-26_0019_self_2to1_depth12.md): exit 0, 14.2 min; final ranking statistic 0.8792; Gundam 0.577 (peak 0.598 at round 2)
- 00:33 · [self_2to1_depth12_s1 done](bench_notes/2026-11-26_0033_self_2to1_depth12_s1.md): exit 0, 13.7 min; final ranking statistic 0.8741; Gundam 0.609 (peak 0.615 at round 7)
- 00:47 · [self_4to1_depth12 done](bench_notes/2026-11-26_0047_self_4to1_depth12.md): exit 0, 13.8 min; final ranking statistic 0.8807; Gundam 0.607 (peak 0.614 at round 4)
- 00:55 · [batch 4 wrap-up (width × depth, self pairs at depth 12)](bench_notes/2026-11-26_0055_batch4_wrapup.md): 7/7 runs done, 182 min. Width and depth add: width1024_depth12 0.9008, width2048_depth6 0.9001, width2048_depth12 0.8974, width1024_depth6 0.8923; a plateau near 0.900 from about 14M head parameters, and at about 53M depth 12 and depth 3 are level. Self pairs at depth 12 keep their cost on the trained games (2:1 −0.013, 4:1 −0.009) and lose their Gundam gain (2:1 0.593, 4:1 0.607, against 0.605 at 8:1). Predictions: A1, A3 hold; A2 half; B1 fails; B2 half. The scoring pass and the Gwent check have not run (memory stop, 21:44); configs ready. Figures `results/batch4_width_depth.png`, `batch4_self_pairs.png`
- 2026-11-26 · **Scoring pass and Gwent check approved (PI).** The human, after the batch 4 wrap-up: "evaluation module is a go", noting that the memory stop of 2026-11-25 21:44 can happen when the computer goes into pre-sleep mode. Part C (`configs/eval_styles.yaml`, all 19 encoders, TEST only) runs now; part D (`configs/eval_final.yaml`, `--final`) follows, with the finalists and predictions G1-G3 as written on 2026-11-25. The human also asked why width 4096 was not tried deeper: at 31.8 ms per step, depth 6 and 12 would take about 1.8 h and 3.5 h per seed, and batch 4 put width 2048 × depth 12 (52.5M) level with width 4096 × depth 3 (54.6M), both on the plateau near 0.900; width 4096 × depth 6 stays a candidate edge probe after the evaluation.
- 09:20 · [incident: scoring pass stopped for low memory again](bench_notes/2026-11-26_0920_incident_scoring_memory_stop_2.md): stopped about two minutes in, after all 18 model-backed encoders had loaded; nothing scored. Likely the scorer's footprint growing with the number of encoders it loads (one full model each). Not retried; a split re-run (3-4 encoders per process) proposed to the human.
- 09:40 · **Scoring split into parts (PI, approved by the human).** The scoring pass and then the Gwent check run as processes of 4 encoders each (`data/runs/2026-11-22_resident_knob_sweeps/scoring/run_parts.py`: part configs are slices of `configs/eval_styles.yaml` and `configs/eval_final.yaml`, identical settings, written under `scoring/parts/`), with the lowest free RAM per part logged. Each encoder is still scored once on each split; the Gwent check starts only if every scoring part succeeds. The scorer's memory growth is a bug to fix later (`src/evaluation/TODO.md`, Device scoring follow-ups).
- 10:10 · [evaluation: scoring pass and Gwent check](bench_notes/2026-11-26_1010_evaluation.md): 8 parts, all exit 0, about 6.5 GB per 4-encoder part. The frozen mean leads every encoder on Gwent (deck AUC 0.632 against 0.578-0.600 for trained heads; faction 0.846 against 0.48-0.61) and on rarity-tier recovery in the trained games (lift +0.300 against at most +0.169). Among trained heads, decks only and self pairs 2:1 transfer best; the depth-12 heads worst on Gwent. G1 fails; G2 holds (+0.012); G3 holds as written (+0.018, in favour of dropping the teacher). Tables `results/eval_styles.csv`, `results/eval_final.csv`
- 10:20 · **Correction to the [evaluation bench note](bench_notes/2026-11-26_1010_evaluation.md) (PI).** (1) "On Gundam, the trained heads sit 0.006-0.060 above the frozen mean (0.575)" is wrong: the trained heads range 0.539-0.635 on Gundam, and three are below the frozen mean (V1 0.539, decks_only 0.564, self_off 0.572). (2) The heads below Gwent's type majority baseline (0.744) also include depth12_s1 (0.696). (3) "Trained heads are at or below untrained on Gwent deck AUC" has one exception, decks_only_depth12_s1 (0.600 against 0.597), as the note's G1 row says.
- 2026-11-26 · **Concluded (PI, with the human).** The human agreed with the reading of the evaluation: stop selecting on trained-game deck AUC alone ("I think this is the big one. We need a better training metric"), drop the teacher, keep V and self pairs as defaults; and expects deeper and wider heads to pay off once transfer is protected. Next steps named by the human, promoted to `experiments/TODO.md`: a better selection statistic; a head that keeps the frozen information; a mixed contrastive + metric diet on the resident trainer (which needs resident versions of the metric dojos). Added `analysis/metric_correlations.py` (`results/metric_correlations.csv`) for the selection-statistic question, from the evaluation tables already on file. Results, Conclusions and Open questions written; experiment-critic run in conclusion mode before the commit.
- 2026-11-26 · **Conclusion review (PI).** experiment-critic, conclusion mode: three blocking items fixed before the commit (Part 2's verdict now states the changed protocol and that the transfer evidence comes mostly from the depth-12 variants; finding 1 reworded, since most of the Gwent deck-AUC drop is already in the untrained head; the batch 1-2 predictions scored in Results), and the smaller ones (within-noise wording, one ms/step column, the B row's Gundam change, Recipe step 6, hardware, data sizes, the loose depth edge rule). The split runner of 09:40 (`data/runs/.../scoring/run_parts.py`, unversioned) is now `analysis/run_scoring_parts.py`, the same code with its paths made project-relative.

## Results

All numbers are final-round values from `results/probe_summary.csv`
(`analysis/collect_probes.py`) unless a table names another file. The
ranking statistic is TEST `deck_auc.heldout_anchor` averaged over 13
trained games. The no-clear-difference bar is 2 × batch 0's seed SD:
0.008 on the ranking statistic, 0.031 on Gundam. Most probes are one seed;
seeds are given where there are more.

**Controls** (`results/eval_styles.csv`, TEST, 14-game mean): frozen mean
0.661, untrained head 0.621; Gundam 0.575 and 0.562.

### Learning rate × temperature (batch 1, re-centring)

The original base (lr 3e-4, τ 0.07) scored 0.8547 ± 0.0040 (5 seeds).
lr 3e-3 × τ 0.0175 scored 0.8708 ± 0.0035 (3 seeds; +0.016,
`results/recentre_summary.csv`) and became the centre of batches 2-4
(the "base" below). τ 0.14 and 0.28 lose at every learning rate; 3e-5
loses everywhere (figure `results/batch1_lr_tau_grid.png`). The two edges
closed in batch 3: τ 0.00875 0.8706, head_lr 0.009 0.8598.

### One knob at a time (batch 2, around the base, 0.8708)

| knob (base value) | values → final ranking statistic | reading |
|---|---|---|
| batch size B (1,024) | 128 0.851, 256 0.855, 512 0.8705, 2,048 0.8707, 4,096 0.8667, 8,192 0.8686 | falls below 512, flat above (head_lr scaled with √B) |
| group size k (2) | 4 0.853, 8 0.805, 16 0.810 | k = 2 best |
| DATA:self_pairs (8:1) | off 0.822, 16:1 0.8545, 4:1 0.8686, 2:1 0.861 (3 seeds 0.8607), 1:1 0.861, 1:4 0.853 | bracketed; 4:1-8:1 best |
| decks:teacher (1:1) | decks only 0.869 (3 seeds 0.8670), 4:1 0.869, 1:4 0.860, teacher only 0.811 | flat from decks only to 1:1 |
| teacher top_k (32) | 4 0.851, 8 0.862, 16 0.863, 64 0.871, 128 0.863 | bracketed; 32-64 |
| teacher cosine threshold (none) | 0.99-0.4: 0.858-0.865 | every threshold below the base |
| teacher loss (info_nce) | teacher_kl 0.849; at width 2,048 0.888 (info_nce 0.891) | no gain |
| weighted_neighbours (off) | on 0.8585 | worse |
| width (512) | 128 0.835, 256 0.849, 1,024 0.883, 2,048 0.891, 4,096 0.898 | rising at depth 3 |
| depth (3) | 1 0.846, 2 0.855, 6 0.880 (3 seeds 0.8806), 12 0.891 (2 seeds 0.8899), 24 0.8925 | flat from 12 |
| output dimension (256) | 64 0.873, 128 0.8635, 512 0.866, 1,024 0.867 | flat |
| teacher dim (128) | 32 0.863, 64 0.865, 256 0.859, 512 0.871 | flat |
| game balance (≈ √cards) | ∝ cards 0.837, uniform 0.872 | ∝ cards worse |
| variants V (4) | 1 0.849, 2 0.874, 8 0.869 | V = 1 worse (it also turns self pairs off) |
| head_lr at width 128 / 4,096 | 128: 0.833, 0.835, 0.831 (×⅓, ×1, ×3); 4,096 × 3: 0.894 | head_lr 0.003 is the best tried at both widths (by 0.0016 at width 128, 0.004 at 4,096) |

Figures: `results/batch2_*.png`, one per knob. Run pages and chunk
wrap-ups in `bench_notes/` (Log, 2026-11-23 to 2026-11-24).

### Depth × training length (batch 3)

| depth | 100k steps | 200k | 300k |
|---|---:|---:|---:|
| 3 | 0.8708 (3 seeds) | 0.8732 | 0.8728 |
| 6 | 0.8806 (3 seeds) | 0.8862 | 0.8879 |
| 12 | 0.8899 (2 seeds) | 0.8931 | 0.8904 |

Figure `results/batch3_frontier.png`; wrap-up
[2026-11-25_1140](bench_notes/2026-11-25_1140_batch3_wrapup.md).

### Width × depth (batch 4, 100k steps)

| depth \ width | 512 | 1,024 | 2,048 | 4,096 |
|---|---:|---:|---:|---:|
| 3 | 0.8708, 1.3M | 0.8827, 4.2M | 0.8911, 14.7M | 0.8978, 54.6M |
| 6 | 0.8806, 2.1M | 0.8923, 7.4M | 0.9001, 27.3M | |
| 12 | 0.8899, 3.7M | 0.9008, 13.7M | 0.8974, 52.5M | |

Gundam over the grid 0.567-0.617. Figure `results/batch4_width_depth.png`;
wrap-up [2026-11-26_0055](bench_notes/2026-11-26_0055_batch4_wrapup.md).

### Self pairs × depth (batches 2-4)

| setting | seeds | ranking statistic | Gundam |
|---|---:|---:|---:|
| 8:1, depth 3 (base) | 3 | 0.8708 | 0.585 |
| 2:1, depth 3 | 3 | 0.8607 | 0.622 |
| 8:1, depth 12 | 2 | 0.8899 | 0.605 |
| 4:1, depth 12 | 1 | 0.8807 | 0.607 |
| 2:1, depth 12 | 2 | 0.8766 | 0.593 |

Figures `results/batch3_seeds.png`, `results/batch4_self_pairs.png`.

### Evaluation: label recovery and Gwent

From [the evaluation page](bench_notes/2026-11-26_1010_evaluation.md)
(with its correction in the Log, 2026-11-26 10:20), tables
`results/eval_styles.csv` (TEST) and `results/eval_final.csv` (Gwent,
VALIDATION, scored once). Rarity lift is nearest-label-centroid accuracy
on `cross_game.rarity_tier` minus the majority label, over five trained
games.

| encoder | trained deck AUC (TEST, 14 games) | rarity lift | Gwent deck AUC | Gwent faction (majority 0.193) |
|---|---:|---:|---:|---:|
| frozen mean | 0.6608 | +0.300 | 0.632 | 0.846 |
| untrained | 0.6214 | +0.176 | 0.597 | 0.620 |
| base | 0.8686 | +0.078 | 0.593 | 0.588 |
| V1 | 0.8415 | −0.018 | | |
| self_off | 0.8177 | −0.001 | | |
| teacher_only | 0.8117 | +0.026 | | |
| decks_only | 0.8697 | +0.169 | | |
| self_2to1 | 0.8637 | +0.130 | | |
| depth12 | 0.8931 | +0.067 | 0.580, 0.578 (2 seeds) | 0.498, 0.482 |
| decks_only_depth12 | | | 0.594, 0.600 (2 seeds) | 0.564, 0.610 |
| self_2to1_depth12 | 0.8806, 0.8759 | +0.099, +0.118 | 0.591, 0.592 (2 seeds) | 0.565, 0.579 |
| width1024_depth12 | 0.9023 | +0.067 | 0.586 | 0.517 |

On Gwent, the trained heads' mean cosine is 0.80-0.85 against 0.354 for
the frozen mean, and their effective rank 70-83 against 154. Predictions
G1-G3: G1 (every trained finalist beats the frozen mean and untrained on
Gwent) fails; G2 (self pairs 2:1 beats depth 12 on Gwent) holds, +0.012;
G3 (decks only within 0.02 of depth 12) holds as written, +0.018, in
favour of dropping the teacher.

### Which per-round measures go with transfer

Spearman correlations across encoders, `results/metric_correlations.csv`
(`analysis/metric_correlations.py`; 17 and 8 encoders, mostly one seed).

| measure | → rarity lift (17) | → Gwent deck AUC (8) | → Gwent faction (8) |
|---|---:|---:|---:|
| trained deck AUC | +0.44 (TEST) | −0.07 (VALIDATION) | −0.29 (VALIDATION) |
| trained effective rank (TEST) | +0.61 | +0.52 | +0.62 |
| Gundam deck AUC (TEST) | +0.40 | −0.46 | −0.24 |
| Gundam effective rank (TEST) | | −0.05 | +0.24 |

### The batch 1-2 predictions, scored

From the Method's prediction table (written before any results), against
the numbers above. "Within the bar" means within 0.008 of the base.

| knob | prediction | result | holds? |
|---|---|---|---|
| learning rate × τ | interior optimum at lr 3e-4 to 1e-3, τ 0.035-0.14; lower τ gives higher effective rank and lower mean cosine | best lr 3e-3 (9e-3 worse), τ 0.0175 (0.00875 equal); lower τ gives higher effective rank but **higher** mean cosine (about 0.78 at 0.0175, 0.16-0.19 at 0.07) | no (location); effective rank yes, mean cosine no |
| B | deck AUC rises to 2,048-4,096; ms/step flat to 1,024-2,048; VRAM grows with B | falls below 512, flat from 512 to 8,192; wall ms/step about 2.8 up to 512, 3.1 at 1,024, 5.2 at 2,048; VRAM 2.5 GiB to 2,048, 4.3 GiB at 8,192 | no (AUC); timing and VRAM yes |
| k | k = 4 equal to or slightly above k = 2; k ≥ 16 worse | k = 4 −0.018; k 8 and 16 −0.061 to −0.066 | no (k = 4); yes (k ≥ 16) |
| self pairs | AUC and effective rank rise with more self pairs to about 4:1; 1:1 and 1:4 fall; Gundam rises a little | rises from off to 8:1-4:1, falls at 1:1 and 1:4; Gundam +0.037 at 2:1 (3 seeds) | yes |
| decks : teacher | mixed equal to or above either alone; teacher only lowest effective rank | mixed 0.8708 against decks only 0.8670 (3 seeds), within the bar; teacher only 0.811 and effective rank 42.6 (decks only 63.9, base 54.9) | yes |
| top_k | inverted U, best at 16-64 | 4 and 128 lower; 32-64 best | yes |
| cosine threshold | 0.99 and 0.95 clearly worse; best at 0.8-0.6 | every threshold 0.858-0.865, no trend | no |
| teacher_kl | no clear difference at width 512 | −0.021 | no |
| weighted_neighbours | no clear difference | −0.012 | no |
| width | 128 worse; small gains, if any, above 512 | 128 −0.036; above 512 +0.012 to +0.027 at depth 3 | no (above 512) |
| depth | flat from 2 to 6; 1 slightly worse; 12 equal or worse | 2 −0.016, 6 +0.010, 12 +0.019 (2 seeds); 1 −0.025 | no |
| output dimension | 64 worse; flat from 256; effective rank grows with dimension | 64 0.873 (highest, within the bar); flat; effective rank 34.1, 48.4, 54.9, 56.4, 55.9 for 64-1,024 | no (64); yes (flat, rank to 512) |
| teacher dim | inverted U, flat from 64 to 256 | flat from 32 to 512 (0.859-0.871) | partly (flat, no U) |
| game balance | uniform raises the macro mean and lowers MTG; ∝ cards the reverse | uniform 0.872, within the bar; ∝ cards −0.034; MTG not checked here | no (uniform); yes (∝ cards) |
| V | V = 1 equal or higher on TEST, lower on Gundam; V = 8 about equal to V = 4 | V = 1 −0.021 on TEST, Gundam 0.539; V = 8 within the bar | no (TEST); yes (Gundam, V = 8) |

The capacity predictions (width, depth) were the most wrong, and the
experiment's main TEST gains came from them.

### What did not work or was not run

- Training longer: no gain at depth 3; at depths 6 and 12 the changes are within the bar (one seed each; table above).
- Every teacher variation (top_k, threshold, dimension, KL loss, weighted neighbours) is at or below the base; teacher only is far below.
- Two scoring attempts were stopped for low memory ([2026-11-25_2144](bench_notes/2026-11-25_2144_incident_scoring_memory_stop.md), [2026-11-26_0920](bench_notes/2026-11-26_0920_incident_scoring_memory_stop_2.md)); the split re-run worked (about 6.5 GB per 4-encoder part).
- Not run: width 4,096 deeper than 3 (about 1.8 h and 3.5 h per seed); width 4,096 × head_lr ÷ 3 (dropped, Log 2026-11-25); self pairs at k ≥ 8.

## Conclusions

Agreed with the human on 2026-11-26 after the evaluation. Scope throughout:
the resident trainer, frozen ModernBERT with mean pooling and whitening, a
residual MLP head, contrastive training only (decks, teacher neighbours,
self pairs) on 14 trained games, 100k steps unless stated; Gundam
(TEST tier) and Gwent (VALIDATION tier) held out; mostly one seed per
probe, with seeds stated where there are more.

**Problem, part 1 (a trend per knob): met.** Every swept knob is
bracketed, flat, or flagged (Results, batch 2 table): learning rate,
self-pair ratio and teacher top_k are bracketed; group size is best at its
floor (k = 2); batch size, output dimension, teacher dimension, V ≥ 2,
temperature ≤ 0.035 and the decks:teacher ratio up to 1:1 are flat; width
was unbracketed at depth 3 and levels off once width and depth grow
together (batch 4). The edge rule was applied loosely for depth: depth 12
beat depth 6 past the bar, and the rule's two confirmation seeds and two
values beyond the edge became one extra seed of depth 12 and one run at
depth 24, so depth's plateau rests on one seed at 24. Time and VRAM are in each run's page and the batch
wrap-ups.

**Problem, part 2 (about four starting configurations that beat the base
on TEST and hold on VALIDATION): not met.** Four configurations beat the
base past the bar on TEST: width1024_depth12 0.9008, width2048_depth6
0.9001, width4096 (depth 3) 0.8978, width2048_depth12 0.8974; and depth12
0.8899 on 2 seeds. The gain holds on the trained games' VALIDATION decks
(width1024_depth12 0.894 against the base's 0.863,
`results/eval_final.csv`). It does not hold on the unseen game: on Gwent,
every trained finalist scores 0.578-0.600, below the frozen mean (0.632);
only the two decks-only heads (0.594, 0.600) are above the base (0.593),
the first within the base's interval and the base one seed,
and the depth-12 heads are lowest (0.578, 0.580). By the
aim's own rule, the TEST gains did not generalise to an unseen game.

This verdict is judged under a changed protocol. The Method planned
finalists at 3 seeds and 300k steps beside an equal-budget base, then the
full evaluation module on VALIDATION. What ran (Log 2026-11-25, batch 4
design, and 2026-11-26): Gwent finalists fixed by rule before batch 4, at
100k steps with 1-2 seeds each, and a one-seed base. Of the four TEST
winners named above, only width1024_depth12 was scored on VALIDATION and
Gwent; the evidence on unseen-game transfer comes mostly from the depth-12
variants (depth 12, decks only, self pairs 2:1; 2 seeds each), not from
the four configurations. The "not met" reading rests on every trained
finalist being below the frozen mean on Gwent, which none of the unscored
configurations is likely to reverse but none was tested.

### What each knob does

| knob | trained-game deck AUC (TEST) | transfer (Gundam, label recovery, Gwent) | cost |
|---|---|---|---|
| width × depth (capacity) | **the main lever**: +0.030 at width 1,024 × depth 12; plateau near 0.900 from about 14M head parameters | none on Gundam (0.567-0.617, all within the bar except width 4,096 at 0.617, just past it); **worse on Gwent** (depth 12: 0.579, base 0.593) and on labels | median GPU ms/step grows with parameters: 11.7 at 13.7M, 18.3 at 27.3M, 34.8 at 52.5M; depth gives more per parameter up to about 14M |
| learning rate, temperature | lr 3e-3 × τ 0.0175: +0.016 over the original base; edges closed | τ ≥ 0.14 lowers effective rank (15-36 against 59) and the score; otherwise no clear effect | none |
| self-pair ratio | best 4:1-8:1; 2:1 costs 0.010 (depth 3) to 0.013 (depth 12); off costs 0.049 | **helps**: 2:1 at depth 3 raises Gundam +0.037 (3 seeds) and rarity lift to +0.130; at depth 12, +0.012 on Gwent (2 seeds) but not on Gundam; off removes label information (−0.001 lift) | none |
| variants V | V = 1 costs 0.021; 2-8 flat | V = 1 has the lowest Gundam of batch 2 and of the scored encoders (0.539; some batch 1 τ 0.28 cells are lower) and the lowest rarity lift (−0.018) | V = 8: 37 min a run against about 8 for the base (31 min building X) |
| teacher neighbours | none: decks only −0.004 (3 seeds) to −0.007 (depth 12, 2 seeds); teacher only −0.060; every teacher setting at or below the base | **hurts labels**: rarity lift decks only +0.169, base +0.078, teacher only +0.026; Gwent decks only +0.018 over depth 12 (2 seeds) | teacher builds (up to about 40 min at dim 512) |
| batch size B | falls below 512; flat 512-8,192 | B = 4,096 at depth 6: Gundam 0.548 against depth 6's 0.596 (3 seeds), −0.048, past the bar (one seed, head_lr confounded); its ranking statistic −0.009 | ms/step grows fast above 2,048 |
| group size k | k = 2 best (k ≥ 4 costs 0.018-0.066) | no gain | |
| training length | no gain at depth 3; at depth 6 and 12 the changes with 2-3 × the steps (+0.007; 0.8931 → 0.8904 from 200k to 300k) are within the bar, one seed each | Gundam peaks by round 5 in most runs of batches 3-4 and does not rise | linear |
| output dim, teacher dim, game balance | flat (∝ cards balance −0.034) | no clear effect | |

### Further findings

1. **The head loses transferable information, much of it before any
   training.** Frozen mean → untrained head → trained base: Gwent deck AUC
   0.632 → 0.597 → 0.593 (untrained and base overlap: [0.593, 0.602] and
   [0.588, 0.598]); Gwent faction 0.846 → 0.620 → 0.588; rarity lift on
   the trained games +0.300 → +0.176 → +0.078; trained deck AUC 0.661 →
   0.621 → 0.869. So on the unseen game's deck AUC the drop comes from
   putting a randomly initialised head on the frozen features, not from
   training; training then lifts the trained games and costs further
   label information. Trained heads also compress the unseen game (Gwent
   mean cosine 0.80-0.85, untrained 0.627, frozen mean 0.354). Scope:
   this contrastive diet and head; nearest-centroid label probes (a
   linear probe might find more); one unseen game; one seed of the base
   and the untrained head.
2. **Trained-game deck AUC is a poor selection statistic for transfer.**
   Across the 8 Gwent finalists it has ρ −0.07 with Gwent deck AUC and
   −0.29 with Gwent faction. Gundam, the one TEST-tier game, does not
   predict Gwent either (ρ −0.46). The trained games' effective rank,
   label-free and recorded every round, goes with all three transfer
   measures (ρ +0.52 to +0.62). Small samples: a lead, not a result.
3. **The batch-size reading** (the human's): flat or worse above B = 512
   may come from batches that approach small games' card vocabularies.
   Untested here; recorded in `experiments/TODO.md`.

### Configurations to start from

- **Best trained-game deck AUC:** `configs/batch4/width1024_depth12.yaml`
  (recorded config): width 1,024, depth 12, head_lr 0.003, τ 0.0175,
  B 1,024, k 2, V 4, self pairs 8:1, decks:teacher 1:1, 100k steps.
  TEST 0.9008, VALIDATION 0.894, about 26 min a run. Gwent 0.586.
- **Cheap stand-in:** `configs/batch2/depth12.yaml` (width 512): 0.8899
  on 2 seeds, about 10-13 min a run.
- **Transfer-leaning starting point (an untested combination):** the
  depth-12 config with the teacher dropped (decks only) and self pairs at
  2:1-4:1. Each change helped transfer separately (decks only Gwent 0.597,
  self pairs 2:1 Gwent 0.592, both 2 seeds at depth 12; depth 12 0.579);
  together they have not been run.
- Fixed and no longer worth sweeping in this setting: head_lr 0.003,
  τ 0.0175, B 1,024, k 2, V 4, output dimension 256, game balance
  ≈ √cards, 100k steps.

Gwent has now been scored once. Any later selection that looks at Gwent
turns it into a TEST game; a future experiment that needs an untouched
final check needs another VALIDATION-tier game.

**Promoted to:**
- `experiments/TODO.md`, "Selection statistic beyond trained-game deck
  AUC" (new): finding 2 and the candidate measures.
- `experiments/TODO.md`, item A "A head that keeps the frozen features":
  this experiment's evidence (finding 1) added; the next experiment.
- `experiments/TODO.md`, "Mixed diet on the resident trainer" (new):
  contrastive plus metric dojos, which needs resident versions of the
  metric dojos (an `architect` session first).
- `experiments/TODO.md`, "Batch size against card vocabulary" (added
  2026-11-25): finding 3.
- `src/evaluation/TODO.md`: the scorer's memory growth with encoder count.
- `experiments/README.md`, typical environment: resident-trainer run
  times and scoring memory.
- No project default config was changed: the configurations above are
  pointers for the next experiment's design.

## Open questions

- **Does capacity help once transfer is protected?** The human expects
  deeper and wider heads to pay off eventually. Re-test width × depth
  under a head that keeps the frozen features, selected on a statistic
  that includes transfer.
- **Width 4,096 deeper than 3** (about 1.8 h per seed at depth 6), if the
  size edge needs closing.
- **A linear probe for labels.** Nearest-centroid accuracy may understate
  what the trained heads keep; a ridge probe on TEST cards would say.
- **More than one TEST-tier game.** One game (Gundam) did not predict
  Gwent; a transfer measure averaged over several held-out games would be
  steadier.
- **Self pairs at k ≥ 8.** These need a V ≥ k variant ladder.
- **Per-game teacher neighbourhoods.** At a fixed cosine of 0.8, MTG
  cards get about 11 neighbours, while Lorcana, SWU and Dominion cards
  get about none. Lower priority now that the teacher hurts labels.
- **Variant research:** which kinds of variant help; the canonical
  draw weight; new steps (drop rules-text sentences, perturb numbers,
  LLM paraphrase or translation). V and self pairs are the knobs that
  keep label information.
- **Interactions:** a TPE or Hyperband search, once the selection
  statistic is settled; searching on trained-game AUC alone would
  optimise against transfer.
- **Real-rate deck sampling and warmup-stable-decay**, once built (see
  `src/training/resident_training/TODO.md`).
