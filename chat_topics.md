# Chat topics: after teacher_vs_real_pairs (2026-11-14)

A queue of open discussion threads from the review of
`experiments/2026-11-11_teacher_vs_real_pairs/`. One topic at a time.
Each entry: the question, what is already known or agreed, and what is
still open. Mark a topic **done** with a one-line outcome when it's
settled. Settled outcomes that change the plan go into
`experiments/TODO.md` or the next experiment's design, not here.

Suggested order (updated 2026-11-19): 19 → 18 →
scoring resident checkpoints with deck AUC and Gwent AUC (a prerequisite
for 4, 5 and 9, not a topic; now also the small-game metric) → 9 → 5 →
4 → 13 → 1 → 2 → 8 → 10 → 11 → 12 → 6. 16 waits for the PI. Done: 3,
7, 14, 17; 15 is the record of settled points.

---

## 1. The text input: pooling, token embeddings, fine-tuning, other models

**Questions (human):**
- What does pooling actually give us? It bought speed and simple caching,
  but it now looks like it's holding us back.
- With raw token embeddings (much larger input), does the student need to
  be wider and/or deeper?
- Should we fine-tune the token embedding model (ModernBERT-base today)?
- Should we try other embedding models / providers?
- How does whitening fit if the text model is fine-tuned? Is pooling
  still part of the picture at all?

**Known:**
- Pooled frozen features keep most of the card-field information
  (linear-cls 0.927), but every head loses most of it.
- Probe C: pooled text predicts the teacher for unseen cards poorly
  (out-of-fold deck AUC 0.83 against the teacher's 0.944). Pooling and the
  choice of text model are not separated.
- Today's model is a masked-language model, not trained for sentence
  embeddings.
- Options listed in the notebook's "Ideas" section: token embeddings
  with attention pooling or a small transformer (~20 GB per variant,
  ~100 GB with masking); one vector per field (topic 2); a frozen
  embedding-tuned model; a mix of hidden layers; partial fine-tuning or
  LoRA.

**Open:** which to rank first, and how. Probe C (held-out-card score) can
rank frozen inputs offline. Fine-tuning can't be ranked offline that way.
Whitening's role under fine-tuning: it is a fixed linear map fitted to
frozen statistics, so it either has to be refitted as the model moves or
folded into a learned layer.

## 2. One vector per card field (human wants to explore this)

**Idea:** encode each field (name, type line, rules text, stats, …)
separately, so a card becomes a set of ~10 vectors. The student attends
over the set.

**Why it's attractive:**
- Masking becomes "drop a field vector", with no re-encoding and no
  cache misses. That removes most of the real trainer's augmentation
  cost (topic 7) and makes the offline loop able to model masking.
- About 10 vectors per card instead of ~128 tokens, so it stays cacheable.
- A natural unit for cross-game transfer: games share field kinds (cost,
  type, rules text) even when their vocabularies differ.

**Costs / open:**
- The encoder loses context between fields (rules text that refers to the
  card's name or type).
- Field schemas differ per game. Do we need a shared field vocabulary,
  learned field-type embeddings, or a "game-agnostic" field mapping?
- How are numeric fields (cost, power) encoded: as text, or as numbers?
- How it interacts with mods and variants.

**Addendum (human, 2026-11-14): one vector per card variant.** Another
way to keep variants in the fast regime: precompute every variant's
pooled vector, giving a `[n_cards, n_variants_total, embedding_size]`
tensor on the GPU, and pick a variant per card per step by indexing.
- Fits today's text side unchanged: the `variants: 4` masking texts are
  already bounded and cached on disk, so this is mostly a loading change.
- Cost: memory grows with the variant count (e.g. ~100k cards × 5
  variants × 768 × fp16 ≈ 0.8 GB, which fits). The variants are a fixed
  finite set, so each card has only a few masked versions.
- **With one vector per field, many mods become tensor operations on the
  GPU, with no re-encoding:** masking (drop a field), dimming (scale a
  field vector down), replacing (swap in another card's field, or a
  learned "unknown" vector), mixing (interpolate fields between cards),
  noise. Variants are no longer finite: each step can draw a fresh one.
- The two can combine: per-field vectors, plus a few precomputed
  variants for mods that genuinely change text (e.g. renaming, rules
  rewording), if any are wanted.

**Status (2026-11-17):** the per-variant addendum is built: the resident
trainer's X is `[n, V, d]` from config recipes (V = 4 ladder in the
shake-out: 2.2 GiB VRAM in all for 15 games). One vector per field is
still open (resident plan Later item 4).

## 3. The R replica in the offline harness — **done (superseded)**

**Outcome (2026-11-17):** no offline arm needed. The resident trainer's
`decks` sources are the real-deck-pairs signal, so R and T now run on
equal footing in the real trainer (same head, schedule, masking
variants, any width). The faithfulness check becomes the resident
acceptance run against E_t_replica (deck AUC 0.869 ± 0.005 at 80k);
"does T beat R on equal footing" is an experiment once resident
checkpoints are scored.

**Proposal:** add a real-deck-pairs arm to `analysis/distill_probes.py`.
It would use the same cached features, the same head and the same
schedule as the E arms, at widths 512 and 2048, and be scored with
evaluate.py.

**What it would tell us:**
- Whether "teacher signal beats real decks" holds on equal footing. Today
  E_kl_wide (offline, no masking, width 2048) is compared against main_R
  (real trainer, with masking, width 512): three differences at once.
- Whether R also gains from width, the way the graded KL target did.
- Whether the per-game split (topic 4) persists when both arms are
  equally wide and unmasked.
- Faithfulness check first: an R replica at width 512 should land near
  main_R's no-mask equivalent. We don't have that number, which is the
  open question "R without augmentation". One real-trainer round of
  `ablation_R_noaug` (~7 min) gives it.

**Open:** the exact batch shape (match main_R's dealer: 256 two-card units
from uniformly drawn decks), and whether to add an R+T mixed arm here too.

## 4. Per-game split: teacher wins with lots of deck data, R wins with little

**Agreed reading (human):** T and E_kl_wide gain on the deck-rich games
(MTG, Pokémon, Hearthstone); real pairs win on the small games. The
deltas are small, so this is a weak signal, not a strong one.

**Open:**
- Does it survive seeds (topic 9) and the R replica (topic 3)?
- If it holds, it suggests a per-game choice or blend of signal: teacher
  where decks are plentiful, real pairs where the teacher is thin.
- The main metric's diet weights (√ teacher anchors) favour the
  teacher-rich games. Should the next experiment report unweighted too,
  as a co-primary?
- Possible confound (topic 17): small games have few teacher anchors,
  so T's batches on them are full of duplicate draws whose true
  positives count as negatives. "R wins on small games" may partly be
  that, not the signal.

## 5. Transfer to unseen games: the goal, and how to measure it

**Status:** no trained encoder yet beats the raw frozen features on
Gwent (frozen mean 0.633; best trained ~0.595). This is the main
disappointment. The human believes it is achievable and is still aiming
for it. Learning one game well *should* transfer, to new cards and to new
games.

**What "make held-out-game AUC a primary metric" meant:** in the next
experiment's Aim, the verdict should be decided by (or at least
co-decided by) zero-shot deck AUC on games the model never trained on,
not only by deck AUC on VALIDATION decks of trained games. Otherwise an
experiment can "win" by fitting the trained games better while transfer
stays flat or gets worse.

**Open:**
- One held-out game (Gwent) is one data point. Hold out 2-3 games, or run
  leave-one-game-out on a few small games (cost is the concern).
- Why does training hurt transfer below the frozen features? Candidates:
  the head specialises on game-specific features (set, faction); the head
  is only 256-d and drops what a new game needs; the trained games all
  look alike (similar field schemas) and Gwent doesn't.
- The planned Gwent kNN and fresh-head measures were never built.
- New candidate (2026-11-18): topic 18. Cards of an unseen game are
  "untrained" like Dominion's unplayed cards; if training spreads the
  cards it sees and leaves others clumped, Gwent's cards may land in
  that clump.

## 6. linear-cls (field recovery) as an evaluation metric

**Human's view:** it's starting to look less useful for the
neighbourhood/deck-pair task, which is a little surprising. Knowing exact
keywords would help, but the easier first task is learning the card's
colour or "vibe".

**Agreed already:** linear-cls stays as an evaluation metric, not a goal
or a gate (it decided this experiment's "refuted" quality verdict, which
was a guardrail effect, not a deck-AUC loss).

**Open:** should the next experiment use it as a gate at all, or only
report it? Is there a better "keeps card meaning" measure (for example
colour/faction agreement of neighbours, or metric-dojo fine-tune
performance)?

## 7. The offline loop vs the real trainer: why the 10-70× gap? — **done**

**Outcome (2026-11-17):** the steady-state gap was the per-step work
around the cache, as hypothesised below; the resident trainer closes it
(34.6 s per 10k steps against main_T's ~596 s, 17×). The like-for-like
gap was ~24× (596 s vs the offline E_t_replica's 25 s); "70×" compared
main_T's cold round 0 (1,826 s) with offline features built before the
clock started. The remaining 1.4× against E_t_replica is per-op host
cost (~20-30 µs per PyTorch op on ROCm/Windows; the resident step has
~40-50 more ops). CUDA graphs (measured 3.42 → 1.87 ms/step) and ~18% of
cheap eager wins are tracked in `src/training/resident_training/TODO.md`.

**Question (human):** is it just caching (masking and mods mean ~4× more
texts to encode, and once cached throughput returns to offline speeds),
or is something more going on?

**Known:**
- Round 0: main_T 1,826 s with masking; ablation_T_noaug 407 s.
- Steady state: main_T ~600 s per 10k steps at round 7, with ~99%
  feature-cache hits.
- Offline harness: 25-70 s per 10k steps.
- So even fully cached, the real trainer is ~10× slower than offline.
  Caching explains round 0's extra cost, but not the steady-state gap.

**Open:** where the steady-state 10× goes (dealer and pseudo-deck
building, card/mod objects, cache-tier lookups, CPU-GPU transfers,
per-step Python overhead). Needs profiling. Per memory, throughput work
goes through `architect` + design-recipe, not an experiment.

**What the offline loop does differently (2026-11-14 discussion):**
`analysis/distill_probes.py:87-145, 220-266`. Per game, at setup:
`x` = pooled feature per card `[n, 768]`, `t` = teacher vectors,
`neighbours` = top-32 row indices, all on the GPU. Per step: pick a game
(precomputed diet draws), `torch.randint` row indices on the GPU,
`head(x[rows])` (the student forward pass; the head *is* the trainable
student since everything before it is frozen), loss, AdamW. No card
objects, no UUID lookups, no dealer, no host-to-device copies, no text
in the loop. Hypothesis (unprofiled): the real trainer's steady-state
gap is the per-step work *around* the cache, not cache misses.
The offline design needs every training input to be a row of a
pre-built GPU tensor. Masking breaks that today (new text → encoder);
topic 2's per-field or per-variant tensors keep it intact.
Real-deck sampling fits too: decks as a flat GPU array of card rows plus
per-deck offsets.

**History (we've been here before):**
- `experiments/2026-10-29_throughput_shakeout`: GPU math was under 1 ms
  of a ~52 ms step. The rest was Python objects (GenericDeck/GenericCard,
  keys hashed several times per card per step, CPU masks). Some of this
  was fixed (vectorised positive mask, `torch_cpu_threads` 1).
- The GPU-resident redesign was planned on 2026-10-29: CSR deck arrays,
  the pooled feature table on the GPU, randint/gather sampling, masks
  on the GPU. On 2026-11-01 it was folded into
  `plans/archive/teacher_student_training.md` as a deferred item, "multi-card
  training on frozen student vectors, GPU-resident". It was never built
  for single-card training.
- The tiered feature cache (VRAM/RAM/SQLite + prefetch) is meant for
  corpora far larger than VRAM. A GPU-resident trainer has to fit with
  that.

**VRAM budget by input representation** (fp16; 16 GB card; ~100k cards
today, perhaps ~1M later):

| representation | per card | 100k cards | 1M cards |
|---|---|---|---|
| pooled vector | 1.5 KB | 0.15 GB | 1.5 GB |
| pooled × 5 variants | 7.7 KB | 0.8 GB | 7.7 GB |
| ~10 field vectors | 15 KB | 1.5 GB | 15 GB |
| ~128 token vectors | 197 KB | 20 GB | 197 GB |

Pooled and per-field vectors stay GPU-resident until about 1M cards.
Token embeddings never fit, so they need streaming from the RAM/disk
tiers. The choice of input (topic 1) decides which regime the trainer
lives in.

## 8. Student size and architecture: deeper, not just wider?

**Question (human):** are the models deep enough? We tried wider; what
about deeper? Should we try other architectures, sizes and layers?

**Known:** only width was tested (C2 per game; E shared head). Width
helped only with the graded KL target (+0.023), and per game it mattered
only for MTG. Depth (3 / 6 / 9 blocks) is untested.

**Open:** an offline width × depth sweep on the best signal is cheap. But
if the input changes to a set of token or field vectors (topics 1, 2),
the head becomes an attention model and the sizing question changes.
So: choose the input first, then size the head.

## 9. Seed noise and the 0.02 bar

**Problem:** training is deterministic at a fixed seed, so every CI covers
deck sampling only. The differences that drove decisions were
0.003-0.03, and the 0.02 bar has never been checked against seed noise.

**Proposal:** 3-5 seeds of a few offline E arms (minutes each) to measure
seed-to-seed spread, and set the next experiment's bars from that.

## 10. Training diet: contrastive pre-training then metric fine-tuning, re-evaluate?

**The plan going in:** pre-train on contrastive dojos (r2 showed
contrastive slightly better than metric or mixed on deck AUC), then
fine-tune on a mixed or metric diet.

**Question (human):** should that plan be re-evaluated?

**Open:**
- r2's evidence is one seed, an older model and older data.
- A mixed diet from the start may help transfer: metric dojos teach field
  meaning (cost, type), which carries across games.
- The teacher signal (T or KL) and metric dojos could share batches.
- Linked to topic 5: if transfer is the goal, the diet comparison should
  be judged on held-out-game AUC.

## 11. Masking augmentation: keep it, and what else could give transfer?

**Agreed:** keep the masking. The trade (slower training for some
generalisation to unseen cards and games) is fair. The evidence is thin
(Gwent 0.595 with masking against 0.575 without, one seed), but it is
evidence.

**Open:** what other levers for transfer exist besides masking: diet
(topic 10), architecture (topic 8), input representation (topics 1, 2),
more held-out-game-like variety in training, or cross-game alignment
signals. Worth a ranked list.

## 12. Popular vs obscure cards in the deck AUC metric

**The point:** deck AUC's negatives are drawn uniformly from every
same-game card, and most of them are rarely played. So part of the score
is "played vs obscure", which a co-occurrence teacher gets nearly for
free. Probe B also can't detect over-fitting to the metagame, since
TRAIN and VALIDATION decks come from the same metagame.

**Human's view:** text models have the same issue (common vs rare
words). The model learns the world it sees; if a card is rarely played
there may be a reason.

**Open:**
- Agreed it's not a flaw to fix, but should the metric also report a
  variant with negatives drawn by popularity (harder, closer to
  "which of the playable cards go together")?
- Does it inflate the teacher's 0.944 ceiling, and so the "gap to close"?

## 13. Dominion's below-chance deck AUC

Several unrelated encoders score below chance (E_kl_wide 0.360; an
in-sample teacher fit 0.24), while the teacher itself scores 0.817.
Likely a metric or data issue (base cards in every deck?). It's a bug
hunt, not an experiment. Check before any per-game Dominion claim.

**New (2026-11-17):** the resident shake-out can't even fit Dominion's
TRAIN loss (~1.0 on both kinds, as main_T). Topic 17's batch collisions
are a candidate cause on the training side (144 TRAIN anchors, 817
cards, 512 rows per batch); the below-chance AUC may still be a separate
metric issue.

**Mostly explained (2026-11-18, topic 17's check):** not collisions. Of
Dominion's 817 cards, only 144 are ever trained, and 645 (79%) never
appear in any deck we hold: they come from the ten expansions that
Isotropic, the source of all our decks, never offered. Trained alone, the head spreads the 144
apart and leaves the rest clumped nearer to everything, so a random
untrained card beats a deck-mate: deck AUC 0.36 over all cards, 0.57
with trained cards only as negatives (decks: 0.45 vs 0.67). See topic
18. Still open: why E_kl_wide and the in-sample teacher fit also went
below chance (likely the same geometry), and why the teacher's own
0.817 escapes it.

## 14. Teacher cosine similarity as the target (human recalled this) — **done**

**Question:** was using teacher cosine similarity as the target, instead
of top-N neighbours, a much richer signal that got the student much
closer to the teacher?

**Answer (from the notebook, probe E):** yes, with a qualification. The
graded KL target (softmax over the teacher's within-game cosines) beat
yes/no top-32 pairs only together with a wider head. Width 512: KL 0.874
against pairs 0.871 (no real difference). Width 2048: KL 0.897 against
pairs 0.874, still rising at 80k. On teacher cards that is 0.914,
closing ~40% of the gap from R (0.892) to the teacher (0.944). It also
kept effective rank (85 against 30). Caveats: offline, no masking, one
seed, and not compared against an equally wide R (topic 3).

## 16. For the PI: should the TRAIN teacher ever count TEST decks?

`TeacherViews` checks each view's card tiers against what its split may
see, but deliberately not its deck splits (`src/training/run_config.py:359`):
"which decks a view counts is an experiment choice". So a config can let
TEST (or VALIDATION) deck co-occurrence shape the TRAIN teacher's
targets. The human finds this odd: the ideal is a student trained on
TRAIN cards and TRAIN decks only, with all TEST and evaluation data
excluded. For now the resident trainer logs a loud warning instead of
refusing (plans/resident_training.md). To discuss with the principal
investigator: refuse by default, keep as an experiment option, or drop
the option (plans/archive/teacher_student_training.md lists it as one of three
leakage designs).

## 17. Small games: duplicate draws turn true positives into negatives — **done**

**Outcome (2026-11-18):** collisions are real but set by the positive
definition, not the batch size, and fixing them barely helps; the
small-game failures are a metric artefact (loss / baseline) plus topic
18's geometry. Conclusions below.

**Finding (resident shake-out, 2026-11-17,
`nocab_resident_shakeout_test.md`):** final TEST loss / baseline for
teacher neighbours tracks each game's TRAIN anchor count, with a cliff
where the anchor count nears G = 256. The last column is the chance a
given anchor is drawn again in the same batch, 1 - (1 - 1/N)^255:

| game | TRAIN anchors | TEST loss / baseline | anchor drawn twice |
|---|---|---|---|
| mtg | 25,518 | 0.60 | 1% |
| one_piece | 1,594 | 0.76 | 15% |
| slay_the_spire_2 | 451 | 0.92 | 43% |
| dragon_ball_fusion_world | 329 | 0.86 | 54% |
| lorcana | 265 | 0.97 | 62% |
| dominion | 144 | 1.03 | 83% |

**Suspected mechanism:** groups are drawn uniformly with replacement
(`src/training/resident_training/sampling.py`), and the v1 rule counts
every other-card pair across groups as a negative (only same-card pairs
are excluded). So when anchor A is drawn twice, each copy's neighbour
is a negative for the other copy, although it is A's true positive. In
small games the model is pushed away from real neighbours about as
often as it is pulled toward them.
- Deck sources likely suffer at the card level: Dominion has 817 cards
  and a batch holds 512 rows, so the same card often sits in two
  groups. For row X whose positive is card C, C's copy in another group
  is a negative with an identical embedding.
- TEST is worse: Dominion has 15 TEST anchors, so a 256-group TEST
  batch holds ~17 copies of each, and the small games' TEST numbers
  mean little.
- Not proof: Pokémon (6,033 anchors, 0.75) doesn't fit the pattern.

**Why it matters:**
- Batch size: a larger G helps big games and makes this worse for small
  ones, so a bigger batch needs a per-source G or a fix first.
- Topic 13: a candidate reason Dominion can't fit its TRAIN loss.
- Topic 4: "R wins on small games" may partly be this.

**Candidate fixes:**
1. Cap G per source (e.g. G well below the anchor count), TEST included.
   Simplest; leaves card-level collisions in deck sources.
2. Card-identity mask: a pair is not a negative when its card is one of
   the row's positives' cards. One B x B comparison on the GPU, no
   sync. Fixes identical cards, not distinct true neighbours.
3. Neighbour-table mask: any true neighbour or deck-mate in the batch is
   not a negative (resident plan Later item 8, "cross-group accidental
   positives"). Most complete; a per-pair lookup.
4. Draw groups without replacement within a batch, where the structure
   is small. Removes duplicate anchors only.

**Quick check, run 2026-11-18** (scratchpad harness, not an experiment):
Lorcana and Dominion, teacher neighbours and decks, each trained alone
for 10k steps (V = 4, the shake-out's settings), 2 seeds (they agree
within ~0.01). Arms: G = 256; G = 32; G = 256 with fix 2 (card
identity); G = 256 with fix 3 (teacher-neighbour adjacency, teacher
neighbours only). Scored without batches: deck AUC (VALIDATION decks:
500 Dominion, only 62 Lorcana; canonical slot) and full-set
teacher-neighbour AUC.

Share of in-batch negatives that are true positives (same at any G):

| source | G = 256 | G = 32 | same card as a positive |
|---|---|---|---|
| lorcana teacher neighbours | 16% | 15% | 0.4% |
| lorcana decks (ever co-occurred) | 52% | 52% | 0.9% |
| dominion teacher neighbours | 54% | 56% | 0.9% |
| dominion decks (ever co-occurred) | 100% | 100% | 4.5% |

Final deck AUC:

| | untrained | G 256 | G 32 | + fix 2 | + fix 3 |
|---|---|---|---|---|---|
| lorcana teacher neighbours | 0.58 | 0.81 | 0.78 | 0.81 | 0.82 |
| lorcana decks | 0.58 | 0.84 | 0.85 | 0.84 | - |
| dominion teacher neighbours | 0.57 | 0.36 | 0.36 | 0.36 | 0.44 |
| dominion decks | 0.57 | 0.45 | 0.60 | 0.51 | - |

**Conclusions:**
1. **Score with AUC, not loss / baseline.** Loss / baseline has a
   per-game ceiling (if ~54% of a Dominion row's candidates are true
   neighbours, a perfect model scores ~log 275 / log 511 = 0.90), and
   the v1 TEST loss penalises putting true neighbours together:
   Lorcana teacher neighbours alone end at TEST loss / baseline 1.14
   (worse than constant) with deck AUC 0.81 and TEST neighbour AUC
   0.75; fix 3 lifts the ratio to 1.44 at the same AUC. So the
   shake-out's small-game TEST column says nothing about quality.
   Loss stays a fine "is it training" signal within one source. Deck
   AUC has its own caveat (see topic 18): report it over trained cards
   too.
2. **Batch size does not cause the collisions.** The false-negative
   share is set by the positive definition (top 32 is 22% of
   Dominion's 144 anchors; 24 hub cards sit in >= 50% of lists), not by
   G, so a bigger G should not make collisions worse. Tested downward
   only. A bigger G may still hurt small games another way: it spreads
   trained cards harder (topic 18); Dominion decks at G = 32 "won"
   because the space barely spread (mean cosine 0.98), not through
   fewer collisions.
3. **The collision fixes are not worth it for v1.** Fix 1 (smaller G)
   changes nothing; fix 2 has nothing to fix; fix 3 mostly learns
   faster (Lorcana 0.82 by step 1k, G 256 reaches 0.81 by 10k) and
   helps Dominion only to 0.44, still below untrained. A smarter
   positive signal is the likelier lever, and is still a hypothesis:
   a per-game k or a cosine threshold (keeps InfoNCE, narrows
   "positive"), or the teacher cosine as the target (TeacherKlLoss,
   built; topic 14 found it helps only with a wider head). InfoNCE
   already estimates PMI in expectation, so a graded target is mainly
   a direct, less noisy version of the same signal. KL trains only on
   covered rows, so it will not fix topic 18 on its own. Cheap next
   arms in the same harness: KL, and k = 8 for Dominion.
4. **Dominion's below-chance AUC is geometry, not collisions** (topic
   13, now topic 18): training spreads the cards it sees and leaves
   the rest in a clump nearer to everything.

Harness and results (scratchpad, may be cleared):
`collision_check.py`, `collision_check.csv`, `collision_diag.csv`.

## 18. Untrained cards clump: training spreads the cards it sees, not the rest

**Finding (2026-11-18, topic 17's check, one seed):** "untrained" means
a card that is never in any TRAIN structure, so never in a training
batch. Mean cosine, Dominion and Lorcana each trained alone, 10k steps:

| | deck AUC | AUC, trained negatives only | trained-trained | untrained-untrained | trained-untrained |
|---|---|---|---|---|---|
| dominion teacher neighbours | 0.36 | 0.57 | 0.18 | 0.43 | 0.28 |
| dominion decks | 0.45 | 0.67 | 0.95 | 0.97 | 0.96 |
| lorcana teacher neighbours | 0.81 | 0.81 | 0.03 | 0.08 | 0.04 |
| lorcana decks | 0.84 | 0.88 | 0.39 | 0.54 | 0.45 |
| (untrained head, either game) | ~0.59 | ~0.58 | ~0.57 | ~0.57 | ~0.57 |

Who the untrained cards are:

| game | cards | trained | never in a deck we hold | played, held-out tier |
|---|---|---|---|---|
| mtg | 34,665 | 79% | 10% | ~11% |
| lorcana | 2,475 | 21% | 75% | ~4% |
| dominion | 817 | 18% | 79% | ~3% |

**Mechanism:** the contrastive push (the uniformity half of InfoNCE)
acts only on cards that show up in batches, so they spread out; the
rest are moved only indirectly, through the shared head, and stay
closer together and closer to everything. Deck AUC counts them as
negatives, so a weak in-game signal (Dominion) goes below chance;
Lorcana's signal is strong enough that it barely matters.

**Why it matters:** cards of an unseen game (topic 5) and new cards of
a trained game are untrained in the same sense. Also topic 12: the
"played vs obscure" part of deck AUC depends on where never-played
cards land.

**Why the small games have so many untrained cards (checked
2026-11-18): patchy deck sources, not stinkers.**

- **Dominion:** all 531,675 decks come from Isotropic (2010-13). They
  cover every card of the seven expansions it offered (Base, Intrigue,
  Seaside, Alchemy, Prosperity, Cornucopia, Hinterlands: 172 cards; the
  least-played, Diadem, is in 2,736 decks) and none of the ten later
  expansions or the 2nd-edition upgrades (645 cards). The raw archive
  holds nothing un-ingested. We have the text of every card but play
  data for only the pre-2013 half, so Dominion is in effect half a
  VALIDATE game.
  - **Decision: leave it as it is for now.** It is a natural "new
    expansion" test. Per-card post-training (the dominiontabs metrics
    cover every card) can try to get more use out of the missing half.
  - Leads for newer decks are in `src/data_retrieval/dominion/todo.md`.
    The dominiondeck.com kingdoms are the cheapest: curated 10-card
    pools across every expansion.
- **Lorcana:** 703 decks from 72 small Limitless tournaments, mostly
  2023-10 to 2024-06, with only 11 since 2025. The played share follows
  the dates:

  | set | played |
  |---|---|
  | The First Chapter | 70% |
  | Rise of the Floodborn | 68% |
  | Into the Inklands | 52% |
  | Whispers in the Well | 40% |
  | Ursula's Return | 33% |
  | Shimmering Skies | 21% |
  | Azurite Sea, Reign of Jafar | 17% |
  | Archazia's Island | 13% |
  | Winterspell | 1 of 201 |
  | Wilds Unknown, Attack of the Vine | 0 |

  - There are no duplicate printings: 2,476 cards, 2,476 distinct names.
  - Two of the tournaments are LIMITED. Check whether their decks
    belong in the deck box.
- **So in both small games "unplayed" mostly means "outside the
  source's coverage", not "bad".** Learning unplayed-ness as a quality
  signal (spotting stinkers) is legitimate, but only from a source
  where unplayed means "not picked", such as MTG's broad coverage.

**Metric rule (topic 12):** a deck's candidates should be the cards
that could have appeared in it: the source's era, and eventually format
legality. Isotropic deck AUC currently ranks Nocturne cards as negatives
for decks that could not contain them. Under this rule Dominion's
"below chance" mostly goes away: trained-only AUC is 0.57 on teacher
neighbours and 0.67 on decks. The clump still matters for transfer.

**Decision: Option C, "misfits" as self-positive anchors.**

- A misfit is a card in no TRAIN structure. It becomes an anchor whose
  positive is the same card under another of its V variants in X, with
  the rest of the batch as negatives (SimCLR-style instance
  discrimination). This is an extra source in the diet.
- The signal is true ("the same card in another serialization is
  still this card"), and misfits repel each other as well as the
  trained cards, so the clump dissolves rather than moves. The target
  is honest: with no play data, a card should sit where its text puts
  it, not collapse into the shared "this is a card" direction. That is
  the property Gwent needs.
- Rejected:
  - **A, a "deck of misfits" as positives.** The only thing misfits
    share is missing data, so it learns the source's coverage. In
    Dominion that is the release date.
  - **B, misfits as negatives only.** Every misfit gets the same push,
    away from the trained cards, so the clump moves instead of
    dissolving. It also lifts deck AUC just by putting unplayed cards
    far away.
- **Guardrails:**
  1. **TRAIN-tier misfits only.** TEST and VALIDATION misfits stay
     unseen, so whether they spread too measures generalisation, a
     small version of the Gwent question. Gwent stays out entirely.
  2. **Weight the source in the diet.** Misfits are 79% of Dominion's
     cards and would otherwise drown its deck signal.
- **Built 2026-11-20** as two plug-in kinds, `misfits` and `self_pairs`
  (every card of the tier), commit 4ff2f60; B was dropped.
- **Check, run 2026-11-20** (scratchpad `misfits_check.py`, `.csv`,
  `.log`): each game's DATA source alone (base) or with misfits /
  self_pairs at diet weight 4:1; B = 1,024; 20k steps (~55 s); 2 seeds,
  spread <= 0.005 throughout. Final step:

  | game.kind | arm | deck AUC all | trained neg only | TRAIN misfit cos | held-out misfit cos |
  |---|---|---|---|---|---|
  | dominion.decks | base | 0.368 | 0.681 | 0.954 | 0.951 |
  | | misfits | 0.930 | 0.635 | 0.000 | 0.092 |
  | | self_pairs | 0.912 | 0.644 | 0.005 | 0.033 |
  | dominion.neighbours | base | 0.371 | 0.551 | 0.343 | 0.334 |
  | | misfits | 0.693 | 0.541 | 0.000 | 0.021 |
  | | self_pairs | 0.711 | 0.533 | 0.004 | 0.006 |
  | lorcana.decks | base | 0.861 | 0.880 | 0.281 | 0.279 |
  | | misfits | 0.925 | 0.841 | 0.002 | 0.012 |
  | | self_pairs | 0.908 | 0.840 | 0.008 | 0.003 |
  | lorcana.neighbours | base | 0.810 | 0.816 | 0.057 | 0.052 |
  | | misfits | 0.826 | 0.808 | 0.001 | 0.002 |
  | | self_pairs | 0.826 | 0.807 | 0.002 | 0.002 |

  - **The clump dissolves, and the spread generalises:** held-out misfits
    (TEST/VALIDATION tier, never trained in any arm) spread as well as
    the trained ones. Trained x misfit cross cosine ~0, so no separate
    cloud.
  - **Cost: in-deck ranking among trained cards drops 0.01-0.05**
    (trained-negatives AUC), well beyond seed spread, and not just from
    20% fewer DATA steps (base after 5k steps already beats both arms
    after 20k on Dominion and Lorcana decks).
  - All-card deck AUC jumps (Dominion 0.37 -> 0.93), mostly the topic-12
    confound (misfits pushed away from deck cards). Dominion neighbours'
    TEST neighbour AUC goes 0.38 -> 0.76, the below-chance artefact gone.
  - No step cost (~2.75 ms either way). Misfit batches hold 32-44%
    distinct cards (small sets, drawn with replacement).
  - self_pairs ~ misfits; it also spreads the trained cards (Dominion
    decks trained cos 0.92 -> 0.38) and spreads held-out misfits a bit
    more.
  - Open: the weight trade-off (4:1 only), and whether the spread helps
    Gwent (not measured).
- **Weight sweep, run 2026-11-20** (scratchpad `misfits_sweep.csv`,
  `.log`; misfits only, DATA:misfits 8, 16, 32 to 1; 2 seeds). Trained
  negatives deck AUC at the final step:

  | game.kind | base | 4:1 | 8:1 | 16:1 | 32:1 |
  |---|---|---|---|---|---|
  | dominion.decks | 0.681 | 0.635 | 0.617 | 0.633 | 0.618 |
  | dominion.neighbours | 0.551 | 0.541 | 0.543 | 0.540 | 0.539 |
  | lorcana.decks | 0.880 | 0.841 | 0.843 | 0.836 | 0.839 |
  | lorcana.neighbours | 0.816 | 0.808 | 0.803 | 0.809 | 0.811 |

  - **The ratio doesn't matter.** Even 32:1 (~600 misfit steps of 20k)
    fully dissolves the clump (TRAIN misfit cos <= 0.004, held-out
    <= 0.07), and the "cost" is the same at every ratio.
  - A cost that doesn't scale with the misfit share points at the
    metric: `deck_auc(..., only)` restricts only the negatives, while
    anchors and positives still include untrained deck members. In base
    those sit in the clump, close to everything (Dominion decks cross
    cos 0.94 vs trained 0.92), so they rank high; dissolved, they sit at
    cos ~0 below every trained negative.
- **Confirmed, run 2026-11-20** (scratchpad `misfits_members.csv`;
  decks only, base vs misfits 16:1, seed 0). With anchors, positives
  and negatives all trained cards, deck AUC is unchanged: Dominion
  0.641 -> 0.642, Lorcana 0.907 -> 0.910 (trained-negatives-only AUC in
  the same runs: 0.677 -> 0.627, 0.877 -> 0.838). **Misfits cost the
  trained cards nothing**; the earlier "cost" was untrained deck members
  leaving the clump. Any in-training deck AUC must restrict anchors and
  positives too, or report untrained members separately.
- **self_pairs check, run 2026-11-20** (scratchpad `self_pairs_check.csv`;
  base, misfits and self_pairs at 4:1 and 16:1, all four setups, seed 0).
  New measures over trained cards: variant identification (a card's
  other variant finds its TEST-slot embedding, top-1), effective rank,
  and input agreement (Spearman of pair cosines in raw X vs embedding).
  - **Variants already align without self_pairs:** base reaches variant
    identification 0.87-1.00 and same-card variant cosine 0.97-0.99.
    In raw X it is only 0.24-0.39: a pooled card vector says more about
    the rendering recipe than about the card.
  - **On deck sources self_pairs spreads the trained cards** (Dominion
    cos 0.92 -> 0.38 at 4:1, 0.68 at 16:1; effective rank 25 -> 110 / 66;
    Lorcana 38 -> 61 / 53), with trained-only deck AUC flat on Lorcana
    and -0.01 / -0.02 on Dominion (144 trained cards, one seed).
  - **On teacher neighbours it changes nothing:** the teacher already
    spreads cards (cos 0.09 / 0.003) and variants already identify 1.00.
  - **No sign it keeps more of X:** input agreement is 0.63-0.66
    untrained, 0.07-0.15 trained, with or without self_pairs. Spread is
    not retained text geometry (though X's own geometry is mostly
    rendering, so this proxy is weak too).
  - Verdict (human): the variant identification floor (0.87 -> 1.00) and
    wider use of the space are benefits, at no clear cost. **Default for
    the serious run: `self_pairs` 8:1 in place of `misfits`** (it covers
    the misfits too); field probes decide later. The variant
    self-identification question is an experiments/TODO.md entry.

## 19. Batch size

**Question (human):** prior schooling says use the largest batch you
reasonably can, for gradient stability and training speed. Does modern
research, or anything specific here, argue for smaller batches?

**Throughput by batch size** (`plans/graphed_steps.md` A3, 2026-11-19;
mtg teacher neighbours, V = 4, k = 2, so B rows = B cards; mtg decks
within ~0.1 ms). "Savings" = cached masks + lean InfoNCE (+ fused AdamW
in the graph); the trainer's eager step now has all three, but eager +
savings was measured only at B = 512.

| B | eager (old step) | graph | graph + savings | pairs scored / s, graph + savings |
|---|---|---|---|---|
| 512 | 158k cards/s | 246k | 255k | 0.13 B |
| 1,024 | 306k | 346k | 370k | 0.38 B |
| 2,048 | 346k | 321k | 352k | 0.72 B |
| 4,096 | 226k | 219k | 284k | 1.17 B |

Eager + savings at B = 512: ~185k cards/s. Cards/s peaks at B ~
1,024-2,048; past that the B x B loss dominates (2,048 -> 4,096 triples
the step). Pairs scored per second (each anchor against every other
row) keeps rising with B: a bigger batch buys more negatives per card,
not more cards.

**Discussed (2026-11-19):**
- Research: for contrastive losses a bigger batch also means more
  negatives (InfoNCE is capped at log B and biased at small B), which
  argues for large B; the critical batch size (McCandlish et al. 2018)
  and the generalization-gap work (Keskar 2017, then Hoffer 2017 and
  Shallue 2019: mostly fewer updates and untuned lr) argue it saturates.
  Recent small-batch results (Marek et al. 2025) are for single-epoch
  LLM training; we are wall-clock bound, not data bound.
- What bounds B here: distinct groups (decks never bind; neighbour
  anchors do for small games: Lorcana 265, StS2 451) and, mainly,
  distinct cards the structures touch (Lorcana 521, Dominion ~140).
  More decks raise both; the card pool is the hard cap. Option C and
  cross-game batches widen a small game's batch without new data.
- Gradient noise scale: per source if measured; it captures only the
  averaging benefit of B, not the extra negatives, so the sweep below is
  the better test.

**Quick check, run 2026-11-19** (scratchpad `batch_size_check.py`,
`.csv`, `.log`; not an experiment). Each source alone from a fresh head,
~60 s of training per run (steps from a measured ms/step), B = 512 to
4,096 with sqrt lr scaling from 3e-4, warm-up 5% then cosine, 2 seeds,
V = 4. Scored at 25/50/100% of the budget. ms/step with the eager step
(fused AdamW, cached masks, lean InfoNCE): 2.5 at B = 512 and 1,024
(host-bound: B = 1,024 is free, ~400k cards/s), 5.3 at 2,048, 13.3 at
4,096.

Final scores, mean of 2 seeds (seed pairs differ by up to ~0.01):

| source | measure | 512 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|---|
| mtg decks | deck AUC | 0.908 | 0.903 | 0.903 | 0.905 |
| mtg teacher nbrs | deck AUC | 0.920 | 0.910 | 0.904 | 0.915 |
| mtg teacher nbrs | nbr AUC (TEST) | 0.952 | 0.946 | 0.946 | 0.947 |
| lorcana decks | deck AUC | 0.848 | 0.864 | 0.861 | 0.857 |
| lorcana decks | deck AUC, covered cards | 0.879 | 0.879 | 0.878 | 0.880 |
| lorcana teacher nbrs | deck AUC | 0.810 | 0.809 | 0.813 | 0.813 |
| lorcana teacher nbrs | nbr AUC (TEST) | 0.737 | 0.739 | 0.730 | 0.737 |

1. **Batch size barely matters for quality at a fixed wall-clock**:
   every source within ~0.01 across B = 512-4,096, about the seed
   spread. No sign that bigger is better, nor that small sources are
   hurt (Lorcana's 265 anchors drawn ~8 times per batch at B = 4,096).
2. Bigger B learns faster early on Lorcana teacher neighbours (deck AUC
   at 15 s: 0.76 at B = 512, 0.78-0.79 above), then the arms converge.
3. **MTG teacher neighbours peak at the first checkpoint (15 s) and
   decline** (deck AUC ~0.93 -> ~0.91, nbr AUC ~0.957 -> ~0.947) in every
   arm: 60 s over-trains it. A serious run needs scoring during training
   and best-checkpoint selection. Lorcana is still improving at 60 s.
4. Lorcana decks show the deck AUC confound live: all-card AUC rises
   0.016 from B = 512 to 1,024, but covered-card AUC is flat, so the gain
   is in where uncovered cards sit, not in synergy among played cards.
5. Pragmatic choice: **B = 1,024** (free throughput doubling eagerly;
   quality no different). Larger B buys nothing measured here.

Caveats: single sources, 60 s runs, one lr rule, no Gwent, deck AUC's
known confound (`src/evaluation/intrinsic/README.md`).

## 15. Settled

- Per-game split reading (topic 4): accepted as the reading, with small
  deltas (but see topic 17's possible confound).
- Masking stays on (topic 11).
- linear-cls is evaluation-only (topic 6).
- The R replica runs in the resident trainer, not the offline harness
  (topic 3).
- The real trainer's throughput gap is explained and closed (topic 7);
  follow-ups in `src/training/resident_training/TODO.md`.
- Quality, especially per game, is read from AUC (deck, neighbour,
  Gwent), not from TEST loss / baseline, whose ceiling differs by game
  (topic 17). Batch collisions are not a reason to keep G small.
