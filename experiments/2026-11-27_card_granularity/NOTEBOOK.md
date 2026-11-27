# Card granularity and field density (engineering spike)

**Status:** running
**Dates:** 2026-11-27 -
**Parent:** [2026-11-27_transfer_levers](../2026-11-27_transfer_levers/NOTEBOOK.md) · **Branch:** `card_granularity`

> Before the GPU tensor (X) refactor is designed, map how much a card's
> fields carry and where (whole card, field, sentence, token), and
> whether finer frozen inputs train heads that do better on unseen cards
> and unseen games.

## Aim

**An engineering research spike; understanding first, not a fix.** The
human (2026-11-27): "the focus is just understanding more about the
waters we're swimming in", with the long-term eye on transfer to unseen
games and to unseen cards of trained games. The results feed the
`architect` session on the X refactor (per-field X, GPU-side masking),
so each part says which design choice it informs. Five questions, each
with its own verdict:

- **Q1 Field density (hypothesis H1).** Card fields differ in how many
  dimensions their frozen embeddings use, and a cheap length statistic
  predicts it. Measure: per key, the participation ratio (PR) of the
  covariance of 200 sampled distinct field vectors (and k90, the
  components for 90% of the variance). Two parts:
  - **"Fields differ":** supported if, over the keys with ≥ 200
    distinct values, the largest PR is ≥ 3× the smallest.
  - **"Length predicts it":** supported if Spearman ρ between a key's
    mean value length (characters) and its PR is ≥ 0.6 over those keys;
    refuted if ρ < 0.3; in between, length is a weak proxy.
  - The ≥ 200 rule leaves out most short numeric and categorical keys
    (cost, hp, rarity), the ones the human worries about. A secondary ρ
    over every key with ≥ 20 distinct values, at 20 samples each, covers
    them (k90 then counts out of at most 19). The keys and length range
    each ρ covers are reported.
  - Informs: whether a per-field width could be set from length (the
    human's proposal), and how wide each field needs to be.
- **Q2 Short-field resolution (descriptive).** How far apart are values
  of one short key ("cost": 4 against 5), with the key in the text and
  without it? A pilot in the design chat (2026-11-27, below) found
  adjacent values at centred cosine 0.91-0.95 with the key and
  0.73-0.86 without. This part regenerates it from a script and adds
  more keys. Informs: key in the text, or a key embedding beside the
  value.
- **Q3 Key alignment (hypothesis H2).** The frozen encoder places
  same-meaning keys of different games near each other (the human's
  theory of transfer: cost, attack, colour mean similar things across
  games). Measure: for cross-game key classes fixed before any result
  (Method), the share of keys whose nearest key from another game (by
  cosine of the humanised key name's embedding) is in the same class
  (top-1), or among the 5 nearest (top-5). Judged only on candidates
  that share **no substring of 4 or more characters** with the key
  (`hp` against `health`, `ink` against `color`; not `colors` against
  `color`), because the classes are built from name rules and shared
  spelling would match on its own. **Supported if** top-5 there is
  ≥ 50%, ≥ 2× chance, **and** above the character-trigram baseline's
  top-5 on the same candidates; **refuted if** top-5 is ≤ 1.25× chance
  or not above the trigram baseline.
- **Q4 Linear information by granularity (hypothesis H3).** Finer frozen
  X keeps more deck behaviour that a linear map can read for cards it
  never saw. Measure: probe C (`2026-11-11_teacher_vs_real_pairs`,
  finding 5): ridge from X to the TRAIN teacher's vectors, predictions
  out of sample for every card, scored as an encoder on TEST decks.
  **Supported if** the per-field concatenation beats the whole-card mean
  on the held-out-anchor deck AUC, macro over the 14 teacher games, by
  ≥ 0.01 and in ≥ 10 of 14 games, **and** beats card_mmm (also wider
  than 768) by ≥ 0.005, so the gain is not width alone; **refuted if**
  it is within 0.005 of the whole-card mean, or below. The equal-width
  arms (field_mean, field_tokmean) say whether fields help without
  extra width.
- **Q5 Trained heads by granularity (hypothesis H4, the main question).**
  A head that attends over finer units (fields, sentences, tokens)
  beats one fed the whole-card mean, on unseen cards of trained games
  and on unseen games. Measure: the parent's TEST scorer
  (`2026-11-26_transfer_metrics/analysis/score_population.py`): pool
  games' held-out-anchor deck AUC (unseen cards), and the U5 panel
  (deck AUC and completion recall@10 on five deck games no run trains
  on, as `transfer_levers` defines it). Two primary metrics: the pool's
  held-out-anchor deck AUC (macro over the 10 pool games) and U5 deck
  AUC (macro over 5).
  - **Noise rule** (as `transfer_levers` adopted at its conclusion
    review): SD = the larger of the control's 3-seed SD and a floor.
    Floors from `../2026-11-27_transfer_levers/results/levers_noise.csv`:
    U5 deck AUC 0.00354. The pool held-out-anchor deck AUC has no prior
    estimate; its floor is taken as the same 0.00354 (an assumption).
    A one-seed arm against the 3-seed control mean passes at a gap over
    2 × SD × √(4/3).
  - **Pilot pass, then re-seed:** an arm that passes on either primary
    metric, without falling past the same threshold on the other, is
    re-run at seeds 1 and 2 inside this experiment, and judged on its
    3-seed mean against the control's (gap over 2 × SD × √(2/3)). With
    7 finer arms × 2 metrics, a lone one-seed pass is expected by chance
    now and then; only a re-seeded pass counts.
  - **Supported for a unit** if a re-seeded arm of it passes.
    **Refuted** if no finer arm passes even its one-seed pilot.
  - token8_card_mean (one seed) borrows the 10-game control's SD; said
    wherever the token arms are compared.

## Background

- **Where the idea came from.** `chat_topics.md` topic 2 (one vector per
  card field; masking, dimming, replacing and mixing become tensor
  operations), `plans/resident_training.md` Later items 3 (token-level
  X) and 4 (per-field inputs), and the design chat of 2026-11-27, which
  measured (scratch scripts, regenerated here): 106,337 cards, 10.7
  top-level fields per card on average (4 in Dominion, up to 20 in
  Digimon); 1,132,950 field slots but only 202,782 distinct field
  texts, so a deduplicated table costs ~297 MiB against ~1.7-2.2 GiB
  dense; two-thirds of field slots are ≤ 8 tokens, while fields over 32
  tokens are 37% of distinct texts and 77% of field tokens.
- **The human's concern** (2026-11-27): one width for a 5-character
  field and a 100-character one inflates the short and squeezes the
  long; "some fields require more semantic expressive depth than
  others". Options listed: per-field whitening, fine-tuning the text
  model, other poolings (mean ⊕ max ⊕ min), per-field, per-sentence and
  raw-token inputs. Keys must stay, for cross-game transfer.
- **Earlier evidence.** Pooled frozen text predicts the teacher poorly
  for unseen cards (probe C 0.83 against the teacher's 0.944;
  `teacher_vs_real_pairs` finding 5), and that experiment could not
  separate the pooling from the text model. The knob sweeps put a
  ceiling of about 0.89-0.90 on trained-game deck AUC with today's
  input (finding 6). `transfer_levers` (HA, HG refuted) moved transfer
  work to the input side. A trainable pooling added little over the
  whitened mean in the object trainer (`2026-10-10_pooling_pilot`), but
  that was over whole-card tokens, with the encoder's context intact.
- **Related work.** Participation ratio as an effective dimension
  (Gao et al., "A theory of multineuronal dimensionality",
  bioRxiv 2017; Recanatesi et al., arXiv:2007.06555); anisotropy of
  contextual embeddings (Ethayarajh, arXiv:1909.00512); Matryoshka
  representations, nested widths in one vector (Kusupati et al.,
  arXiv:2205.13147; `nomic-ai/modernbert-embed-base` documents 256 of
  768 at MTEB 61.17 against 62.62); set encoders with attention
  pooling (Lee et al., Set Transformer, arXiv:1810.00825); tabular
  transformers that embed each column as a token with a column
  embedding (Huang et al., TabTransformer, arXiv:2012.06678; Gorishniy
  et al., FT-Transformer, arXiv:2106.11959) are the closest analogue of
  "a card as a set of keyed fields".

## Method

### Terms

- **Field:** a top-level key of a card's `raw_content` and its value.
  **Field text:** `"key":value` in the compact JSON
  `serialize_card_to_json` uses (key in the text). **Value text:** the
  value's JSON alone. **Key text:** the key's JSON string (`"mana_cost"`).
- **Long field:** a field whose field text is over 32 ModernBERT tokens
  (no special tokens; the threshold from the design chat's length
  buckets). **Parts** of a long field: the elements of a list value,
  the items of a dict value, or the pieces of a string value split by
  the regex `(?<=[.!?])\s+|\n+` (after a sentence end, or at a line
  break); any other value is one part.
- **Humanised key:** camelCase split, underscores to spaces, lower case
  (`convertedRetreatCost` → `converted retreat cost`).
- **Special tokens:** mean pooling keeps the encoder's CLS and SEP
  states (only padding is masked). In a short field (`"cost":4`, about
  6 tokens with them) they are a third of the pool, which by itself
  pushes short fields toward high mutual cosine and low PR. Q1 and Q2
  are therefore also reported with CLS and SEP left out of the mean.
- **Unit:** one input vector of a card. Granularities: **card** (one
  unit, today's X), **field** (one per field), **sentence** (one per
  field, except long fields, which give one unit per part: a list
  element, or a sentence of a string, each written as `"key":part`),
  **token** (every token state of the whole card), **hybrid** (one per
  short field, plus every token state of each long field's text).
- Every unit vector comes from the same frozen stages as today's X: the
  knob-sweeps model (ModernBERT-base, token whitening
  `data/whitening/2026-11-22_resident_knob_sweeps.pt`, fp16), mean
  pooled over the unit's tokens (token units are the whitened states
  themselves). Distinct texts are encoded once (a deduplicated table).
- **Arm:** one compared configuration; **run:** one training run.

### Data

The card binders `data/final/cards/<game>.jsonl` (106,337 cards, 18
games) for Q1-Q3, minus **Gwent** (VALIDATION, spent once; not read by
any part of this experiment). Q4-Q5 use the knob-sweeps holdout (seed 0,
card tiers 8:1:1, Gundam held out at TEST, Gwent at VALIDATION), the
knob-sweeps teacher (PPMI-SVD, dim 128, top-32 neighbours), and TEST
data only.

### Q1 and Q2: density and resolution (`analysis/field_density.py`)

- Every distinct field text of every game but Gwent, encoded once.
- Q1: for each (game, key) with ≥ 200 distinct field texts, 200 sampled
  (seed 0), centred; PR = (Σλ)² / Σλ²; k90, k95. Length statistics:
  mean and SD of value characters and of field-text tokens, the number
  of distinct values. Spearman ρ of PR with each. Keys with fewer
  distinct values are reported (PR ≤ count − 1 caps them) but not in ρ.
  A side check: PR of 200 whole-card vectors per game, for scale.
  Secondary: every key with ≥ 20 distinct values at 20 samples. Both
  with and without CLS/SEP in the mean (the no-specials variant
  encodes the sampled texts again).
- Q2: numeric keys (MTG cmc, power; Hearthstone cost, health; Pokémon
  hp; FaB pitch, defense; Lorcana cost; One Piece power) and categorical
  keys (MTG rarity, colors; Hearthstone cardClass; Pokémon types;
  Lorcana ink): centred cosine (centred on the mean of 20,000 sampled
  distinct field texts) of adjacent and distant values, field text
  against value text, and Spearman ρ of value gap against cosine.

### Q3: key alignment (`analysis/key_alignment.py`)

Keys: every (game, key) on ≥ 1% of a game's cards (Gwent excluded),
listed from the binders before any encoding. Each key text is encoded
alone, as written (`"mana_cost"`) and humanised (`mana cost`,
`converted retreat cost`). **Equivalence classes, fixed before
encoding** by rules on the key name only (first match wins, in this
order):

| class | rule on the key name |
|---|---|
| cost | contains `cost`, or is `cmc` |
| health | is health, hp, toughness, defense, def, willpower or life |
| attack | is attack, power, atk, ap, bp, dp, might, strength or damage; ends in `_bp`; or contains `power` |
| colour | contains `color`, or is ink, aspects, cardClass, classes or domains |
| type | contains `type` |
| tribe | is traits, special_traits, races, family or classifications |
| text | is text, oracle_text, textbox, description, rules or abilities; or contains `effect` or `description` |
| level | is level or rank |
| name, rarity, set | is that name |

Every other key is in no class, but stays a candidate neighbour. The
script writes the member list to `results/key_classes.csv` before it
reads any embedding; that file is the pre-registration.

Measure, per key in a class: among other games' keys, is the nearest
(cosine) in the same class (top-1), or is one of the 5 nearest (top-5)?
Three candidate sets: (a) all other-game keys; (b) only those with a
**different name**; (c) only those sharing **no substring of 4 or more
characters** with the key (humanised names, spaces removed). Identical
names (`cost`, `name`, `set`) match by construction in (a), and the
name rules put shared spellings (`mana_cost`, `energy_cost`; `colors`,
`color`) in one class in (b), so **H2 is judged on (c), humanised
form**, over keys whose class has a member in (c). The
as-written form is reported beside it. Chance: the class's share of the
candidates (top-1), and 1 − C(n − m, 5)/C(n, 5) for top-5 (n
candidates, m in class). Lexical baseline: the same hits with
nearest neighbours by character-trigram Jaccard of the humanised names.

### Q4: probe C by granularity (`analysis/probe_by_granularity.py`)

- Games: the 14 teacher games. Target: each game's TRAIN teacher
  vectors (unit length), on the rows the TRAIN teacher covers.
- Ridge (closed form on the GPU, α from a 5-fold grid of 10⁻¹-10⁴ on
  the covered rows) from X to the target. Every covered row gets a
  5-fold out-of-fold prediction; every other row (TEST-tier and other
  uncovered cards) the full fit's. Then the predictions are scored as
  an encoder by the parent scorer's deck tasks on the TEST decks (512
  per game, seed 0).
- Arms (the only difference is X):

  | arm | X | width |
  |---|---|---|
  | card_mean (control) | today's X: whole-card whitened mean | 768 |
  | card_mmm | whole-card mean ⊕ max ⊕ min over whitened tokens | 2,304 |
  | field_mean | mean of the card's field vectors | 768 |
  | field_tokmean | field vectors weighted by their texts' token counts (each token weighs equally, as in card_mean) | 768 |
  | field_concat | field vectors in a fixed per-game key order (keys on ≥ 1% of the game's cards; zeros where absent) | 768 × keys |
  | value_concat | as field_concat, value text only (the key is the slot) | 768 × keys |

- Confound: the concatenations are wider, so ridge has more to fit; α is
  chosen by cross-validation, and field_mean and field_tokmean are the
  equal-width checks. field_tokmean against card_mean is the cleanest
  "context between fields" comparison available: same token weighting,
  but each field encoded alone (each with its own CLS and SEP).
- α: one value per (arm, game), from a grid of λ · tr(XᵀX)/p with λ in
  10⁻⁴ … 10² (13 values), by the 5-fold mean squared error on the
  covered rows; the same folds give the out-of-fold predictions (a
  small optimistic bias, equal across arms).
- Parity check before any arm: this script's card_mean (its own frozen
  stages) against the parent scorer's X from the feature cache, cosine
  ≥ 0.999 per row, as `teacher_vs_real_pairs` checked its cache.
- Whole cards are truncated at the encoder's 384 tokens; single fields
  are too short to be. The number of truncated cards per game is
  reported.

### Q5: trained heads by granularity (`analysis/granular_training.py`)

- **Recipe:** the `transfer_levers` 10-game pool control
  (`games10_d0`): MTG, Yu-Gi-Oh, Pokémon, Digimon, Slay the Spire 2,
  Star Wars Unlimited, Dragon Ball Masters, Dragon Ball Fusion World,
  Battle Spirits Saga, Dominion; their base diet weights; head width
  512 × depth 3, output 256; B 1,024 (512 groups × 2); 100k steps;
  head_lr 3e-4, cosine, warmup 2,000; temperature 0.07; seed 0.
  **Changed for every arm:** V = 1 (canonical input only, no masking)
  and no self-pair sources (they need input variants), so that no arm
  has an augmentation the others lack. The sources are decks and
  teacher neighbours. No in-run scoring; the final (`latest/`) head is
  scored.
- **Set head** (every arm but card_mean): units `[B, U, 768]` with a
  padding mask → masked attention pooling with one learned query
  (`src/encoder_model/pooling/attention_pooling.py`, 768 parameters) →
  the same residual MLP as the control. card_mean feeds the MLP
  directly.

  | arm | units | pool | pool |
  |---|---|---|---|
  | card_mean (control; seeds 0, 1, 2) | 1 | - | 10-game |
  | field_meanpool | fields | mean (no parameters) | 10-game |
  | field_tokmeanpool | fields | mean weighted by token count | 10-game |
  | field_attn | fields | attention | 10-game |
  | valuekey_attn | value vector + key vector (summed) per field | attention | 10-game |
  | sentence_attn | sentences | attention | 10-game |
  | hybrid_attn | short fields + long-field tokens | attention | 10-game |
  | token8_card_mean | 1 | - | 8-game |
  | token8_attn | whole-card tokens | attention | 8-game |

  - field_tokmeanpool against card_mean: encoding fields apart (no
    context between them) under the same token weighting.
    field_meanpool against field_tokmeanpool: each field weighs the
    same, so short fields gain weight. field_attn against
    field_meanpool: attention over fields. valuekey_attn against
    field_attn: the key as its own vector. sentence_attn and hybrid_attn
    against field_attn: more units for long fields.
  - **Token arms on an 8-game pool:** the 10-game pool's whole-card
    token states are 18.0 GiB in fp16 (12.6M tokens), more than the
    16 GB GPU. The 8-game pool drops MTG and Pokémon (6.2 GiB);
    token8_card_mean is its control, so token8_attn is compared only
    with it.
- **Scoring:** every head on the parent's TEST pass: the pool games
  (deck AUC all and held-out-anchor, completion, intruder AUC; label
  probes), U5 (Gundam, Hearthstone, Flesh and Blood, One Piece,
  Lorcana; deck panel), and the label-only games. U5's games other than
  Gundam are in the whitening fit and the teacher build (the
  `transfer_levers` leak note); Gundam is clean, so a U5 result that
  does not show on Gundam is read with care.
- **Predictions, written now.** (a) field arms gain on the pool's unseen
  cards (more of each field survives) and the gain grows from
  field_meanpool to field_attn; (b) sentence and hybrid gain over
  field_attn mainly in rules-text-heavy games (MTG, Yu-Gi-Oh, Pokémon,
  Digimon); (c) unseen-game transfer is uncertain: separate fields could
  help through shared keys, or hurt through lost context. A field arm
  within 2 SD of the control everywhere means granularity is not the
  lever at this head size, and the refactor should not be justified by
  quality alone (VRAM and GPU masking remain reasons).
- **Confounds.** Attention pooling adds 768 parameters; units per card
  change step time (equal steps, not equal time); field units lose the
  context between fields (part of the treatment, not separable here);
  the whitening was fitted on whole-card tokens and is applied to
  shorter texts too (shared by all arms); V = 1 without self pairs is
  not the knob-sweeps base recipe, so these heads are compared with
  each other, not with `transfer_levers`' controls.

- **Configs:** generated from
  `../2026-11-27_transfer_levers/configs/games10_d0.yaml` by
  `analysis/make_configs.py`; the diff is logged. Expected differences:
  the self_pairs sources dropped (which shifts each game's diet toward
  decks and teacher neighbours equally), `inputs:` cut to the canonical
  recipe, no `evaluation:` block, and the run directory.
- **Pilot first:** each new head type (field set, hybrid, token) runs
  2,000 steps before the queue, to check that it runs and to measure
  its step time and peak VRAM. The hybrid's long-field token table is
  measured before launch; if it does not fit next to the head, the
  hybrid moves to the 8-game pool with the token arms.

### Cost

- Encoding: ~203k field texts, ~190k value and key texts, ~330k
  sentence units, and the long fields' tokens (~4-6 GiB fp16 for the
  pool): ~30-60 min of GPU in all, cached under
  `data/runs/2026-11-27_card_granularity/units/`.
- Q1-Q3: minutes after encoding. Q4: ~30 min (14 games × 5 arms of
  ridge, plus scoring).
- Q5: 11 runs, plus 2 re-seeds per arm that passes its pilot; card and
  field arms ~8-15 min each (knob-sweeps base: ~8 min), sentence and
  hybrid ~20-40 min, token8_attn ~30-60 min; scoring ~3 min per head.
  The token and hybrid arms need token states for the scored games too
  (U5 and the label-only games), encoded at scoring time, one game at a
  time. About 5-7 h in all, each run under 1 h.
- Disk: ~2.4 GB per run (`experiments/README.md`), ~30-40 GB in all;
  unit tables under 1 GB (tokens are never saved).
- RAM: unit tables under 1 GB; scoring at most 3 heads per invocation
  (`score_encoders.py` tripped the memory check with more). Under the
  ~24 h gate.

## Recipe

(Filled in as the scripts are written.)

## Log

### 2026-11-27 · Design (PI, non-interactive)

What: the human asked for this spike after a design chat (summarised in
Background) and handed over: "I'll let you run these experiments and
directions for a while. Create a branch, make prototype implementations
for the different components we need (per field embedding, per
sentence, per token etc)." Prototypes live in `analysis/`, not `src/`;
a full implementation goes through `architect` and the design recipe
later.
Why this shape: Q1-Q4 need no training and answer the density and
linear-information questions in minutes; Q5 is the costly part and
reuses the resident trainer unchanged, wrapping only each source's
gather and the head (as `transfer_levers` wrapped the loss).
Pilot already seen (design chat, scratch script, not a result):
adjacent values of small integer keys at centred cosine 0.91-0.95 with
the key in the text, 0.73-0.86 without; ρ(value gap, cosine) −0.64 to
−0.86 for small integers, near 0 for multi-digit string numbers.

### 2026-11-27 · Design review (experiment-critic, design mode) and changes

What: one design-mode pass of `experiment-critic`, standing in for the
human's approval (non-interactive mode). Three blocking concerns and six
others; all adopted:
1. *Q3 could pass on spelling alone* (the classes are name rules, so a
   class shares words). Changed: H2 is judged on candidates sharing no
   word with the key, in the humanised form, with a character-trigram
   baseline scored the same way; the humanising rule is stated.
2. *Q5's noise rule was weaker than `transfer_levers`' final one.*
   Changed: SD floors from `levers_noise.csv`, the √(4/3) one-seed
   adjustment, two named primary metrics, and re-seeding inside this
   experiment before any "supported". The pool metric's floor is an
   assumption, stated.
3. *field_meanpool against card_mean mixes lost context with
   reweighting.* Changed: token-weighted field means added to Q4
   (field_tokmean) and Q5 (field_tokmeanpool).
4. Special tokens in short fields: named as a confound; Q1 and Q2 are
   also run without CLS and SEP.
5. Q1 left out the short keys: a "fields differ" criterion and a
   secondary 20-sample ρ added.
6. Q4's width confound: the verdict now also needs field_concat to beat
   card_mmm.
7. A parity check (cosine ≥ 0.999 against the cache's X), 2,000-step
   pilots per head type, and the 384-token truncation count added.
8. Cost corrected (2.4 GB per run, RAM, token states for scored games,
   a measured hybrid table with a fallback).
9. Configs generated from `games10_d0.yaml` with a logged diff; the
   sentence splitter written into Terms.

Also before any embedding was read: the class rules put Lorcana's
`willpower` in *attack* (the "contains power" rule came first); the rule
order now checks health before attack. `results/key_classes.csv`
(234 keys) is the pre-registration.

### 2026-11-27 · Design re-check (experiment-critic) and the last change

What: the re-check passed blockers 2 and 3 and kept blocker 1: a
no-shared-word filter still lets plurals and compounds through
(`colors`/`color`, `type`/`types`/`supertype`), so colour and type would
still be judged on spelling. Changed, taking both of the critic's
suggestions: set (c) is now "no shared substring of 4 or more
characters", and "supported" also needs the encoder's top-5 above the
trigram baseline's. Not sent back for a third check: the change is the
critic's own suggested fix, applied as worded. No other blockers; the
design is treated as approved (non-interactive mode).

### 2026-11-27 · Q5 definitions pinned (before any result)

What: two details the Aim left open, fixed to match `transfer_levers`
(whose noise floors this experiment borrows):
- U5 deck AUC is the `all` view on TEST decks (the levers floors were
  measured on it); the pool's primary metric is the `heldout_anchor`
  view (anchors are TEST-tier cards, unseen in training).
- Dominion is left out of the pool's deck macro means, as the parent
  leaves it out of the deck families (its deck metric is suspect), so
  the pool metric is a macro over 9 games.
- The frozen mean (today's X, no head) is scored as a reference row.
Prototype code: `analysis/granular_units.py` (unit texts, frozen
stages, tables), `granular_arms.py` (unit stores, SetHead),
`granular_training.py` (a run), `granular_scoring.py` and
`score_granular.py` (the parent's TEST pass over per-game embeddings),
`make_configs.py` (configs; the diff against `games10_d0.yaml` is in
`data/runs/2026-11-27_card_granularity/config_diff.txt` and is exactly
the expected one: run directory, self_pairs sources and their positives
entry, the three masking recipes, the `evaluation:` block, and for
token8 MTG's and Pokémon's sources).

### 2026-11-27 15:39 · Incident: both background jobs stopped for low memory

What: Claude Code's low-memory guard stopped the two jobs that were
running at once: `build_units.py` (started 15:26; it had saved the key,
humanised-key and field tables, 200,162 field vectors in 399 s, and was
encoding the value table) and a 2,000-step card_mean plumbing pilot
(started 15:37; it had reached source assembly). The guard killed only
their shells; the pilot's Python process kept running, so it was ended
by hand to honour the stop. Free RAM after: 15.4 GB of 31.9 GB.
Why it matters: nothing is lost but time; the saved tables are reused
(`unit_table` reloads a table whose texts match). Likely causes, not
established: two GPU jobs at once, each with its own ModernBERT and
data in RAM; or the machine preparing to sleep (seen before).
Next: per the project's rule for memory stops, no retry without the
human's OK. When retried: one job at a time (encoding first, then the
pilot), memory checked before each.

## Results

## Conclusions

## Open questions
