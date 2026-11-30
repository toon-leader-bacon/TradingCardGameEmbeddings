# Card granularity and field density (engineering spike)

**Status:** awaiting review (Q7 seed 0 done; no re-seeds under the rule)
**Dates:** 2026-11-27 - 2026-11-28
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
- **Q6 Fields kept apart past the pool (hypotheses H5, H6; added
  2026-11-28 at the human's request, in this notebook; Log).** Every Q5
  head averaged a card's units into one 768-wide vector before the MLP,
  so Q5 tested finer *inputs* through a single-vector bottleneck.
  - **H5 (the bottleneck):** heads that keep several views of a card's
    fields past the pool beat the matched single-vector head. Two
    designs: several learned attention queries, concatenated (field_mq4,
    field_mq8), judged against **field_attn** (one query, Q5's 3 seeds),
    since one-query attention already clears this rule against
    field_meanpool (U5 +0.009 against a 3-seed bar of 0.006); and one
    projected slot per key class (field_slots_dense, field_slots_flat),
    judged against **field_meanpool** (class means without attention).
    Capacity control: **field_mq4_tied** (one query, its output repeated
    4 times: the same 3,072-wide MLP input and parameter count as
    field_mq4, one view). A multi-query arm supports H5 only if its
    3-seed mean also beats field_mq4_tied's on the same metric; a gain
    over field_attn without that is read as capacity.
  - **H6 (interaction among fields, a separate question):** 2
    self-attention blocks among a card's fields before an equal-weight
    mean (field_xf2) beat field_meanpool. This still pools to one vector,
    and a narrower one (256), so it says nothing about the bottleneck.
  - **Rule** (as Q5, per arm against its control's 3 seeds): SD =
    max(control 3-seed SD, the 0.00354 floor); one seed passes at a gap
    over 2 × SD × √(4/3); an arm that passes either primary metric
    without falling past the threshold on the other is re-run at seeds 1
    and 2 and judged on its 3-seed mean (gap over 2 × SD × √(2/3)).
    field_mq4_tied is re-seeded whenever field_mq4 or field_mq8 is.
    **Supported** for a design if a re-seeded arm passes (and, for the
    multi-query arms, beats the tied control); **refuted** if no arm of
    the design passes its one-seed test.
  - **Density widths (the human's question):** if either slot arm passes
    its one-seed test, both are re-seeded. Dense widths **help** if
    field_slots_dense's 3-seed mean is above field_slots_flat's by over
    2 × SD × √(2/3) on either primary metric without being below it past
    that on the other; **do not help** if it is not above by that much on
    either; **hurt** if flat is above dense by that much. If neither
    slot arm passes, the density question is **not tested** here.
  - Control SDs: field_meanpool pool 0.0003 → floor 0.00354, U5 0.0036;
    field_attn pool 0.0019 → 0.00354, U5 0.0040. Both U5 bars are about
    3× tighter than Q5's (card_mean's U5 SD 0.0116), so chance one-seed
    passes are likelier; only re-seeded passes count. Gundam, the clean
    unseen game, is reported per arm and read as in Q5.
- **Q7 The field-set encoder's shape (added 2026-11-29 at the human's
  request; revised after the design check, Log).** It sets the default of
  the pluggable field-set encoder in `plans/per_field_x.md`. The
  reference is **field_mq8** (Q6, 3 seeds): 8 learned attention queries
  over the fields, concatenated ("PMA-8 alone"). Key-class slots are not
  candidates: the human ruled hand-made slots out of the main
  architecture on 2026-11-29 (arbitrary JSON in, no mapping). The arms
  use 2 pre-norm self-attention blocks (SA), width 768, 8 heads:
  - **H7a** (message passing before a rich readout helps): field_sa_mq8
    (SA, then PMA-8) beats field_mq8, **and** beats **field_saself_mq8**
    (the capacity control: the same blocks with each field attending only
    to itself, so the same parameters without message passing);
  - **H7b** (the readout matters once fields interact): field_sa_mq8
    beats field_sa_mean (SA, then the mean);
  - **H7c** (the 8 views gain from interacting): field_mq8_sa (PMA-8,
    then SA among the 8 outputs) beats field_mq8;
  - exploratory: field_sa_mean against field_xf2 (width 768 and 8 heads,
    against 256 and 4).
  - **Rule** (as Q6). SD = max(field_mq8's 3-seed SD, 0.00354): pool
    0.00354, U5 0.0069.
    - Seed 0 of every arm first. One seed passes or falls at 2 × SD ×
      √(4/3) (pool 0.0082, U5 0.0159). An arm that passes or falls on
      either primary metric is re-run at seeds 1 and 2. field_saself_mq8
      and field_sa_mean are re-seeded whenever field_sa_mq8 is, since H7a
      and H7b need them at 3 seeds.
    - Verdicts on 3-seed means at 2 × SD × √(2/3) (pool 0.0058, U5 0.0113):
      **supported** if the arm passes a metric without falling on the
      other; **refuted** if it falls on one without passing the other;
      **trade-off** if it passes one and falls on the other; otherwise
      **no difference at this resolution**. An arm not re-seeded reads as
      no difference at one seed.
    - H7a and H7b are the pair tests at the same threshold.
    - The width comparison uses field_meanpool's SD (field_xf2's
      control): U5 threshold 0.0059.
  - **Default rule:** the encoder default stays PMA-8 alone unless a
    self-attention arm's 3-seed mean passes **U5** against field_mq8
    without the pool falling. A pool-only pass doesn't move it: the
    capacity confound predicts exactly that. For field_sa_mq8, it must
    also beat field_saself_mq8 on U5, or the gain reads as capacity. If
    several qualify, take the larger U5 gain.
  - Card-field retention (cost, type, rarity; full probe, mean over the
    TEST games) is reported for every arm. An arm more than 0.10 below
    field_mq8 on any of the three is flagged in the verdict, since a
    mixed diet will reward retention. Gundam is read separately, as in Q5
    and Q6.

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

### Q6: fields kept apart past the pool (`analysis/granular_arms.py`, Q6 arms)

- **Recipe:** Q5's exactly (10-game pool, V = 1, no self pairs, head
  512 × 3, output 256, 100k steps, seed 0 first), field units (one
  frozen vector per `"key":value`), padded gather. Only the pool and the
  MLP's input width change.

  | arm | pool | width into the MLP | parameters (head 1.32M unless said) | control |
  |---|---|---|---|---|
  | field_meanpool (Q5, 3 seeds) | equal-weight mean | 768 | 1.32M | - |
  | field_attn (Q5, 3 seeds) | attention, 1 query | 768 | +768 | - |
  | field_mq4 | attention, 4 learned queries, concatenated | 3,072 | +1.18M (MLP input) + 3k | field_attn; field_mq4_tied |
  | field_mq8 | attention, 8 learned queries | 6,144 | +2.75M + 6k | field_attn; field_mq4_tied |
  | field_mq4_tied | attention, 1 query, its output repeated 4 times | 3,072 | +1.18M + 768 | (capacity control) |
  | field_slots_dense | one slot per key class (12, Q3's pre-registered classes; unclassed keys in "other"): mean of the card's fields in that class, projected to the class's width; slots concatenated with 12 presence flags | 892 | +0.68M projections, +0.06M MLP input | field_meanpool |
  | field_slots_flat | the same, every slot 73 wide | 888 | about the same | field_meanpool |
  | field_xf2 (H6) | 768 → 256 projection, 2 pre-norm self-attention blocks over the card's fields (4 heads, FF 512, no dropout), then the mean | 256 | +1.25M transformer, −0.26M MLP input | field_meanpool |

  - Slot widths (`analysis/field_slots.py`, `results/slot_widths.csv`,
    written before any Q6 run): 4 × the class's median participation
    ratio from Q1 (PR runs 2-4× below k90 where both were measured),
    rounded up to a power of two, clamped to [16, 256]: text 256, name
    128, other 128, set / tribe / type 64, attack / colour / cost /
    health / rarity 32, level 16 (880 in all). Flat: 880 / 12 ≈ 73 each.
  - The slot layout is the same in every game, so unseen games (U5) fill
    the same slots through their own keys' classes; a key the class
    rules do not cover lands in "other".
- **Predictions, written now.** (a) If the single pooled vector is the
  bottleneck, field_mq4 and field_mq8 beat field_attn and field_mq4_tied
  on the pool's unseen cards. (b) Slots could help unseen games through a
  shared layout, or hurt where the class rules miss a game's keys
  (fields in "other": `results/slot_other_share.csv`, 0-34% per game;
  Gundam 9%, Hearthstone 2%, One Piece 14%, Lorcana 16%, Flesh and Blood
  12%); uncertain. (c) mq8 ≥ mq4 if more pooled views help. (d) dense >
  flat if a slot's width should follow its density. (e) H6: uncertain;
  Q4 found the context between fields worth nothing linearly. If no H5
  arm passes, the single-vector pool is not what limits these heads at
  this data and head size.
- **Confounds.** Parameter counts differ (table): the knob sweeps found
  that capacity lifts trained-game deck AUC and lowers transfer, so a
  pool-metric gain from mq8 may be capacity, and a U5 loss may be too.
  Step time differs (equal steps, not equal time). The MLP of every Q6
  arm but none of Q5's is built fresh at the new input width (Q5's
  arms share the control's initial MLP). The class rules are hand-made
  (Q3's pre-registration), and Q3 found the encoder cannot align keys
  across games by itself. The dense widths mix PR at 200 samples (long
  keys) with PR at 20 (short keys, capped at 19), and Q1 found PR tracks
  a key's number of distinct values as closely as its length, so the
  short classes' 16-32 widths partly reflect sample size and
  cardinality. The Q1 PRs include the U5 games' keys (Gundam among
  them): TEST games' unlabelled card text, used once, in a width rule.
  field_xf2 squeezes to 256 before the MLP (the others 768 or wider).
- **Checks before launch:** `analysis/smoke_units.py` on the new arms
  (finite outputs incl. the sentinel row, extra padding changes nothing,
  slot ids as the layout gives them) and on Q5's arms again (their
  ragged and padded paths still agree); 2,000-step pilots of field_mq8,
  field_xf2 and field_slots_dense for step time and VRAM.
- **Cost:** 6 runs at ~8-15 min (pilots decide) plus ~6 min of scoring
  each, then up to 12 re-seeds: about 2-5 h, each run under 1 h.
- **Design check:** experiment-critic, design mode, 2026-11-28 (Log).
- **Experiment 4 (not queued):** the same pools over hybrid units
  (short fields plus long-field tokens), only if Q6 finds a design that
  beats the single pool.
- **Q6 follow-up: is the slot gain cross-game alignment?** (human,
  2026-11-29; written before any run.) Arm **field_slots_shuffled**:
  field_slots_flat with each game's 12 classes relabelled by its own
  seeded random permutation (`field_slots.py`, `flat_shuffled`, seed 0;
  `results/slot_shuffle.csv`). Same widths (73), same parameters, same
  per-card grouping within a game. Across games, slot i no longer holds
  the same class: about 1 in 12 class pairs stays aligned by chance.
  3 seeds from the start (0, 1, 2). Tests on 3-seed means at 2 × SD ×
  √(2/3), with SD = field_meanpool's (pool 0.0058, U5 0.0059):
  - **alignment matters** if field_slots_flat is above
    field_slots_shuffled on U5 by over the threshold (pair test);
  - **separation alone helps** if field_slots_shuffled is still above
    field_meanpool on U5 by over the threshold;
  - both can hold. If neither holds, the read is that alignment gives
    the gain and the within-game grouping gives none on its own.
  - The pool metric is read the same way. Prediction: the pool falls
    little, since within a game the grouping is unchanged and the MLP
    sees which game it is only through the content. U5 falls toward
    field_meanpool or below, since an unseen game's slots carry no
    learned meaning.
  - Gundam is read as before.
  - Cost: 3 runs of about 12 min plus about 18 min of scoring.

### Q7: the field-set encoder's shape (`analysis/granular_arms.py`, Q7 arms)

- **Recipe:** Q6's (Q5's recipe, field units, padded gather).
  Self-attention blocks are PyTorch `TransformerEncoderLayer`: pre-norm,
  FF 2 × width, no dropout, a padding mask, no positional encoding (a
  card's fields are a set).

  | arm | encoder before the MLP | width into the MLP | parameters (head) |
  |---|---|---|---|
  | field_mq8 (Q6, 3 seeds; reference) | 8 queries over the raw field vectors, concatenated | 6,144 | 4.07M |
  | field_sa_mean | 2 SA blocks (768, 8 heads), LayerNorm, mean over real fields | 768 | 10.77M |
  | field_sa_mq8 | 2 SA blocks, LayerNorm, 8 queries, concatenated | 6,144 | 13.53M |
  | field_saself_mq8 (capacity control for H7a) | as field_sa_mq8, with the attention masked to self only | 6,144 | 13.53M |
  | field_mq8_sa | 8 queries over the raw field vectors, then 2 SA blocks among the 8 outputs, LayerNorm, concatenated | 6,144 | 13.53M |
  | field_xf2 (Q6, 3 seeds; width comparison) | 768 → 256, 2 SA blocks (4 heads), LayerNorm, mean | 256 | 2.31M |

  The self-only control reduces each attention to a per-field linear map
  (W_O W_V x_i). Every block is then a per-field residual MLP with
  LayerNorms: the same parameters, FF and norms, minus mixing between
  fields. No field reads another, so it needs no padding mask.
- **Predictions, written now.**
  - (a) H7a: uncertain. Q4 found the context between fields worth nothing
    linearly; Q6's field_xf2 gained on Gundam, not on the pool.
  - (b) H7b: the readout matters, so field_sa_mq8 > field_sa_mean on U5.
    field_xf2's collapse lost the most card information of any Q6 head.
  - (c) H7c: little or nothing, since concat → MLP already lets the 8
    views interact.
  - (d) Width: field_sa_mean ≥ field_xf2 on card-field retention.
  - (e) The control: field_saself_mq8 near field_mq8 on U5, perhaps above
    it on the pool (capacity).
- **Diagnostics** (`analysis/encoder_diagnostics.py`, written before any
  run; `results/q7_diagnostics.csv`), on up to 2,000 cards per pool and
  U5 game, cards with 2 or more fields:
  - smoothing: a card's mean pairwise field cosine before and after the
    SA blocks. field_saself_mq8 serves as the no-mixing check: per-field
    maps alone.
  - query specialisation: mean pairwise overlap of the 8 queries' weight
    maps (Σ min), their effective fraction, and the cosine between the 8
    pooled views.

  **Oversmoothing reading:** if field_sa_mq8 falls short of field_mq8, and
  its blocks raise the field cosine beyond field_saself_mq8's while its
  query overlap exceeds field_mq8's, the shortfall is read as
  oversmoothing. It is descriptive, not a test.
- **Confounds:**
  - **Parameters:** 2.6-3.3× field_mq8's. field_saself_mq8 controls this
    for H7a only; H7c and field_sa_mean have no matched control. The knob
    sweeps found capacity lifts trained-game deck AUC and lowers transfer.
    Hence the U5-only default rule.
  - **H7b also changes the MLP's input width** (768 against 6,144,
    +2.75M). Q6's tied-control reading found a change in the first
    layer's shape alone lifted U5 by +0.014.
  - **Every Q7 arm adds a LayerNorm** that field_mq8 lacks. In field_mq8_sa
    it normalises the MLP input directly, so an H7c gain could be the
    normalisation.
  - **MLP initialisation:** field_sa_mean (768 into the MLP) keeps the
    control's initial MLP, as Q5's arms did. The other arms build theirs
    fresh at 6,144.
  - **Step time** differs: equal steps, not equal time.
  - The width comparison changes width and heads together.
- **Checks before launch:** `analysis/smoke_units.py` on the four arms; the
  Q6 heads still load, and `pooled_width` is unchanged for them.
- **Cost and the fallback, set now:**
  - Q6's field_xf2 spent about 25 min of its 36 on its 2 blocks at width
    256. At 768 with FF 1536, a block's FLOPs per field are about 9× that,
    so seed 0 of field_sa_mean, field_sa_mq8 and field_saself_mq8 may take
    1.5-4 h each. field_mq8_sa attends over 8 views, likely under 1.5 h.
  - Pilots of 2,000 steps (field_sa_mq8, field_mq8_sa) at launch.
  - **Fallback, in order:** if any run projects over 2.5 h, or seed 0 plus
    the possible re-seeds over about 20 h, every SA arm drops to 1 block
    (same width and heads), and the notebook records the change before
    the queue. If it still projects over, report and wait for the human.
  - Scoring about 6 min a head; diagnostics minutes.
- **Launch is held for the human's signal** (2026-11-29).
- **Applied 2026-11-30:** the fallback fired at the pilots; every SA arm
  runs 1 block (Log, 2026-11-30 08:05). The table above shows the 2-block
  design as planned.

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

### 2026-11-27 · Environment check and memory cuts (human: "check the environment ... then you have go")

What: the human asked what else holds memory and for a smaller footprint
before the retry, then gave the go.
Seen (no job running): commit 25.2 of 38.4 GB, 15.5 GB physical free.
Firefox 9.6 GB private over 20 processes (kept open on purpose: it keeps
the machine awake, so pre-sleep is an unlikely cause of the stop),
Cursor 3.7 GB, Claude Code 1.7 GB, Steam's web helper 1.3 GB. Also 67
stale `tail -F | grep` log watchers from monitors of earlier sessions
(14 Oct - 27 Nov, all on finished runs' logs, orphaned): stopped. Headroom
for jobs: about 13 GB of commit.
The likely trigger, found in the code: the run config's feature cache has
a pinned RAM tier of 4 GiB, preallocated (non-pageable) on its first put,
and building X promotes disk hits into it; the scorer's reference model
carried the same tier. Changes (memory only; no number changes, since a
cached row is rounded the same whatever tier serves it, and nothing had
run yet):
1. Q5 configs drop `model.feature_cache.ram` (the regenerated diff
   against `games10_d0.yaml` adds exactly that removal).
2. The scorer's and Q4's X comes from the games10_d0 frozen stages with
   the disk tier only (Q4's parity check covers it).
3. Token states (token8, hybrid) are planned from tokenizer counts, then
   encoded straight into one preallocated GPU tensor; before, they were
   staged on the CPU (about 6 GiB for token8) and copied. Every encoded
   length is checked against the plan.
4. Q4 builds its ridge inputs on the GPU, not as float32 copies in RAM
   (up to ~2 GB for MTG's concatenation).
5. `build_units.py` frees the parsed binder before encoding.
Rule from here: one GPU job at a time; free memory checked before each.

### 2026-11-27 16:00-16:25 · Units encoded, smoke test, Q3 run (and a rule correction)

- `build_units.py` re-run alone (`data/runs/2026-11-27_card_granularity/build_units_2.log`):
  done in 1,561 s, no memory trouble. Distinct texts: 200,162 field,
  197,831 value, 148 key, 136,717 sentence parts, 105,073 whole cards
  (`results/unit_counts.csv`). The field table saved before the stop was
  reused (1 s).
- `analysis/smoke_units.py` (`data/runs/.../smoke_units.txt`): every arm
  passes on 12 cards each of MTG, Pokémon and Dominion. Token rows are
  checked against a direct encode by argmax alignment (≥ 0.98) and mean
  cosine (≥ 0.995), not by absolute values: the same text encoded alone
  or in a batch already differs by up to 0.25 in fp16 (measured), while
  alignment was 100% and mean cosine ≥ 0.9998.
- Readers now load tables as built (`saved_table`); `unit_table`'s
  exact-text check refused subsets (Q3's keys, Q4's 14 games).
- **Q3 ran, then a correction.** With the rule as written, set (c)
  ("no shared substring of 4 or more characters") let identical short
  names through: `hp` has no 4-character piece, so `hp`/`hp` passed and
  matched at cosine 1.000, against the set's purpose (no shared
  spelling). Seen in the first output (`hp`'s nearest was `pokemon.hp`).
  Corrected: a name shorter than 4 characters counts as shared when it
  appears whole in the other (`hp`/`hp_loss`, `def`/`defense`). Both
  outputs are kept: `results/key_alignment_summary_literal_rule.csv`
  (first) and `results/key_alignment_summary.csv` (corrected). Under
  either, H2 is not supported (Results).

### 2026-11-27 16:25-16:40 · Q1 and Q2 run; Q2 re-cut

- `field_density.py` ran (`data/runs/.../field_density.log`).
- Q2's first cut changed two things at once: the no-specials rows were
  centred on each key's own mean, the with-specials rows on the corpus
  background. Re-cut (`--q2-only`, the same encodings): all three
  centrings (none; background; per key) for both specials settings.
  Per-key centring is kept as its own column because it is the
  "per-field whitening" option the human raised.
- Q4 launched alone after this (free RAM 17.4 GB, commit 24.9 of 38.4 GB).
- Q2 re-run once more: the adjacent-step rule keyed on the maximum value
  picked 1,000 for MTG cmc because of Gleemax (cmc 1,000,000), leaving
  cmc without adjacent pairs; the step is now the commonest gap between
  consecutive values. Only cmc's row changed. This re-run (about 2 min
  of GPU) overlapped the start of Q4, against the one-job rule; memory
  stayed clear (Q4 was still building its plans).

### 2026-11-27 16:45 · Q4's parity gate failed; the control now uses the project's X

What: Q4 stopped at its parity check (`results/probe_parity.csv`): this
experiment's whole-card table against the feature cache's X has mean
cosine 0.99993-0.99998 per game, but 412 of 105,073 rows (0.4%) fall
below the pre-registered 0.999 per row, the lowest 0.949 (one Yu-Gi-Oh
card). Diagnosis: fp16 encodings depend on batch composition (the smoke
test measured up to 0.25 absolute difference per token for one text
alone against in a batch, at cosine ≥ 0.9998); the table was encoded in
length-sorted batches, the cache's rows in whatever batches first wrote
them. Not a units bug. Truncation: 60 cards exceed 384 tokens (50 MTG,
7 Dragon Ball Masters, 2 Digimon, 1 Dominion; `results/truncation.csv`).
Response (before any arm was scored): every card-level input is the
project's own X (`plan.x`, the cache's rows): Q4's card_mean control, Q5's
card arms at scoring (they train on exactly those rows), and the frozen
mean reference. card_mmm and the field arms use this experiment's
tables, which carry the same order of batch noise as any re-encode. The
parity numbers are kept as a record; the check no longer stops the run.

- 2026-11-27 17:05 · pilots (padded) done, all exit 0; hybrid ~3 h at 100k steps → ragged gather → [bench note](bench_notes/2026-11-27_1705_pilots_padded.md)

- 2026-11-27 17:20 · pilots (ragged) done, all exit 0; gather chosen per arm (ragged for hybrid only); main queue ~4 h → [bench note](bench_notes/2026-11-27_1720_pilots_ragged.md)

### 2026-11-27 17:20 · Main queue launched; scorer tested on pilot heads

- Main queue (11 runs, `data/runs/2026-11-27_card_granularity/queue.csv`)
  started 17:20, followed by four scoring passes (≤ 3 heads each) and the
  frozen-mean reference, in one background job.
- The scorer had not run end to end, and runs only after ~4 h of
  training, so it was tested at once on the field_attn, hybrid_attn and
  card_mean pilot heads over Lorcana and Gundam (a scratch script; 49
  score rows each, every path: table units, token states, project X).
  This overlapped the first card_mean run for a few minutes, a deliberate
  exception to the one-job rule (free RAM ~17 GB; the runs use 3-4 GB).

- 2026-11-27 21:37 · main queue done (11 runs, all exit 0) and scored; field_meanpool, field_attn, valuekey_attn, sentence_attn pass the one-seed test on both metrics, hybrid_attn falls; re-seeds (8 runs) queued per the pre-registered rule → [bench note](bench_notes/2026-11-27_2137_main_queue.md)
- 2026-11-27 23:55 · re-seeds done (8 runs, all exit 0) and scored; all four arms pass on 3-seed means, both metrics → [bench note](bench_notes/2026-11-27_2355_reseeds.md)
- 2026-11-28 00:05 · wrap-up: queue complete, Q5 Results written, status awaiting review → [bench note](bench_notes/2026-11-28_0005_wrap_up.md)

### 2026-11-28 12:20 · Attention readout (Q5 follow-up)

What: the human asked which fields the attention heads attend to (and
for an explainability entry in `experiments/TODO.md`, added). New script
`analysis/attention_readout.py` (no training, 6 min); results in
Results, "Q5 follow-up".

### 2026-11-28 12:40 · Q6 added (fields kept apart past the pool); design check

Why: the human pointed out that every trained arm collapses a card's
fields into one vector before the MLP (concatenation was only in Q4's
linear probe), and asked for three designs that keep them apart:
several attention queries, self-attention among fields, and per-class
slots with widths set by density; same notebook (the human's call,
2026-11-28). Q6 is an extension after Q5's results were seen; its
rules are written before any Q6 run.

Prototype code: `Pool.TRANSFORMER` / `Pool.SLOTS`, `FieldTransformer`,
`SlotConcat`, `set_head` in `analysis/granular_arms.py`;
`analysis/field_slots.py` (widths; `results/slot_widths.csv`, and the
share of fields in "other", `results/slot_other_share.csv`). Q5's arms
are unchanged except that a row with no units (the sentinel, never
trained on, zeroed by the scorer) now attends to its zero padding
instead of giving NaN. The scorer uses Q5's ragged path for Q5's heads
as before, the padded one for Q6's.

experiment-critic (design mode) raised four blockers; all adopted:
1. *The control did not isolate the bottleneck:* one-query attention
   (field_attn, one vector) already passes the rule against
   field_meanpool on U5 (+0.009 against a 3-seed bar of 0.006). Changed:
   the multi-query arms are judged against field_attn; slots stay
   against field_meanpool.
2. *field_xf2 pools to one 256-wide vector:* it now answers a separate
   question (H6, interaction among fields), with the 256 squeeze named.
3. *Capacity was named, not controlled:* added field_mq4_tied (one
   query repeated 4 times: field_mq4's input width and parameters, one
   view); a multi-query arm supports H5 only if it also beats it.
4. *The density test had no refuting result:* "do not help", "hurt"
   and "not tested" now written, with the falling clause.
Suggestions adopted: the PR sample-size / cardinality confound in the
dense widths, the use of U5 games' text in Q1's PRs, the tighter U5
bars (chance passes likelier), Gundam read separately, the "other"
share per game. Not re-checked: every change is the critic's own fix as
worded, so the design is treated as approved (non-interactive mode).

Incident (no data lost): `make_configs.py` rewrote every config, over
the recorded `resident_config.yaml` copies; restored from git at once.
It now writes only the runs it is given.

- 2026-11-28 12:40 · Q6 pilots (field_mq8, field_xf2, field_slots_dense) exit 0; estimates 12-36 min; Q6 queue (6 runs) launched → [bench note](bench_notes/2026-11-28_1240_q6_pilots.md)
- 2026-11-28 14:55 · Q6 main queue done, exit 0 for all 6; all six pass the one-seed test on U5 (none falls), so all six are re-run at seeds 1 and 2 (12 runs queued) → [bench note](bench_notes/2026-11-28_1455_q6_main_queue.md)
- 2026-11-28 15:20 · **Observation: field_xf2's Gundam deck AUC (0.714, seed 0) is the highest recorded in the project.** Human asked for it to be written down. Context, all from `q5/scores.csv` (TEST tier, Gundam) unless cited:
  - Earlier best: 0.635 over 117 checkpoints ([2026-11-26_transfer_metrics](../2026-11-26_transfer_metrics/NOTEBOOK.md), "frozen mean against the trained heads"); knob-sweep heads 0.52-0.61; this spike's best 3-seed means 0.660 (field_attn, sentence_attn); the frozen mean 0.575. The next-best single runs are field_mq4, field_mq8 and field_slots_dense at 0.687-0.688.
  - It is one seed, on a metric Q6 reads separately (not one of the two primary metrics), on one game. Gundam's seed spread is wide: field_attn 0.639 / 0.667 / 0.672 (SD 0.018), against 0.004 on U5. Seeds 1 and 2 are queued (14:55 bench note).
  - It comes with no pool gain (0.8671, −0.001 against field_meanpool) and falls in Hearthstone (0.541) and Dominion (0.576).
  - Same head, other Gundam panels: intruder AUC 0.694 (earlier best 0.741, transfer_metrics), completion 0.073 (frozen 0.108). It also has the lowest effective rank (24.8; field heads 31-39, frozen 125) and the lowest CKA to the frozen space (0.16), and recovers the least card information: type 0.34, cost 0.15, rarity 0.08 (frozen 0.96, 0.58, 0.67; field_meanpool 0.66, 0.47, 0.43). So it is the strongest deck-structure transfer so far, and also the strongest trade of card fields for deck structure. That's the same trade-off the knob sweeps found and the human flagged after the attention readout (TODO, "Mixed diet on the resident trainer").
  - What would make it a finding: the 3-seed mean staying clearly above field_meanpool's Gundam 0.630 and the other Q6 arms, and the gain holding on a second clean unseen game. The only clean game is Gundam. One Piece and Lorcana are in the whitening fit and teacher build, and Gwent is reserved for the final check.
- 2026-11-28 19:30 · Q6 re-seeds done, exit 0 for all 12; every arm's 3-seed mean passes U5, four pass both primary metrics → [bench note](bench_notes/2026-11-28_1930_q6_reseeds.md)
- 2026-11-28 19:45 · **Correction to the 15:20 entry** (PI). Its Gundam panel numbers other than deck AUC came from a pivot that averaged unlike scalars: intruder AUC with top-1, completion recall@10 with MRR, and full with few-shot retention probes. Seed-0 values for field_xf2, from `q5/scores.csv`, one scalar each:
  - intruder AUC 0.863, not 0.694. That's above the earlier 117-checkpoint best of 0.741, not below it.
  - completion recall@10 0.096, not 0.073 (frozen 0.144).
  - full-probe retention: type 0.575, cost 0.305, rarity 0.138, not 0.34, 0.15 and 0.08. The frozen mean scores 0.987, 0.767 and 0.981; field_meanpool 0.921, 0.608 and 0.718.

  Effective rank (24.8) and CKA (0.16) were right. The 3-seed outcome: field_xf2's Gundam deck AUC is 0.691 ± 0.023 (seeds 0.714 / 0.691 / 0.669), below field_slots_dense's 0.702 ± 0.015. So the 15:20 condition "above the other Q6 arms" is not met. The same averaging error is in what I told the human at 15:20, and I'll correct it there too. 3-seed secondary values now come from `analysis/q6_secondary.py` → `results/q6_secondary.csv`, one named scalar per row.
- 2026-11-28 20:00 · **Experiment 4 (hybrid units under the Q6 pools): its condition is met, but I recommend not running it as specified** (PI; the human's call). Method said "only if Q6 finds a design that beats the single pool", and field_mq8 and both slot arms do. Two problems found while planning it:
  - **For slots it's nearly the same arm.** A hybrid card's long-field tokens are the same text the field unit encodes. The field vector is the mean of those whitened token states, CLS and SEP excluded (`granular_units.py`, `pooled`). The hybrid stores the same states plus CLS and SEP. A slot's class mean over a long field's tokens is therefore that field's vector, nudged by two tokens. hybrid_slots would test CLS and SEP, not finer units.
  - **For mq8 it's costly, with a weak prior.** The multi-query and slot pools have no ragged path, and the padded hybrid pilot projected about 3 h per run (17:05 bench note). That's about 18 h for three seeds of one arm, or new ragged code first. Q4 found nothing from finer text, Q5's hybrid fell on both metrics, and sentence units were level with fields.

  If a hybrid test is wanted, the informative version is hybrid_mq8 against field_mq8, after a ragged multi-query path (a segment softmax per query). Not queued. Q6 is done; status back to awaiting review.
- 2026-11-28 20:00 · Q6 wrap-up: 18 runs and 3 pilots, all exit 0, no incidents → [bench note](bench_notes/2026-11-28_2000_q6_wrap_up.md)
- 2026-11-29 · **Correction** (PI): the Q6 Results, `q6_secondary.py` and the [19:30 bench note](bench_notes/2026-11-28_1930_q6_reseeds.md) called Gundam, Hearthstone and Flesh and Blood "the U5 games outside the whitening fit and the teacher build". Method (Scoring) says every U5 game except Gundam is in both. Gundam is the only clean game. The three-game mean is relabelled "U5 less One Piece and Lorcana" (post hoc, descriptive), and the claims about "the clean three" now read as claims about that subset. What I told the human about "three clean unseen games" on 2026-11-28 carries the same error. The numbers don't change.
- 2026-11-29 · Q6 follow-up added at the human's request (shuffled slot classes; Method, Q6, last bullet). The human approved it directly, so no critic pass. Smoke test passes for field_slots_shuffled and field_slots_flat. 3 runs queued.
- 2026-11-29 17:50 · **Q7 added (the field-set encoder's shape); design check (experiment-critic, design mode) and changes.** The human asked for it after a discussion of self-attention (SA) and query pooling (PMA): "SA alone, PMA alone, SA then PMA, PMA then SA". "SA alone" needs a readout, so it is SA + mean at width 768. "PMA alone" is field_mq8, already run. Launch is held for the human's signal. The critic raised 3 blockers and 6 smaller issues; all are adopted:
  1. *Cost likely 3-5× too low, with no fallback set.* The cost line now scales from field_xf2's measured block time: 1.5-4 h per SA run. Seed 0 of every arm runs first, with Q6's re-seed rule replacing "3 seeds from the start". A fallback is set before the pilots: 1 block, then ask.
  2. *The default could flip on a pool pass that the notebook calls capacity, and there was no capacity control.* Added field_saself_mq8: the same blocks with self-only attention, so the same parameters without message passing. H7a needs field_sa_mq8 to beat it too. The default now moves only on a U5 pass with the pool not falling.
  3. *The width comparison's threshold differed between notebook and code.* The notebook now says field_meanpool's SD, matching `summarise_q7.py`.
  4. *H7b's MLP width.* Now listed as a confound.
  5. *The added LayerNorm.* Now listed as a confound.
  6. *"Every MLP fresh" was untrue for field_sa_mean.* Corrected.
  7. *No verdict when an arm passes one metric and falls on the other.* Added "trade-off".
  8. *No stated reason for leaving slots out.* The human's decision of 2026-11-29 is now stated.
  9. *One-field cards skewed the query diagnostics.* They are excluded now.

  Not re-checked by the critic after the changes.
- 2026-11-29 18:05 · Shuffled-slot follow-up done, exit 0 for all 3: slot alignment carries the whole U5 gain (flat − shuffled +0.047, 7.9 thresholds); separation alone gives the pool gain → [bench note](bench_notes/2026-11-29_1805_shuffled_slots.md)
- 2026-11-29 18:05 · Q7 checks before launch (PI):
  - `smoke_units.py` passes for field_sa_mean, field_sa_mq8, field_saself_mq8, field_mq8_sa, field_mq8 and field_xf2;
  - Q6 parameter counts and pool widths are unchanged;
  - the self-only control is isolated: replacing one field leaves every other field's block output unchanged (max change 0.0). Full SA mixes (1.5).
  - `encoder_diagnostics.py`, run on the existing field_mq8 and field_xf2 heads (`results/q7_diagnostics.csv`, overwritten at the Q7 run):
    - field_mq8: query overlap 0.49, effective fraction 0.51, view cosine 0.76;
    - field_xf2: a card's field cosine goes from 0.16 after the 256 projection to 0.42 after its blocks (input 0.44). That's descriptive evidence of smoothing in field_xf2.

  Pilots and the queue wait for the human's signal.
- 2026-11-30 08:05 · [Q7 pilots; the cost fallback applied](bench_notes/2026-11-30_0805_q7_pilots.md). The human gave the launch signal ("Ok, go for the last experiment"). At 2 blocks field_sa_mq8 projects 2.63 h a run (trigger 2.5 h), and seed 0 plus every re-seed ~28 h (trigger ~20 h). As pre-registered, **every Q7 SA arm drops to 1 block** (width 768, 8 heads). 1-block pilot: 1.43 h a run; seed 0 ~5.7 h, worst case ~17 h. Head parameters now 8.80M (1.48× field_mq8 for field_sa_mean at 6.04M, 2.16× for the others). This weakens the oversmoothing reading (1 block), and field_sa_mean against field_xf2 now differs in depth too. Queued seed 0: field_sa_mq8, field_saself_mq8, field_sa_mean, field_mq8_sa.
- 2026-11-30 13:50 · [Q7 seed 0 done; scoring and diagnostics](bench_notes/2026-11-30_1350_q7_seed0.md). No arm passes or falls at one seed (largest: field_sa_mq8 U5 +0.0152, 0.96 thresholds), so under the rule none is re-seeded and the default stays PMA-8. The 1-block SA spreads a card's fields apart (cosine 0.44 → 0.30-0.34) rather than smoothing them. Q7 Results written; `summarise_q7.py` now also draws `results/q7_arms.png`. Status: awaiting review.
- 2026-11-30 14:30 · **Q7 reinterpreted with the human; the architecture decision is deferred.** The human questioned the Results' framing ("some of these results look good to me"). The Results apply the rule against field_mq8, and under it nothing moves at one seed. Read against the hand slots instead (the reference ceiling, Q6), several arms come close **without any key mapping**. Descriptive, seed 0, gaps to field_mq8 (3-seed mean):

  | arm | pool | U5 | Gundam (clean) | share of the mq8 → slots_dense U5 gap |
  |---|---|---|---|---|
  | PMA alone (field_mq8, 3 seeds) | 0.879 | 0.655 | 0.684 | 0% |
  | SA alone (field_sa_mean) | +0.001 | +0.011 | 0.702 | ~60% |
  | SA then PMA (field_sa_mq8) | −0.007 | +0.015 | 0.692 | ~80% |
  | PMA then SA (field_mq8_sa) | −0.006 | −0.002 | 0.675 | none |
  | per-field block then PMA (field_saself_mq8) | +0.002 | +0.012 | 0.706 | ~65% |
  | hand slots (field_slots_dense, 3 seeds; reference) | −0.003 | +0.019 | 0.702 | 100% |

  - **SA alone** is level with PMA on the pool and matches the hand slots on Gundam, with the fewest SA parameters (1.48×). At width 768 and 1 block it spreads fields apart rather than smoothing them, unlike field_xf2.
  - **SA then PMA** has the highest U5 and gives up a little pool. The self-only control matches it, so message passing between fields isn't shown to be the source.
  - **The self-only control** is the best all-rounder at seed 0. It is a fifth shape, not one of the four asked: a per-field residual block (Deep Sets' φ) before PMA. The reading: **transforming each field before pooling helps; mixing between fields hasn't shown its value yet.**
  - **PMA then SA** gives nothing on any metric.
  - **Retention:** the losses on type and rarity are a known effect of deck-only training. The human plans resident metric dojos and a mixed diet in the coming sprint, which reward retention. So the flag argues for re-ranking under that diet, not for ruling arms out.
  - **Caveats, kept:** one seed. field_xf2's seed-0 Gundam 0.714 became 0.691 over 3 seeds, and Gundam's seed SD is 0.012-0.023. The U5 gains sit on One Piece and Lorcana, which aren't clean; on Gundam, Hearthstone and Flesh and Blood together all arms are level.

  **Human's decision:** "We can't 100% decide a model architecture now, largely because there are too many todo features in the development pipeline that I want to get in." **Retest** all these shapes in about a week, once some of the sure wins are in (`experiments/TODO.md`, "Retest the field-set encoder's shape"). Meanwhile the pluggable encoder in `plans/per_field_x.md` covers PMA alone (default for now: 3 seeds, about 8× cheaper per step), SA then a readout (mean or PMA), and a per-field MLP option. PMA then SA is dropped.

## Results

### Q1 · Field density

`results/field_density.csv`, `results/field_density_correlations.csv`,
`results/field_density.png`. PR = participation ratio of a key's sampled
distinct field vectors (frozen whitened mean; at most n − 1).

- **58 keys** have ≥ 200 distinct values, from 5 to 536 characters of
  mean value length. PR at 200 samples runs from 7.3 (MTG `legalities`)
  to 49.9 (MTG `oracle_text`): **largest / smallest = 6.8** (bar 3).
- Spearman ρ of PR with mean value length = **0.678** (bar 0.6;
  p < 0.001). But the number of distinct values predicts PR as well
  (ρ 0.679), and so does the SD of value length (0.682): length,
  spread and cardinality move together, and this design cannot say
  which one drives PR.
- Secondary, 112 keys with ≥ 20 distinct values at 20 samples (this
  includes short keys such as Pokémon `hp`, MTG `power`, `colors`): ρ
  0.617 with length, 0.691 with the number of distinct values; ratio
  7.1. Short numeric and categorical keys sit at PR 2.7-4.6 of a possible
  19 (Pokémon `hp` 2.7, MTG `colors` 3.9, MTG `power` 4.6).
- Without CLS and SEP in the mean: ρ 0.608 (200 samples), PR nearly
  unchanged key by key; the specials are not what makes short fields
  low-dimensional.
- **Exceptions that matter for a length rule:** Hearthstone `text` is
  short (63 characters) but among the densest (PR 48.4, rules text
  only); MTG `legalities` is long (145 characters) and the least dense
  (PR 7.3: lists from a small vocabulary of format names); MTG `set`
  (5 characters) is at PR 10.1 but needs 55 components for 90% of its
  variance, a long tail.
- **Scale:** whole-card vectors have PR 35-64 per game (200 samples),
  the same range as the rules-text fields alone (40-50): the whole-card
  mean is about as varied as its rules text.

### Q2 · Short-field resolution

`results/short_field_resolution.csv`. Cosines between distinct values of
one key; "adjacent" = values one step apart (1; 10 for Pokémon `hp`;
1,000 for One Piece `power`). Random pairs of distinct field texts:
0.225 raw, 0.003 background-centred.

| key | background-centred, `"key":v` | background-centred, value only | per-key-centred, `"key":v` | ρ(gap, cos), `"key":v` |
|---|---|---|---|---|
| MTG cmc | 0.95 | 0.86 | 0.36 | −0.70 |
| Hearthstone cost | 0.94 | 0.85 | 0.38 | −0.64 |
| Hearthstone health | 0.95 | 0.86 | 0.44 | −0.65 |
| Lorcana cost | 0.95 | 0.86 | 0.24 | −0.86 |
| FaB defense | 0.91 | 0.89 | 0.44 | −0.49 |
| MTG power (strings) | 0.77 | 0.72 | 0.25 | 0.02 |
| Pokémon hp (strings, step 10) | 0.74 | 0.89 | −0.08 | −0.09 |
| One Piece power (step 1,000) | 0.83 | 0.70 | 0.04 | −0.42 |

(With CLS and SEP in the mean; without them every number moves by
≤ 0.01. The step is the commonest gap between consecutive values; a
first cut keyed it on the maximum, which MTG's Gleemax (cmc 1,000,000)
broke for cmc; re-run, Log.)

- Against the corpus background, adjacent values of a short key are
  nearly the same vector (0.91-0.95 for small integers with the key in
  the text). Writing the value alone separates them somewhat (0.85-0.89).
- **Centring each key on its own mean separates them far more**
  (0.24-0.44 for small integers): the values do differ, along
  directions that are small next to the key's shared direction.
- Small integers carry a rough number line (ρ −0.49 to −0.86);
  multi-digit and string-valued numbers do not (Pokémon `hp`, MTG
  `power`: ρ near 0).
- Categorical keys (mean pairwise, background-centred, `"key":v`):
  Lorcana `ink` 0.46, Pokémon `types` 0.55, Hearthstone `cardClass`
  0.62, MTG `rarity` 0.71, MTG `colors` 0.74.

### Q3 · Key alignment across games

`results/key_classes.csv` (pre-registration, 234 keys),
`results/key_alignment_summary.csv` (corrected set (c)),
`results/key_alignment_summary_literal_rule.csv` (first run),
`results/key_alignment.csv` (per key: the 5 nearest).

Top-5 hit rate, all classes (keys in a class with a member in the
candidate set):

| candidates | keys | encoder, humanised | encoder, as written | trigram | chance |
|---|---|---|---|---|---|
| (a) all other-game keys | 173 | 0.844 | 0.850 | 0.896 | 0.322 |
| (b) different name | 127 | 0.465 | 0.598 | 0.811 | 0.269 |
| (c) no shared spelling (corrected) | 104 | **0.13** | 0.30 | 0.10 | 0.17 |
| (c) as first written | 117 | 0.282 | 0.402 | 0.248 | 0.179 |

- On the judged set the humanised encoder is **below chance** (0.13
  against 0.17). As written (with JSON quotes) it reaches 0.30, carried
  by the text class (0.67: `"oracle_text"`, `"description"`,
  `"textbox"` find each other) and level/rank (4 keys). Cost keys never
  find a differently spelt cost key (`cmc` against `play_cost`: 0 of
  23), nor do tribe keys (0 of 8).
- Where names share spelling, the trigram baseline beats the encoder
  ((b): 0.81 against 0.47-0.60): the encoder adds nothing over
  string overlap there.


### Q4 · Linear information by granularity (probe C)

`results/probe_by_granularity_summary.csv`, `results/probe_by_granularity.csv`,
`results/probe_by_granularity.png`; raw scores
`data/runs/2026-11-27_card_granularity/q4/scores.csv`. Ridge from X to the
TRAIN teacher, predictions out of sample for every card, scored on the
TEST decks (512 per game); 0.5 = chance. Held-out-anchor deck AUC (anchors
are TEST-tier cards), macro over the 14 teacher games:

| arm | width | held-out-anchor AUC | − card_mean | games above card_mean | deck AUC (all) | completion | R² (covered rows, out of fold) |
|---|---|---|---|---|---|---|---|
| card_mean (today's X) | 768 | 0.8005 | 0 | - | 0.804 | 0.151 | 0.165 |
| card_mmm (mean ⊕ max ⊕ min) | 2,304 | 0.8014 | +0.001 | 7 | 0.801 | 0.147 | 0.175 |
| field_tokmean | 768 | 0.8149 | +0.014 | 10 | 0.812 | 0.157 | 0.165 |
| field_mean | 768 | 0.8357 | +0.035 | 12 | 0.837 | 0.169 | 0.201 |
| value_concat | 768 × keys | 0.8393 | +0.039 | 12 | 0.846 | 0.178 | 0.254 |
| field_concat | 768 × keys (mean 10,862) | **0.8452** | **+0.045** | **14** | 0.851 | 0.179 | 0.256 |

- field_concat against card_mmm (the wider whole-card control): +0.044.
- Without Dominion (whose deck metric the parent calls suspect; it
  swings 0.45-0.67 across arms): card_mean 0.827, field_mean 0.849,
  field_concat 0.864, value_concat 0.864.
- Per game (`probe_by_granularity.csv`): field_concat gains most in
  Lorcana (+0.095), Star Wars Unlimited (+0.075), Battle Spirits Saga
  (+0.065), One Piece (+0.039) and Hearthstone (+0.034), and nothing in
  the two largest rules-text games, MTG (0.853 → 0.854) and Yu-Gi-Oh
  (0.755 → 0.757). Pokémon gains with values alone (0.854 → 0.894).
- Reading the equal-width arms: field_tokmean weights tokens as card_mean
  does but encodes each field without the others, and is **+0.014
  above** it, so losing the context between fields costs nothing a
  linear map can see. Giving each field equal weight (field_mean) adds a
  further +0.021, and keeping fields apart (concatenation) a further
  +0.010.

### Q5 · Trained heads by granularity

`results/q5_arms.csv` (every head), `results/q5_tests.csv` (the
pre-registered tests), `results/q5_per_game.csv`, `results/q5_arms.png`;
raw scores `data/runs/2026-11-27_card_granularity/q5/scores.csv`; runs in
the [main queue](bench_notes/2026-11-27_2137_main_queue.md) and
[re-seed](bench_notes/2026-11-27_2355_reseeds.md) bench notes. Pool =
held-out-anchor deck AUC, macro over the 9 pool games other than
Dominion; U5 = deck AUC (all view), macro over 5 unseen games; 0.5 =
chance. SD = the larger of the control's 3-seed SD and the 0.00354 floor:
pool 0.00354 (control SD 0.0035), U5 0.0116. Thresholds: one seed 0.0082
pool / 0.0268 U5; 3-seed mean 0.0058 / 0.0190.

| arm | seeds | pool | − control | U5 deck | − control | Gundam deck | U5 completion | pre-registered test |
|---|---|---|---|---|---|---|---|---|
| card_mean (control) | 3 | 0.8547 ± 0.0035 | 0 | 0.578 ± 0.012 | 0 | 0.558 ± 0.012 | 0.021 | - |
| field_tokmeanpool | 1 | 0.8545 | −0.000 | 0.594 | +0.016 | 0.613 | 0.033 | no pass |
| field_meanpool | 3 | 0.8681 ± 0.0003 | +0.013 | 0.624 ± 0.004 | +0.046 | 0.630 ± 0.009 | 0.050 | **passes, both (3-seed)** |
| field_attn | 3 | 0.8697 ± 0.0019 | +0.015 | 0.633 ± 0.004 | +0.055 | 0.660 ± 0.018 | 0.047 | **passes, both (3-seed)** |
| valuekey_attn | 3 | **0.8760** ± 0.0016 | **+0.021** | **0.638** ± 0.003 | **+0.060** | 0.594 ± 0.006 | 0.050 | **passes, both (3-seed)** |
| sentence_attn | 3 | 0.8719 ± 0.0054 | +0.017 | 0.633 ± 0.008 | +0.055 | 0.660 ± 0.018 | 0.048 | **passes, both (3-seed)** |
| hybrid_attn | 1 | 0.8051 | −0.050 | 0.550 | −0.028 | 0.549 | 0.019 | **falls, both** |
| token8_card_mean (8-game control) | 1 | 0.8305 (7 games) | | 0.607 | | 0.586 | 0.038 | - |
| token8_attn | 1 | 0.8345 (7 games) | +0.004 | 0.603 | −0.004 | 0.589 | 0.048 | no pass |
| frozen mean (no head) | - | - | | 0.641 | | 0.575 | 0.123 | reference |

(± = SD over seeds. Gaps for 3-seed arms are of the 3-seed mean; the
3-seed means pass by 2.3-3.7 thresholds; every single seed of the four
arms also passes on its own.)

- **The pre-registered "supported" rule is met for fields, value+key and
  sentences:** each of these re-seeded arms beats the whole-card control
  on both primary metrics. It is not met for whole-card tokens
  (token8_attn, within noise of its own control) and the hybrid falls
  below the control on both.
- **Ladder of the field arms** (as Q4's equal-width arms read it):
  fields encoded apart but token-weighted (field_tokmeanpool) = the
  control on the pool; equal weight per field (field_meanpool) is where
  the gain appears (+0.013 pool, +0.046 U5); attention over fields adds
  +0.002 pool, +0.009 U5, under one 3-seed threshold (0.0058 / 0.0190;
  not a pre-registered comparison). Prediction (a), "the gain grows from
  field_meanpool to field_attn", is not shown at this resolution.
- **Prediction (b) is not borne out:** sentence_attn is level with
  field_attn on the pool (+0.002) and on U5 (+0.000), and per game the
  rules-text games do not move (held-out anchor, sentence − field_attn,
  3-seed means: MTG +0.001, Yu-Gi-Oh −0.005, Pokémon −0.000, Digimon
  +0.003). The hybrid, the finest unit for long fields, is the worst arm.
- **Where the gains are** (held-out anchor, 3-seed means minus the
  control's, `q5_per_game.csv`): One Piece +0.11 to +0.16, Gundam +0.04
  to +0.10, Battle Spirits Saga +0.04, Lorcana +0.02 to +0.08, Digimon
  +0.02 to +0.03; nothing in MTG (≤ +0.009), Pokémon (≤ +0.004) or
  Yu-Gi-Oh (−0.015 to +0.004), whose controls are already 0.83-0.95. The
  same games gain and do not gain as in Q4's probe.
- **valuekey_attn** (value and key as separate vectors, summed) is the
  highest arm on both primary metrics, +0.006 to +0.008 above field_attn
  and field_meanpool on the pool, which is beyond the 3-seed threshold
  (exploratory: arms against arms were not pre-registered). On Gundam,
  the one clean unseen game, it is the *lowest* of the four (0.594
  against 0.660 for field_attn and sentence_attn); its U5 lead comes from
  One Piece (+0.156) and Lorcana (+0.081), games that are in the
  whitening fit and the teacher build (the leak note in Method).
- **The frozen mean, with no head, is level with the best U5 arm**
  (0.641 deck AUC; completion 0.123 against ≤ 0.050 for every trained
  head), as in `transfer_levers`: training the head on the pool costs
  transfer to unseen games, and the field heads lose less of it than the
  card head does. On Gundam the order is reversed: frozen 0.575, card
  head 0.558, field and sentence heads 0.63-0.66.
- **Cost of the units** (train seconds, 100k steps; peak VRAM allocated):
  card 355-402 s, 1.64 GiB; field mean 415 s, 1.96 GiB; field / value+key
  attention 657-677 s, 1.98 GiB; sentences 741-743 s, 2.12 GiB; hybrid
  3,466 s, 10.2 GiB; whole-card tokens (8 games) 4,309 s, 9.5 GiB. Units
  per card, per game (`arm.json`): fields 4.0-14.3 mean (max 20), in a
  shared, deduplicated table of 164k rows (0.23 GiB fp16) for the 10-game
  pool; hybrid 10-108 mean (84-95 in MTG, Yu-Gi-Oh, Pokémon, Digimon; max
  393) over 5.0M rows (7.2 GiB).

### Q5 follow-up · What the attention heads attend to

`analysis/attention_readout.py`; `results/attention_by_key.csv`,
`results/attention_spread.csv`, `results/attention_seed_agreement.csv`,
`results/attention_top_keys.png`. Each trained attention head's softmax
weights over a card's units, on every card of the 15 pool and U5 games.
Relative weight = a key's share over its equal share (1 = what
field_meanpool gives it). Descriptive, not pre-registered.

- **Stable:** Spearman ρ 0.97-0.98 between the seeds of each arm (183
  game-key pairs on ≥ 10% of a game's cards).
- **Broad:** the effective number of units, exp(entropy), is 0.64-0.80
  of a card's fields for field_attn (0.56-0.80 valuekey_attn): no head
  picks out one field.
- **By key class** (field_attn, median over games; pool and U5 games in
  the same order): text 2.9×, set 1.7×, colour 1.2×, tribe 1.1×, name
  0.9×, type 0.8×, other 0.6×, rarity 0.4×, attack 0.3×, health 0.3×,
  cost 0.25×, level 0.2×. valuekey_attn is more extreme (set 2.4×,
  colour 1.5×, cost 0.10×).
- **Against token weighting** (field_tokmeanpool's shares, 2,000 sampled
  cards per game): share under attention / tokens / equal weight

  | field | attention | tokens | equal |
  |---|---|---|---|
  | MTG oracle_text | 0.19 | 0.25 | 0.08 |
  | MTG legalities | 0.22 | 0.24 | 0.08 |
  | MTG set | 0.16 | 0.04 | 0.08 |
  | MTG cmc | 0.012 | 0.038 | 0.082 |
  | Yu-Gi-Oh text | 0.53 | 0.61 | 0.17 |
  | One Piece text | 0.32 | 0.40 | 0.10 |
  | One Piece color | 0.13 | 0.06 | 0.10 |
  | One Piece cost | 0.020 | 0.049 | 0.099 |
  | Gundam text | 0.29 | 0.33 | 0.09 |
  | Gundam color | 0.13 | 0.06 | 0.09 |
  | Hearthstone set | 0.26 | 0.12 | 0.11 |

  Attention gives rules text about its token share, gives numeric
  fields less than either weighting, and gives set and colour more
  than either.
- Reading, for the Conclusions to weigh: field_tokmeanpool (token
  weights) = the control, while field_meanpool and field_attn (very
  different weights on text and numbers) score alike. What the two
  better heads share against token weighting is more weight on set and
  colour; so the Q5 gain may come from categorical deck-identity fields
  (set, colour, tribe), not from short fields as such (numbers get
  little weight). Set and MTG's legalities are release and format
  metadata, a real deck signal that does not carry across games.
  Attention weight is not importance (Jain & Wallace, arXiv:1902.10186),
  and a weight multiplies vectors of differing norm; occlusion would
  test it (`experiments/TODO.md`, explainability).

### Q6 · Fields kept apart past the pool

`results/q6_arms.csv`, `results/q6_tests.csv` (the pre-registered tests),
`results/q6_secondary.csv` (per U5 game, Gundam's other panels, field
retention; `analysis/q6_secondary.py`, descriptive), `results/q6_arms.png`;
raw scores `data/runs/2026-11-27_card_granularity/q5/scores.csv`; runs in the
[main queue](bench_notes/2026-11-28_1455_q6_main_queue.md) and
[re-seed](bench_notes/2026-11-28_1930_q6_reseeds.md) bench notes. Metrics as
in Q5. 3-seed thresholds: pool 0.0058; U5 0.0066 against field_attn, 0.0059
against field_meanpool.

| arm (3 seeds each) | control | pool | − control | U5 deck | − control | Gundam deck | U5 less OP, Lorcana | pre-registered test |
|---|---|---|---|---|---|---|---|---|
| field_attn (Q5) | - | 0.8697 ± 0.0019 | | 0.633 ± 0.004 | | 0.660 ± 0.018 | 0.608 | - |
| field_mq4 | field_attn | 0.8765 ± 0.0014 | +0.007 | 0.643 ± 0.008 | +0.010 | 0.669 ± 0.017 | 0.604 | passes both; level with tied control |
| field_mq8 | field_attn | 0.8792 ± 0.0012 | +0.009 | 0.655 ± 0.007 | +0.022 | 0.684 ± 0.012 | 0.621 | **passes both; above tied control on both** |
| field_mq4_tied (capacity control) | field_attn | 0.8723 ± 0.0027 | +0.003 | 0.646 ± 0.008 | +0.014 | 0.651 ± 0.017 | 0.615 | passes U5 |
| field_meanpool (Q5) | - | 0.8681 ± 0.0003 | | 0.624 ± 0.004 | | 0.630 ± 0.009 | 0.593 | - |
| field_slots_dense | field_meanpool | 0.8765 ± 0.0006 | +0.008 | **0.674** ± 0.004 | **+0.051** | **0.702** ± 0.015 | **0.637** | **passes both** |
| field_slots_flat | field_meanpool | **0.8775** ± 0.0022 | +0.009 | 0.669 ± 0.005 | +0.045 | 0.668 ± 0.008 | 0.630 | **passes both** |
| field_xf2 (H6) | field_meanpool | 0.8699 ± 0.0029 | +0.002 | 0.645 ± 0.005 | +0.021 | 0.691 ± 0.023 | 0.599 | passes U5 |
| frozen mean (no head) | - | - | | 0.641 | | 0.575 | 0.628 | reference |

(U5 less OP, Lorcana = mean deck AUC over Gundam, Hearthstone and Flesh and
Blood; post hoc and descriptive. Only Gundam is clean: Hearthstone and Flesh
and Blood are in the whitening fit and the teacher build too (Method,
Scoring). The column drops the two games where the field arms gain most.
Corrected 2026-11-29, Log. No arm falls on either metric.)

- **H5, multi-query: supported for field_mq8, not for field_mq4.** field_mq8
  passes both metrics against field_attn and its 3-seed mean is above the
  tied control's on both (pool +0.0069, 1.19 thresholds; U5 +0.0084, 1.27).
  field_mq4's gain over field_attn is matched by the tied control (pool
  +0.0042, 0.72; U5 −0.0035), so under the rule it reads as capacity.
  Prediction (a) holds for mq8 only; (c) mq8 ≥ mq4 holds (+0.003 pool, +0.012
  U5).
- **The capacity control is not a pure capacity control.** Repeating one
  vector 4 times into a linear layer computes (W₁ + W₂ + W₃ + W₄)x, the same
  function class as field_attn's 768-wide layer, with the same initial output
  variance. It does change optimisation: Adam steps each Wᵢ, so the summed
  first layer moves about 4× as far per step. The tied arm's U5 gain over
  field_attn (+0.014, 2.09 thresholds) is therefore an effect of how the
  first layer is parametrised and trained (the fresh-MLP confound in
  Method), not of extra views or extra function capacity. This is a reading
  of the setup, not a test. A learning-rate sweep of field_attn's first
  layer would test it.
- **H5, slots: supported, and it is the largest effect in the experiment.**
  Both slot arms pass both metrics (U5 +0.045 and +0.051, 7.7 and 8.6
  thresholds). Prediction (b) leaned either way. The slot arms gain in every
  U5 game, Gundam included, and no pool game with a large "other"
  share falls. Pokémon (34% in "other") gets 0.949 against field_meanpool's
  0.945, held-out anchor.
- **Density widths do not help** (the pre-registered outcome): dense −
  flat is −0.0011 on the pool (−0.19 thresholds) and +0.0055 on U5 (0.94).
  Prediction (d) is not borne out. Dense is ahead on Gundam (0.702 against
  0.668) and on Gundam completion (0.125 against 0.102); neither is a
  primary metric.
- **H6, interaction among fields: supported on U5 only** (+0.021, 3.63
  thresholds; pool +0.002). The U5 gain is mostly One Piece (0.849 against
  0.758 all view), which is in the whitening fit and teacher build. Without One
  Piece and Lorcana it is +0.006 over field_meanpool and below the frozen mean
  (Hearthstone 0.560 and Flesh and Blood 0.545, the lowest of any Q6 arm).
  On Gundam it is 0.691 ± 0.023, with the widest seed spread of any arm.
  Prediction (e) was uncertain. Q4's "context worth nothing linearly" is not
  contradicted on the pool.
- **Unseen-game transfer against the frozen mean.** In Q5 no trained head
  beat the frozen mean on U5 (0.641). In Q6, field_mq8 and both slot arms
  do: 0.655, 0.669 and 0.674. Without One Piece and Lorcana, only the slot arms are
  at or above it (0.630 and 0.637 against 0.628). Per game the frozen mean
  still leads in Hearthstone (0.657) and Flesh and Blood (0.653); the slot
  arms lead it on Gundam by +0.09 to +0.13.
- **Gundam's other panels** (3-seed means, `q6_secondary.csv`):
  - intruder AUC: field_slots_dense 0.843, field_xf2 0.829, field_mq8 0.813,
    against field_meanpool 0.730 and the frozen mean 0.689. The 117-checkpoint
    best in transfer_metrics was 0.741.
  - completion recall@10: field_slots_dense 0.125, the closest any trained
    head comes to the frozen mean's 0.144 (field_meanpool 0.074).
- **Card information kept** (full-probe retention, mean over the TEST games
  with the key): the slot arms keep the most of any trained head.
  - cost: 0.64 and 0.68, against field_meanpool 0.48, field_attn 0.20,
    field_xf2 0.24 and the frozen mean 0.57;
  - type: 0.90 and 0.92 (frozen 0.96);
  - rarity: 0.59 and 0.63 (frozen 0.97, field_meanpool 0.74).

  The attention and transformer heads lose the most, consistent with the
  attention readout (cost weighted at 0.25×). field_xf2 has the lowest
  effective rank on Gundam (25.3; the others 33-40) and the lowest CKA to the
  frozen space (0.15).
- **Where the slot arms lose:** Dominion (not in the pool macro) falls from
  field_meanpool's 0.747 to 0.612 (dense) and 0.663 (flat), held-out anchor.
  field_xf2 falls to 0.624. Dominion has no "other" fields, so the class
  rules do not explain it. Not examined further.
- **Confounds still open:**
  - parameter counts (slots +0.74M, mq8 +2.76M, xf2 +0.99M net);
  - every Q6 MLP is built fresh at its input width (see the tied-control
    reading above);
  - the dense widths used TEST games' card text once (Method).
- **Cost:** training 563-760 s per run (field_xf2 2,147-2,152 s), peak VRAM
  allocated 1.98-2.49 GiB, scoring about 6 min a head. The 18 runs took
  4 h 42 min of training and 1 h 54 min of scoring.
- **Follow-up: shuffled slot classes** (2026-11-29, pre-registered in
  Method, Q6, last bullet;
  [bench note](bench_notes/2026-11-29_1805_shuffled_slots.md)).
  field_slots_shuffled keeps the slot layout and each game's grouping of
  its fields, but relabels each game's classes by its own random
  permutation, so slots no longer mean the same class across games.
  3-seed means: pool 0.8759 ± 0.0021, U5 0.6222 ± 0.0024, Gundam 0.608 ±
  0.016.
  - **Alignment matters: supported.** field_slots_flat − shuffled on U5 is
    +0.047 (7.9 thresholds). On the pool it is +0.002 (0.29).
  - **Separation alone helps: on the pool only.** Shuffled − field_meanpool
    is +0.0078 on the pool (1.34 thresholds) and −0.001 on U5 (−0.23).
  - Reading, for the Conclusions to weigh: keeping a card's fields in
    separate places gives the gain on unseen cards of the training games,
    whatever the slots mean. The **cross-game alignment of what the slots
    mean gives all of the unseen-game gain**: without it, U5 is back at
    field_meanpool's level and below the frozen mean, and Gundam falls
    below field_meanpool. This is the prediction written before the run.
  - That's the mechanism a learned key router has to reproduce (TODO:
    learned key alignment). It also explains why field_mq8, with learned
    queries shared across games but no cross-game alignment, took only
    part of the U5 gain.
  - Retention is not what's lost: the shuffled heads keep cost, type and
    rarity as well as flat or better (rarity 0.89 against 0.63; frozen
    0.97).

### Q7 · The field-set encoder's shape (seed 0; 1 self-attention block)

`results/q7_arms.csv`, `results/q7_tests.csv` (the pre-registered screen),
`results/q7_secondary.csv` (per U5 game, Gundam's panels, retention),
`results/q7_diagnostics.csv`, `results/q7_arms.png`; raw scores
`data/runs/2026-11-27_card_granularity/q5/scores.csv`; runs in the
[pilots](bench_notes/2026-11-30_0805_q7_pilots.md) and
[seed 0](bench_notes/2026-11-30_1350_q7_seed0.md) bench notes.

**Deviation:** the pre-registered cost fallback fired at the pilots, so every
SA arm has **1 block** (width 768, 8 heads), not 2 (Log, 2026-11-30 08:05).
Head parameters: 8.80M (2.16× field_mq8) for sa_mq8, saself_mq8 and mq8_sa;
6.04M (1.48×) for sa_mean.

| arm (seed 0) | pool | − field_mq8 | U5 deck | − field_mq8 | Gundam deck | U5 less OP, Lorcana | screen (one seed) |
|---|---|---|---|---|---|---|---|
| field_mq8 (Q6, 3 seeds; reference) | 0.8792 ± 0.0012 | | 0.655 ± 0.007 | | 0.684 ± 0.012 | 0.621 | - |
| field_sa_mq8 (SA → PMA-8) | 0.8722 | −0.0070 | 0.670 | +0.0152 | 0.692 | 0.619 | neither |
| field_saself_mq8 (self-only control) | 0.8809 | +0.0018 | 0.667 | +0.0123 | 0.706 | 0.617 | neither |
| field_sa_mean (SA → mean) | 0.8804 | +0.0013 | 0.666 | +0.0114 | 0.702 | 0.622 | neither |
| field_mq8_sa (PMA-8 → SA) | 0.8730 | −0.0061 | 0.653 | −0.0021 | 0.675 | 0.618 | neither |
| field_slots_dense (Q6, 3 seeds; reference only) | 0.8765 | | 0.674 | | 0.702 | 0.637 | - |
| frozen mean (no head) | - | | 0.641 | | 0.575 | 0.628 | - |

One-seed thresholds: pool 0.0082, U5 0.0159.

- **Under the rule, every Q7 arm reads "no difference at one seed".** None
  passes or falls on either primary metric, so none is re-seeded. The
  largest gap is field_sa_mq8 on U5, +0.0152 (0.96 thresholds). H7a, H7b
  and the width comparison are 3-seed pair tests, so they're **untested**.
- **Default rule:** no arm qualifies, so the encoder default stays PMA-8
  alone (field_mq8).
- **Against the predictions:**
  - (a) H7a, uncertain: untested. At seed 0 the self-only control matches
    full SA (pool +0.009, U5 −0.003, Gundam +0.014 for self-only).
  - (b) H7b, sa_mq8 > sa_mean on U5: untested; +0.004 at seed 0.
  - (c) H7c, little or nothing: consistent. mq8_sa is level on U5 (−0.002)
    and below on the pool (−0.006, under the threshold).
  - (d) Width, sa_mean ≥ xf2 on retention: holds descriptively (cost 0.330
    vs 0.236, type 0.650 vs 0.526, rarity 0.438 vs 0.407; one seed against
    3; depth differs too).
  - (e) The control near field_mq8 on U5, perhaps above on the pool: near on
    both (+0.012, +0.002).
- **Where the U5 gaps sit** (descriptive). The three arms above field_mq8
  gain on One Piece (+0.02-0.03) and Lorcana (+0.02-0.05); sa_mean and
  saself_mq8 also on Gundam (+0.02). On Gundam, Hearthstone and Flesh and
  Blood together, all four arms are level with field_mq8 (0.617-0.622
  against 0.621). One Piece and Lorcana are not clean unseen games
  (Method, Scoring).
- **Retention flag** (more than 0.10 below field_mq8, mean over TEST games):
  sa_mq8 on type (−0.11); saself_mq8 on type (−0.15) and rarity (−0.27);
  sa_mean on type (−0.12) and rarity (−0.13). mq8_sa isn't flagged. Every
  head with a block over the fields gains cost (+0.07 to +0.11).
- **Diagnostics** (descriptive; pool / U5 means):
  - **No oversmoothing at 1 block.** One block at width 768 spreads a
    card's fields apart: mean within-card cosine 0.44 → 0.34 (sa_mq8) and
    0.30 (sa_mean). The self-only block pulls them together (→ 0.50). So
    the pre-registered oversmoothing reading doesn't apply. field_xf2's 2
    blocks at 256 raised it (0.16 after the projection → 0.44).
  - field_sa_mq8's queries specialise more than field_mq8's on the pool
    (overlap 0.35 against 0.48; views' cosine 0.45 against 0.75), less so on
    U5 (0.47 against 0.50).
  - field_mq8_sa's 8 views are more alike than field_mq8's (0.82 against
    0.75), and its block barely changes them (0.84).
- **Cost:** 80-89 min a run with a block over the fields, 52 min for
  mq8_sa (field_mq8: about 11.5); peak VRAM under 3 GiB; scoring about 6
  min a head. Seed 0 took 5 h 7 min of training and 26 min of scoring.
- **Not run:** seeds 1 and 2 (not called for by the rule), and 2 blocks
  (the fallback). A 3-seed check of the arms at 0.7-1.0 thresholds on U5
  would be a post-hoc addition, the human's call.

## Conclusions

## Open questions

- **Which field-set encoder shape?** Deferred by the human (2026-11-30): SA
  alone, SA then PMA and a per-field block then PMA came close to the hand
  slots at seed 0 without a key mapping, on a deck-only objective. Retest
  after the sprint (resident metric dojos, mixed diet, per-field X, more
  clean held-out games); `experiments/TODO.md`.
