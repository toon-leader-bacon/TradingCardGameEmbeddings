# Which measures predict transfer, tier by tier

**Status:** proposed
**Dates:** 2026-11-26 -
**Parent:** [2026-11-22_resident_knob_sweeps](../2026-11-22_resident_knob_sweeps/NOTEBOOK.md) · **Branch:** `transfer_metrics`

> Trained-game deck AUC picked the heads that transfer worst; find
> measures, computable at each tier, that predict how an encoder does on
> the tiers above it — for unseen cards in known games and for unseen
> games — scored by a panel of use-case tasks rather than deck AUC alone.

## Aim

**Problem + hypothesis.** Understanding matters as much as the fix here:
the measure we adopt steers every later experiment, so we want to know
*why* it works, not only that it ranks this population.

- **Problem.** The per-round selection statistic, trained-game deck AUC,
  predicts the unseen-cards goal but not the unseen-game goal. Over the
  117 knob-sweeps runs (final rounds, `results/prior_correlations.csv`):
  the seen-card macro mean has ρ 0.966 with its cold-start view; the
  incumbent (below) has ρ 0.477 with Gundam deck AUC, and 0.404 among the
  33 competitive runs. Across the 8 Gwent finalists, trained deck AUC
  had ρ −0.07 with Gwent deck AUC (parent, `results/metric_correlations.csv`).
  - **Metric:** Spearman ρ between a candidate measure at one tier and the
    use-case panel's mean rank at a higher tier, among competitive
    encoders (defined in Method).
  - **The incumbent** (pinned 2026-11-26, Log): the parent's ranking
    statistic, the final-round cold-start deck AUC (`heldout_anchor`) on
    TEST decks, macro mean over the 13 trained games other than Dominion
    (`rank_stat` in the parent's `probes.csv`). It defines the competitive
    set, P1 and every paired comparison.
  - **Bar:** for the **one primary measure** named at the freeze (Phase 2),
    computable at TRAIN or TEST: ρ ≥ 0.6 with the Gwent panel (unseen
    game, VALIDATION) among competitive encoders, with a paired bootstrap
    interval of ρ(primary) − ρ(incumbent) above 0. If the Gwent panel's
    noise ceiling ρ_max (Method) is below 0.6, the bar becomes
    ρ / ρ_max ≥ 0.75, and the verdict says the population bounds the
    answer.
- **Hypothesis (H1, the human's lead).** Label recovery on card labels no
  run trained on predicts unseen-game transfer better than label-free
  measures (spread, retention of the frozen structure, geometry) and
  better than the incumbent. The variant that carries H1: **T4 retention
  at TEST** (ridge probes fitted on TRAIN-tier cards, scored on TEST-tier
  cards of the trained games; mean score over their retention targets).
  **Refuted if** some label-free measure's paired interval against T4 is
  above 0 for the unseen-game panel at both TEST and VALIDATION, or T4's
  paired interval against the incumbent is not above 0 at VALIDATION.
  Because T4 shares the ridge method with the panel's probe families, H1
  is also reported against the deck-only panel (completion, intruder,
  deck AUC).
- **Spurs (not part of the verdict, recorded as findings):** E1 (does an
  intermediate block of the head transfer better than its output?) and
  E4 (does frozen ⊕ head keep both sides?), from "where is the best
  embedding?".

## Background

**The project's goal** (root `README.md`, and the human, 2026-11-26): a
foundation embedding for trading card games, in the spirit of BERT, that
gives useful vectors for new cards and new games with little or no
training. Product uses: suggest a card to add to or remove from a deck;
find similar cards in a game or across games; fine-tune for card
statistics (win rate and the like). Short term, pre-training is deck
co-occurrence contrastive learning on the resident trainer.

**What the parent found** ([knob sweeps](../2026-11-22_resident_knob_sweeps/NOTEBOOK.md),
Conclusions): capacity lifted trained-game deck AUC from the base's 0.869
to about 0.90 and held on the trained games' VALIDATION decks, but every
trained head scored below the frozen mean on Gwent (0.578-0.600 against
0.632) and lost label information (rarity lift +0.300 frozen, +0.078
base). Trained-game deck AUC did not predict Gwent; Gundam, the one
TEST-tier game, did not predict Gwent either (ρ −0.46, 8 encoders);
effective rank went with Gwent on 8 encoders (ρ +0.52 to +0.62).

**What the parent's own numbers say about that lead**
(`analysis/prior_correlations.py`, `results/prior_correlations.csv`, TEST
tier only): over all 117 runs, trained effective rank has ρ +0.241 with
Gundam deck AUC, and −0.257 among the 33 competitive runs. Gundam deck AUC's
seed SD over the five base seeds is 0.0156, while the 117 runs span
0.522-0.635, so a single game's deck AUC is a noisy target. Capacity lifts
seen and cold-start deck AUC together (`results/prior_capacity.csv`: the
seen-minus-cold-start gap shrinks from about 0.05-0.06 to about 0.04 as
the head grows), so the larger heads generalise to new cards in known
games rather than memorise cards; the unseen game is where the line
breaks. (Two summaries appear: `probes.csv`'s `mean.deck_auc.all`, the
14-game seen-card macro mean, 0.921-0.945 over the competitive runs; and
the incumbent `rank_stat`, cold-start over 13 games, 0.871-0.901.)

**Related work.**
- In-domain vs out-of-domain: Kornblith et al., "Do Better ImageNet
  Models Transfer Better?" (arXiv:1805.08974) found ImageNet accuracy
  predicts transfer, except that regularisers raising ImageNet accuracy
  (label smoothing, dropout) hurt frozen-feature transfer; Kornblith et
  al. 2021 (arXiv:2010.16402) traced this to tighter class clusters that
  discard within-class variation. Miller et al., "Accuracy on the Line"
  (arXiv:2107.04649): in-domain and shifted accuracy move together for
  same-task shifts, with pretrained models above the line. Teney et al.
  (arXiv:2209.00613): the correlation is sometimes inverse, and selecting
  on in-domain picks worse out-of-domain models.
- Adaptation distorts pretrained features: Kumar et al., LP-FT
  (arXiv:2202.10054); Wortsman et al., WiSE-FT (arXiv:2109.01903).
- Projection heads: SimCLR (arXiv:2002.05709) evaluates before the
  projection head; Bordes et al., Guillotine regularization
  (arXiv:2206.13378): layers nearest the objective transfer worst.
- Label-free quality measures: RankMe (arXiv:2210.02885), α-ReQ
  (eigenspectrum decay, Agrawal et al., NeurIPS 2022), LiDAR
  (arXiv:2312.04000); alignment and uniformity (Wang and Isola,
  arXiv:2005.10242); CKA (Kornblith et al., arXiv:1905.00414).
- Benchmarks as panels of tasks: GLUE (arXiv:1804.07461), MTEB
  (arXiv:2210.07316). The outcome panel below borrows MTEB's task types.

**Why the outcome is a panel, not deck AUC.** Deck AUC is close to the
training objective, so using it alone as the outcome partly measures
whether training did what training does; and with random negatives it is
an easy ranking (the 33 competitive runs span 0.921-0.945 on the seen-card macro mean). The panel ties
each outcome to a product use.

## Method

### Terms

- **Encoder:** one embedding function scored here: a checkpoint's head,
  a control, an E1 layer tap or an E4 concatenation.
- **Config:** an encoder's recipe with the seed removed (`depth12` and
  `depth12_s1` are one config); the bootstrap resamples configs.
- **Tier** (this project's order: TRAIN, then TEST, then VALIDATION):
  which data a measure touches. TRAIN-tier measures use only TRAIN-tier
  cards of the trained games. TEST-tier measures use TEST decks, TEST-tier
  cards and the TEST-tier unseen games: what a run may select on.
  VALIDATION-tier numbers are outcomes only.
- **Measure:** a candidate predictor. **Outcome:** a panel score at a
  higher tier. **Rung:** a (lower tier → higher tier) pair.
- **Competitive:** the incumbent (Aim) within 0.03 of the best trained
  encoder's. Controls, E1 and E4 rows are reported but are not in the
  competitive set.

### Data and tiers

Holdout: the parent's (seed 0, card tier ratios 8:1:1, deck split ratios
8:1:1; Gundam held out at TEST, Gwent at VALIDATION). Every encoder below
shares it and the parent's frozen stages (ModernBERT-base, frozen; token
whitening fitted on 13,022 cards of the 14 trained games; mean pooling;
canonical X = slot 0, V = 1).

| tier | games | cards | decks |
|---|---|---|---|
| TRAIN | 14 trained games | TRAIN-tier cards | (not used: deck measures start at TEST) |
| TEST | 14 trained games | TEST-tier cards (cold start) | TEST decks |
| TEST | **Gundam** (1,088 cards; held out at TEST) | all | all Gundam decks |
| TEST | **Riftbound** (945), **Union Arena** (2,915): never trained, no deck data; made TEST-tier label-only games by this notebook | all | none |
| VALIDATION | 14 trained games | VALIDATION-tier cards | VALIDATION decks |
| VALIDATION | **Gwent** (1,261) | all | all Gwent decks |

No resident run trained on any metric label (contrastive only), so every
label below is untouched by training. Riftbound and Union Arena are not
in the parent's training sources or its whitening fit.

Already-spent VALIDATION: the parent scored 8 finalists (plus frozen and
untrained) once on Gwent and on the trained games' VALIDATION decks. Their
numbers are not used to choose anything here; the one VALIDATION pass
below re-scores them with everything else.

### Population (no training)

| rows | count | source |
|---|---|---|
| knob-sweeps checkpoints | 117 | every `data/runs/2026-11-22_resident_knob_sweeps/batch*/*/latest` and `recentre/*/latest` (batches 0-4 and recentre; the pilot excluded) |
| frozen mean | 1 | canonical X itself |
| untrained heads | 3 | base (width 512 × depth 3), depth 12, width 1,024 × depth 12, seed 0 |
| E4 concatenations | 8 | unit-length frozen X ⊕ unit-length head output, for base_s0, depth12, depth12_s1, decks_only_depth12, self_2to1_depth12, width1024_depth12, width2048_depth6, width4096 |
| E1 layer taps | about 20 | after the input projection, then every third block, for depth6, depth12, depth24, width1024_depth12 (hidden width, LayerNorm applied like the output) |

### The outcome panel (use-case tasks)

Each task is scored per game, then macro-averaged over the games of a
(goal, tier) cell. Higher is better throughout.

| use case | task | score | games and data |
|---|---|---|---|
| add a card | **completion**: drop each deck member; query = unit mean of the other members; rank the split's visible cards (other members excluded) | recall@10 and MRR | every game with decks; 512 decks per game (seed 0, ≥ 4 cards) |
| remove a card | **intruder**: add one random visible non-member per deck; each card's typicality = cosine to the mean of the others | AUC (intruder less typical than members; chance 0.5) | as completion |
| deck structure | **deck AUC** (`device_scoring`, view `all`) | AUC | as completion |
| similar cards in a game | **retention**: ridge probes on card fields | classes: lift over majority / (1 − majority); numbers: R² | trained games: Scryfall, Hearthstone, Pokémon, FaB (cardvault), Spire, Dominion masks and regressions; Gundam, Riftbound, Union Arena: fields read from the binder (type, colour or domain, rarity, cost or level or energy, series); Gwent: `gwent_one` masks |
| fine-tune for a statistic | **inference**: ridge probes on card statistics not in the card text | R² (fit-mean baseline) | MTG 17lands drawn win rate (PremierDraft, z-scored within set, ≥ 200 games); FaB inclusion rate; Slay the Spire 2 card win rate and upgrade rate (≥ 30 samples); Gundam log(1 + deck count) from its decks; Gwent inclusion rate (`play_gwent`) |
| similar cards across games (pilot) | **cross-game**: does a card's nearest neighbour in *another* game share its `cross_game.rarity_tier`? | agreement minus the label-shuffled rate | games in `rarity_tier`; reported, excluded from the mean rank |

**Probe protocol.** Closed-form ridge on the device, embeddings centred on
the fit rows, λ chosen by generalised cross-validation over a fixed grid.
Classes are one-hot ridge (argmax); list labels such as colours are one
class per distinct string; classes with fewer than 5 fit rows fold into
"other". Fit and evaluation rows by tier:
- trained games at TEST: fit TRAIN-tier, score TEST-tier; at VALIDATION:
  fit TRAIN-tier, score VALIDATION-tier;
- trained games at TRAIN: 5-fold cross-validation within TRAIN-tier;
- unseen games (Gundam, Riftbound, Union Arena; Gwent at VALIDATION):
  5-fold cross-validation over the game's labelled cards;
- **few-shot** (the "trains quickly" use): the same, fitted on 100 random
  fit rows (3 draws, mean).

**Panel score.** For each goal × tier cell, each family's score is first
the macro mean over the cell's games that have that family; then each
encoder's rank within the population on each family (completion,
intruder, deck AUC, retention, inference), then the **mean rank** over
the families (the human's first choice; weighting is a later question).
Each family's own ρ is reported beside it. Dominion stays out of the deck
families' macro means, as in the parent (a ±0.2 swing on one game moves a
14-game mean by ±0.014; parent finding 8), and stays in the probes.

The TEST unseen-game cell is mostly Gundam: only Gundam has decks and a
statistic; Riftbound and Union Arena have retention only. So it is also
reported as two parts: **the three-game retention panel** and **the
Gundam panel**. (Riftbound decks look crawlable through the existing
Limitless downloader, `src/data_retrieval/limitless_play/`; not crawled,
an open question for the human.)

### Candidate measures, by tier

| theory | measure | TRAIN | TEST |
|---|---|---|---|
| incumbent | trained deck AUC (TEST decks), cold-start view | | ✓ |
| panel tasks at a lower tier | completion, intruder, retention, inference, few-shot | retention, inference, few-shot (cross-validated in TRAIN-tier) | all, on trained games' TEST and on Gundam, Riftbound, Union Arena |
| T1 spread (RankMe, α-ReQ) | effective rank; eigenspectrum decay α; mean cosine | ✓ | ✓ (incl. unseen games' cards) |
| T2 retention of the frozen structure | linear CKA with X; 10-NN overlap with X | ✓ | ✓ |
| T3 compression of unfamiliar inputs | T1 and T2 on the unseen games' cards | | ✓ |
| E2 cluster tightness | uniformity (all ranks); alignment of deck-mates | uniformity | both |
| E3 / T5 game specialisation | between-game share of variance; game-id ridge accuracy | ✓ | ✓ |
| T4 label recovery | the retention and inference probes, at the measure's tier | ✓ | ✓ |
| combination | one fixed combination of the above, fitted on TRAIN → TEST only (rank average of the best two or three) | | |

Label-free measures use up to 4,096 rows per game (seeded), so MTG is
comparable to the small games.

### Rungs and analysis

- **TRAIN → TEST**, **TRAIN → VALIDATION**, **TEST → VALIDATION**, each
  for both goals (unseen cards: the trained games' panel; unseen game: the
  Gundam + Riftbound + Union Arena panel at TEST, the Gwent panel at
  VALIDATION).
- Spearman ρ over all encoders and over the competitive set, with a 95%
  bootstrap interval that resamples configs (1,000 draws), and paired
  bootstrap intervals for ρ(candidate) − ρ(incumbent), on **both**
  populations (selecting the competitive set on the incumbent shrinks the
  incumbent's own range most, which favours every other measure in the
  competitive comparison; the full-population difference is the check).
- **Noise ceiling.** Reliability of a measure or outcome = 1 − (pooled
  within-config seed variance) / (its variance over the population, all
  or competitive), from the configs with two or more seeds (about nine,
  mostly near the base); ρ_max ≈ √(reliability_outcome ×
  reliability_measure), reported beside each ρ.
- **Width sensitivity.** The population mixes output widths (the parent's
  output-dimension probes 64-1,024; E1 taps 512-1,024; E4 about 1,024).
  Effective rank is capped by width and ridge capacity grows with it, so
  every ρ is also reported without the output-dimension probes.
- **One primary measure at VALIDATION.** Phase 2 names one primary
  measure (a single measure or the one combination) on which the bar is
  judged; every other candidate is reported as secondary, since taking the
  best of several on Gwent would be selecting on Gwent.

### Phases

0. **Pilot (inline):** the scripts on about 20 encoders at TEST (the
   controls, base_s0-s4, depth12, width1024_depth12, decks_only_depth12,
   a few batch 1 and batch 2 probes, one E1 and one E4 row), logging peak
   RAM and VRAM per encoder, to check the code and memory (the parent's
   scorer was stopped at 12 and 19 encoders, `src/evaluation/TODO.md`)
   and to re-estimate Phase 1 from measured time. No conclusions.
1. **TEST scoring (lab_technician if over about 1 h):** every encoder,
   TRAIN- and TEST-tier measures and outcomes. Gwent and VALIDATION
   splits are not read.
2. **Freeze (PI with the human):** from TRAIN → TEST, choose the
   candidates and the one combination; write a dated Log entry with each
   candidate's predicted competitive ρ against the Gwent panel before
   Phase 3.
3. **The one VALIDATION pass:** every encoder on the trained games'
   VALIDATION split and on Gwent, once (`--final`-equivalent). After it,
   Gwent has been used once for metric selection and stays out of model
   selection.

### Predictions (written before any new scoring)

- **P1.** Trained deck AUC stays weak for the unseen game: competitive
  ρ < 0.35 with the unseen-game panel at TEST and at VALIDATION. It stays
  strong for unseen cards (competitive ρ ≥ 0.7 with the trained games'
  VALIDATION panel).
- **P2 (H1).** T4 retention on the trained games has competitive ρ ≥ 0.5
  with unseen-game retention and ≥ 0.3 with the unseen-game panel.
- **P3.** On the TRAIN → TEST and TEST → VALIDATION rungs, CKA with the
  frozen features (on the trained games' cards) has a higher competitive
  ρ than effective rank with both goals' panels (effective rank was
  −0.257 with Gundam deck AUC there).
- **P4.** Game specialisation (between-game variance share, TEST) has
  competitive ρ ≤ −0.2 with the unseen-game panel at TEST and VALIDATION.
- **P5.** On the TEST → VALIDATION rung, the three-game retention panel
  plus the Gundam panel predicts the Gwent panel better than Gundam deck
  AUC alone.
- **P6.** Completion (recall@10) separates the competitive encoders more
  than deck AUC does: a larger spread relative to its seed SD.
- **P7.** Inference probes (card statistics) are the one family where some
  trained heads beat the frozen mean; on retention, no trained head does.
- **E1 spur.** In depth ≥ 6 heads, some intermediate tap beats the output
  on unseen-game retention. No prediction on beating the frozen mean.
- **E4 spur.** Each concatenation is at least the frozen mean on the
  unseen-game panel and within 0.02 of its head on trained deck AUC. (This
  is experiment A's "cheapest first step", `experiments/TODO.md` item A;
  its result goes there so A does not redo it.)

### Known confounds and limits

- The population comes from one sweep around one base: variation is in
  the knobs swept, not in architecture or diet. A measure validated here
  may not hold for heads of another family (skip and concatenation heads
  in experiment A, mixed diets). E4 rows give a first look at one such
  family.
- Mostly one seed per config; the noise ceiling and the config bootstrap
  are there for this.
- The competitive set is chosen by the incumbent, which restricts the
  incumbent's range most and so favours other measures in competitive
  comparisons; full-population paired differences are reported beside
  them (Rungs and analysis).
- One VALIDATION game. Riftbound and Union Arena have labels only; the
  TEST unseen-game cell is mostly Gundam.
- Retention probes read fields that are in the card text, so the frozen
  mean has an advantage by construction.
- Inference targets on trained games may come from the same sources as
  the training decks (FaB inclusion rate from decklists; Slay the Spire 2
  statistics from runs whose decks are in the deck box; 17lands drafts
  possibly among MTG's decks). They are not text, but they are not fully
  independent of training either, which tilts P7 toward trained heads.
  The clean inference targets are Gundam's (TEST decks, never trained)
  and Gwent's (`play_gwent`, never trained).
- Shared method: T4 and the panel's probe families are both ridge
  probes; hence H1's deck-only check.
- The T1 lead (effective rank, +0.52 / +0.62) came from the 8 Gwent
  finalists' numbers, and those 8 are re-scored in Phase 3; T1's Gwent ρ
  is reported with and without them.
- Width differs across rows (Rungs and analysis, width sensitivity).
- Dominion's deck metrics were flagged unreliable in the parent: out of
  the deck families' macro means, in the probes.

### Cost

- Code: one-off scripts in `analysis/`, about a day to write.
- Pilot: under an hour. Phase 1: X build once per game (feature cache
  warm for trained games; about 3,860 new cards for Riftbound and Union
  Arena), then about 150 encoders × 17 games. First estimate 2-4 h (the
  parent's scorer took about 3 min per 3-4 encoders for deck AUC alone,
  `experiments/README.md`; probes and completion add to that); re-estimated
  from the pilot. Phase 3: similar. Under the 24 h gate.
- Memory: heads are loaded from `encoder.pt` state dicts one at a time
  (no full model per encoder, avoiding the parent's scorer memory growth);
  X for all games is about 0.2 GB on the device.
- Disk: per-encoder CSV rows only.

## Recipe

Prerequisites: the parent's checkpoints under
`data/runs/2026-11-22_resident_knob_sweeps/`, its feature cache
(`data/feature_cache/2026-11-22_resident_knob_sweeps.sqlite`), card and
deck snapshots under `data/derived/`, the metric parquets under
`data/metrics/`. ROCm venv `G:\Projects\venvs\tcg-rocm`.

```bash
PY=G:/Projects/venvs/tcg-rocm/Scripts/python.exe
A=experiments/2026-11-26_transfer_metrics/analysis
# what the parent's numbers already say (no new scoring)
$PY $A/prior_correlations.py
# Phase 0 pilot / Phase 1 (TEST pass): every encoder, or a subset
PYTHONPATH=. $PY $A/score_population.py --pass test --name pilot --only frozen_mean,batch0/base_s0,...
PYTHONPATH=. $PY $A/score_population.py --pass test --name test_pass
# Phase 3, once only, after the freeze entry in the Log
PYTHONPATH=. $PY $A/score_population.py --pass validation --name validation_pass --this-is-the-validation-pass
# summaries and the ladder
$PY $A/ladder.py --name test_pass
```

The scripts:
- `card_targets.py`: per-card targets as tensors over a game's rows
  (masks, regressions, rarity tier, binder fields, card statistics).
- `ridge_probes.py`: closed-form ridge on the device (GCV in the primal
  for fits over 2,048 rows, exact leave-one-out in the dual below that,
  skipping near-interpolating penalties); tiered, cross-validated and
  few-shot splits.
- `deck_tasks.py`: completion, intruder, deck-mate cosine.
- `geometry_measures.py`: effective rank, α, mean cosine, CKA and 10-NN
  overlap with X, uniformity, between-game share.
- `encoder_population.py`: the population; heads rebuilt from
  `encoder.pt` slices; E1 taps; E4 concatenations.
- `score_population.py`: the driver (resumable; `run_info.jsonl` records
  commit, versions and argv; `timing.csv` records seconds, peak VRAM and
  working set per encoder).
- `ladder.py`: per-encoder summary and the ladder correlations.

Outputs: `data/runs/2026-11-26_transfer_metrics/<name>/` (`scores.csv`,
long format; `timing.csv`; `run.log`; `run_info.jsonl`), summaries in
`results/`. Building the games takes about 10 minutes per pass (X from the
feature cache; Slay the Spire 2's deck split about 5 of them).

## Log

### 2026-11-26 · Design (PI, with the human)

What: framed the aim and design over one session with the human.
Why: the parent's finding 2 (trained deck AUC is a poor selection
statistic for transfer) is the most important follow-up of the knob
sweeps (experiments/TODO.md, "Selection statistic beyond trained-game
deck AUC").
Decisions:
- The tier ladder (human): measures at each tier should predict each
  tier above it, TRAIN → TEST, TRAIN → VALIDATION and TEST → VALIDATION,
  for both goals: unseen cards in a known game and an unseen game.
- Deck AUC is not the target (human): it is near the training objective
  and near saturation; the outcome is a panel of use-case tasks scored by
  mean rank, which is expected to grow.
- T4 (label recovery) is the human's lead; all theories T1-T5 and E1-E4
  stay as candidates. Priority is "which measure predicts transfer";
  "where is the best embedding" (E1, E4) runs as a spur.
- Gwent stays VALIDATION, used sparingly: one pre-registered pass over
  the whole population at the end. Scoring more encoders in that one
  pass costs nothing extra; choosing by it is what spends it.
- Riftbound and Union Arena become TEST-tier label-only games here.
- Code: one-off proof-of-concept scripts in `analysis/` on this branch;
  no `src/` changes. Their results inform a later `architect` session
  (resident metric dojos: target tables, and per-dojo masked X vs
  per-field vectors). Prices: no data; left out.
- Also seen while designing (`results/prior_correlations.csv`): trained
  deck AUC predicts cold-start deck AUC (ρ 0.966) but not Gundam (0.46
  all, 0.317 competitive), and trained effective rank does not hold up
  among competitive runs (−0.136).

### 2026-11-26 · Design review (experiment-critic) and changes (PI)

What: one design-mode pass of the `experiment-critic`; changes made
before any new scoring. The human was away (asked for the notebook, the
review and the first scripts in one go), so the judgement calls below are
flagged for the human's review.
Concerns and responses:
1. *The bar may sit above the noise ceiling* (Gundam seed SD 0.0156
   against a narrow competitive range). Changed: if the Gwent panel's
   ρ_max < 0.6, the bar is ρ / ρ_max ≥ 0.75 and the verdict says the
   population bounds the answer. **For the human to confirm.**
2. *The TEST unseen-game cell is about 4/5 Gundam.* Changed: families are
   macro means over the games that have them; the three-game retention
   panel and the Gundam panel are reported separately; P5 restated.
   Riftbound decks look crawlable (Limitless); **open for the human.**
3. *The incumbent was defined three ways.* Changed: pinned to the
   parent's ranking statistic (`rank_stat`: cold-start deck AUC, 13
   games without Dominion), for the competitive set, P1 and the paired
   comparisons. `analysis/prior_correlations.py` re-run on it: the
   competitive set is now 33 runs (was 76 under the seen-card macro
   mean), the incumbent's ρ with Gundam deck AUC 0.477 (all) and 0.404
   (competitive), effective rank's −0.257 (competitive). **Correction to
   the Design entry above:** its "0.317 competitive" and "−0.136" are under
   the earlier, unpinned definition (76 runs, seen-card macro mean).
4. *Range restriction does not lower every ρ alike.* Corrected the
   confound text; paired differences are reported on the full population
   too.
5. *H1 shares the probes' method and has several variants.* Changed: one
   variant carries H1 (T4 retention at TEST); refutation needs a paired
   interval; H1 also reported against the deck-only panel.
6. *Several frozen candidates at VALIDATION would select on Gwent.*
   Changed: one primary measure named at the freeze; the rest secondary.
   The 8 finalists' overlap with T1's lead is noted.
7. *Width is a confound.* Added: every ρ also without the output-
   dimension probes.
8. *Some inference targets come from training-adjacent sources.* Flagged
   (FaB decklists, Slay the Spire 2 runs, possibly 17lands); Gundam's
   and Gwent's are the clean ones; P7 noted as tilted.
9. *Dominion.* Changed: out of the deck families' macro means, as in the
   parent; kept in the probes.
10. *Noise ceiling underspecified.* Changed: reliability = 1 − pooled
    within-config seed variance / population variance.
11. *Pilot too small for the known memory failure; cost low.* Changed:
    about 20 encoders with peak RAM and VRAM per encoder; first estimate
    raised to 2-4 h, to be re-estimated from the pilot.
12. *Minor.* P3 and P4 now name their rungs and a magnitude; E4 is cross-
    referenced to TODO item A.

### 2026-11-26 18:40 · Phase 0: scripts written, smoke runs and pilot (PI, inline)

What: wrote the `analysis/` scripts (Recipe), smoke-tested them on 2-5
encoders and 2-5 games, then ran the pilot: 20 encoders × 17 games at
TEST (`data/runs/2026-11-26_transfer_metrics/pilot/`, commit 1fde6a2).
Fixes found by the smoke runs, before the pilot:
- **Ridge speed.** The first smoke run spent over 10 min on one encoder:
  the D × D eigendecomposition on the CPU takes about 2 s at D = 768. On
  the GPU in float64 it takes about 30 ms after warm-up, so the solve
  moved to the device.
- **Few-shot penalty choice.** With 100 fit rows and D ≥ 256, GCV and a
  plain leave-one-out both picked near-interpolating penalties (leverage
  near 1 makes the leave-one-out residuals 0/0 and spuriously small),
  giving R² around −1 where a moderate penalty gives +0.31 (checked by
  hand on Gundam `level`, base_s0). Fits up to 2,048 rows now choose the
  penalty by exact leave-one-out in the dual, skipping penalties whose
  largest leverage is above 0.9; larger fits keep GCV.
Seen in the pilot (a code and cost check; no conclusions):
- **The incumbent reproduces** the parent's `rank_stat` to 4 decimals on
  all 15 pilot checkpoints (same decks: 512 per game, seed 0, ≥ 4 cards),
  and deck AUC matches the parent's per-round `scores.csv` exactly.
- **Time:** about 23 s per 256-wide head, 43 s for the frozen mean, 60 s
  per E4 row, 29 s per E1 tap; games build in 83 s once the deck-split
  caches exist (about 10 min the first time, mostly Slay the Spire 2).
- **Memory:** peak VRAM 1.3-2.2 GiB; the process working set grows from
  7.0 to 7.8 GiB over 20 encoders (about 40 MB per encoder), so Phase 1
  runs in resumable chunks of 40 encoders, each a fresh process.
- Coverage: Yu-Gi-Oh, Digimon, One Piece, SWU, the two Dragon Ball games,
  Lorcana and Battle Spirits have no probe targets (no label parquets;
  the cross-game rarity tier covers MTG, Pokémon and Hearthstone only).
  Their deck tasks and label-free measures are still scored. Several
  small games have few TEST decks (Dragon Ball Masters 36, Battle Spirits
  58, Lorcana 79).
- Added after the pilot (not in its rows): the cross-game pilot measure
  (rarity-tier agreement of the nearest card in another game, minus the
  random-neighbour rate), smoke-tested on 3 encoders.

### 2026-11-26 18:45 · Phase 1 launched (PI, inline)

What: the TEST pass over the whole population (147 encoders: 117
checkpoints, the frozen mean, 3 untrained heads, 8 E4 rows, 18 E1 taps),
`--name test_pass`, chunks of 40, commit ae274fa.
Why inline rather than `lab_technician`: about 70 min estimated from the
pilot, offline scoring only, no training, and the PI is present. It reads
TEST-tier data only; Gwent and the VALIDATION splits are not touched.
Phase 2 (the freeze) and Phase 3 (the VALIDATION pass) wait for the
human.
