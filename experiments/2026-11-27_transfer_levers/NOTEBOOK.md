# Levers on unseen-game transfer: anchors, blends, game count

**Status:** awaiting review (runs and analysis done 2026-11-27; conclusions proposed, for the human)
**Dates:** 2026-11-26 - 2026-11-27
**Parent:** [2026-11-26_transfer_metrics](../2026-11-26_transfer_metrics/NOTEBOOK.md) · **Branch:** `transfer_metrics`

> Deck-contrastive heads beat the frozen mean on every deck task in the
> games they train on, and lose to it on new games; find out whether
> that is lost information (an anchor to the frozen features fixes it) or
> game-specific skill (only more games fix it), before the GPU-resident
> metric-dojo refactor is designed.

## Aim

**Problem + two hypotheses about its cause.** Understanding matters more
than the fix: the answer decides how much the next refactor invests in
resident metric dojos (an anchor's richer form) against more game data.

- **Problem.** In the parent's TEST pass (117 knob-sweeps heads,
  `../2026-11-26_transfer_metrics/results/phase1_frozen_vs_trained.csv`),
  every head beats the frozen mean on the trained games' deck tasks
  (completion recall@10: median 0.379 vs 0.121), but on Gundam, the one
  unseen game with decks, none beats it on completion (best 0.131 vs
  0.145) and the median deck AUC is level (0.582 vs 0.575).
  - **Metric:** the unseen-game deck panel: completion recall@10, intruder
    AUC and deck AUC, macro means over **U5**, five deck games no run here
    trained on (Gundam plus four trained-elsewhere games held out of every
    run: Hearthstone, Flesh and Blood, One Piece, Lorcana); reported per
    family, and per game.
  - **Bar:** some trained encoder on the 10-game pool (an anchor arm or
    a blend of the pool control) is above the frozen mean on U5 completion
    **and** above the pool control on U5 deck AUC by more than 2 SD (SD
    as defined under Definitions), while keeping ≥ 80% of the control's
    gain over the frozen mean in the pool games' completion (retained
    gain ≥ 0.8).
- **HA (information loss).** The head discards card information the
  unseen games need, and training with an anchor toward the frozen
  features keeps it in a way that blending outputs afterwards cannot.
  Pulling toward frozen geometry alone will move U5 toward the frozen
  mean (arm W does that with no training), so HA is judged against the
  **arm-W frontier**: the blends of the pool control, at the anchor's
  own retained gain. **Supported if** some anchor arm is more than 2 SD
  above the frontier on U5 deck AUC or U5 completion, **and** that holds
  for the arm re-seeded (seeds 1 and 2, run tonight) or the effect
  rises with β within its kind. **Refuted if** no anchor arm is more
  than 2 SD above the frontier on either metric. (Above the control but
  on the frontier = an anchor is a training-time blend: useful, not
  evidence of restored information.)
- **HG (game-specific skill).** What transfers grows with the number of
  training games. **Supported if** ρ(k, U5 deck AUC) > 0 over the 10
  game-count runs (k = 1 × 3, 3 × 2, 5 × 2, 10 × 3) **and** the k = 10
  mean is more than 2 SD above the two random k = 1 draws' mean.
  **Refuted if** ρ ≤ 0 or the gap is under 1 SD. In between: no clear
  effect. The MTG-only run (k = 1, the largest game, about a third of the
  pool's deck weight) separates games from data volume: if it is within
  1 SD of k = 10, the effect is data, not the number of games.
- **Reading HA and HG together.** They are not exclusive. Both supported:
  the refactor's metric dojos and more game data are both worth it. HA
  only: invest in resident metric dojos first. HG only: more games first;
  the dojos are not expected to buy transfer on their own. Neither: on
  this head size and 100k steps, neither lever moves zero-shot transfer,
  and few-shot adaptation becomes the next measure to build.
- **Spur W (no training).** A blend of frozen and head cosines keeps most
  of both sides: on the pool control's blends, at some frozen weight a,
  retained gain ≥ 0.8 and U5 completion ≥ the frozen mean's.

## Background

- **The parent** (Phase 1 TEST pass): TRAIN-tier label recovery
  predicts unseen-game transfer (competitive ρ 0.62 vs the incumbent's
  0.14); the two goals trade off among good heads (ρ −0.28); every
  intermediate layer of a head keeps more unseen-game information than
  its output and is slightly above the frozen mean on Gundam's deck tasks
  (E1); an equal-weight frozen ⊕ head concatenation only matches the
  frozen mean (E4).
- **The human's framing (2026-11-26):** the earlier mixed diet (metric
  plus co-occurrence dojos) was dropped for throughput and because deck
  co-occurrence looked more useful; the current resident trainer is pure
  co-occurrence, and may have swung to the opposite problem. Planned next:
  pre-train on co-occurrence, post-train on metric dojos, on GPU. The
  earlier diet comparison ([model_by_diet_r2](../2026-10-11_model_by_diet_r2/NOTEBOOK.md))
  was judged on trained-game deck AUC and linear classification, not on
  unseen-game transfer.
- **Related work.** Fine-tuning distorts pretrained features and hurts
  out-of-distribution performance (Kumar et al., LP-FT,
  arXiv:2202.10054); weight-space or output-space interpolation with the
  zero-shot model recovers it (Wortsman et al., WiSE-FT,
  arXiv:2109.01903); similarity-preserving distillation keeps a teacher's
  pairwise structure (Tung and Mori, arXiv:1907.09682); layers nearest a
  pretext objective transfer worst (SimCLR, arXiv:2002.05709; Guillotine
  regularization, arXiv:2206.13378). Across domains, more diverse
  pretraining data is the usual lever for transfer (e.g. CLIP's data
  ablations, arXiv:2103.00020); whether that holds at 1-10 card games is
  the open question.

## Method

### Arms

All training runs are the knob-sweeps **base** recipe (width 512 × depth
3, output 256, 100k steps, B 1,024, decks + teacher neighbours + self
pairs, the same whitening, feature cache, teacher and holdout), with the
sources cut to the **10-game pool**: MTG, Yu-Gi-Oh, Pokémon, Digimon,
Slay the Spire 2, Star Wars Unlimited, Dragon Ball Masters, Dragon Ball
Fusion World, Battle Spirits Saga, Dominion (base diet weights).
Hearthstone, Flesh and Blood, One Piece and Lorcana are trained by no run
here.

| arm | runs | what differs |
|---|---|---|
| control | `games10_d0` (seed 0), `_s1`, `_s2` | nothing: the pool, base recipe; gives the seed SD |
| A: anchors | `anchor_recon_b{0.3,1,3}`, `anchor_relational_b{0.3,1,3}` (seed 0); the best arm re-seeded (1, 2) | loss + β · anchor (below) |
| G: game count | `games{1,3,5}_d{0,1}` (k games drawn from the pool, seed 0), `games1_mtg`, plus the control (k = 10) | the sources: k of the pool's games |
| W: blends (no training) | the frontier: frozen weight a ∈ {0.05, 0.1, 0.25, 0.4, 0.5, 0.75} on `games10_d0`; a ∈ {0.1, 0.25, 0.75} on base_s0, depth12, width1024_depth12 (knob sweeps; judged on Gundam only, since U5's other games are in their training) | cosine = a cos_X + (1 − a) cos_head |
| references | the frozen mean; knob-sweeps base_s0..s4 (trained on all 14 games, so U5 minus Gundam is in-domain for them) | |

**The anchors** (`analysis/anchored_training.py`; the trainer, sources and
scorer are the project's, only each source's loss is wrapped). Both pull
toward the card's **canonical** X (slot 0) whatever slot the head was
fed, so a masked input is anchored to its full card:
- **recon:** a linear decoder (256 → 768, trained with the head, dropped
  at scoring) reconstructs canonical X; term = squared error over the
  batch's centred squared norm (about 1 − R²). The masked-field analogue
  of a metric dojo.
- **relational:** KL from the softmax of canonical X's in-batch cosines
  to the head's, at the run's temperature (0.07), over other cards
  (TeacherKlLoss's arithmetic with frozen X as teacher).

β ∈ {0.3, 1, 3} is a log-spaced survey (InfoNCE sits near 4-7; the
recon term starts near 1; the relational term's scale is unmeasured).

**Game-count draws** (`configs/game_subsets.yaml`, seed 0): k = 1: Battle
Spirits Saga; Dragon Ball Masters. k = 3: Pokémon, Digimon, Slay the
Spire 2; MTG, Yu-Gi-Oh, Battle Spirits Saga. k = 5: Digimon, Slay the
Spire 2, Dragon Ball Masters, Dragon Ball Fusion World, Dominion; MTG,
Digimon, Slay the Spire 2, Dragon Ball Masters, Battle Spirits Saga.
k = 10: the control (3 seeds). Added after the design review: k = 1 on
MTG alone.

### Definitions (fixed in `analysis/summarise_levers.py` before any run)

- **U5 metrics:** macro mean over the five games of each game's TEST-tier
  value: completion recall@10; intruder AUC; deck AUC, `all` view, on
  TEST decks (512 decks per game, seed 0, the parent's sets).
- **Pool / own games:** the pool metrics are over the 10 pool games
  (Dominion out of deck families, as in the parent); "own games" are the
  sources of the run a head came from.
- **Retained gain:** (encoder − frozen) / (pool control mean − frozen)
  on the pool games' completion.
- **SD:** per U5 metric, the larger of the pool control's 3-seed SD and
  the knob-sweeps base's 5-seed SD on the same metric.
- **Frontier:** linear interpolation, in retained gain, through the
  frozen mean (0), the control's blends and the control head (1), of
  the U5 metric.

### Held constant

Steps (100k), batch, schedule, optimizer, temperature, head size,
whitening and canonical X (one enrichment digest; the scorer checks it),
holdout (Gundam TEST, Gwent VALIDATION), the scoring sets.

### Outcomes (TEST data only; VALIDATION and Gwent are not read)

Scored by the parent's scorer (`score_population.py`'s games, decks,
probes and measures; `analysis/score_levers.py`):
- **U5 deck panel** (the Aim's metric), per family and game.
- **Trained-game deck tasks:** completion, intruder and deck AUC on the
  pool games' TEST decks (cold-start view for deck AUC).
- **Retention:** unseen-game (Gundam, Riftbound, Union Arena, plus
  Hearthstone and Flesh and Blood, which have retention targets) and the
  pool games'.
- **The parent's frozen primary** (mean rank of incumbent and TRAIN-tier
  retention), recorded for each run so later work can check it on a new
  family of heads.

### Predictions (before any run)

- **HA:** relational at β ≥ 1 is above the control on U5 completion by
  more than 2 seed SDs and reaches the frozen mean on it; recon raises
  retention most (close to construction) and U5 deck AUC a little
  (+0.01); both cost 10-30% of the control's trained-game completion
  gain at β = 1, more at β = 3. Bar met by at least one relational arm.
- **HG:** ρ(k, U5 deck AUC) about +0.6; k = 1 runs below the frozen mean
  on U5 deck AUC; k = 10 at or slightly above it; U5 completion stays
  below the frozen mean at every k.
- **W:** a = 0.25 keeps about 80% of the trained-game completion gain and
  reaches the frozen mean's U5 completion; a = 0.1 keeps more gain and
  less transfer.

### Known confounds and limits

- **k is confounded with data volume and with which games.** Fewer games
  means fewer distinct cards and decks at the same 100k steps (more
  passes over each). Two draws per k; card and deck counts per run are
  reported; a k effect is "more games and more data", not games alone.
- **One seed per anchor and game-count run;** the control's 3 seeds (and
  the knob sweeps' 5 base seeds, on 14 games) give the noise.
- **The recon anchor optimises something close to the retention
  outcome;** its retention numbers are by construction and are not
  evidence for HA. HA is judged on the deck panel only.
- **U5's four trained-elsewhere games** were in the whitening fit
  (unsupervised, text only) and in the teacher build (their teacher
  tables are not used by any source here). Their cards were never in a
  training batch of these runs.
- **Code:** the anchor is an experiment-local wrapper around the
  project's losses (`analysis/anchored_training.py`), on the branch; the
  control and arm G use the project's launcher unchanged.

### Cost

- Training: 16 runs (3 control, 6 anchors, 7 game count; k = 10 is the
  control) plus 2 re-seeds of the best anchor arm, base size, about 8-9 min each including X and structure
  builds from warm caches (`experiments/README.md`): about 2.5 h,
  sequential, one at a time on the GPU. Disk about 2.4 GB per run, about
  40 GB (739 GB free on G:).
- Scoring: one process, about 10 min to build the games, about 35 s per
  encoder × about 40 encoders: about 35 min. Peak working set about 8 GiB.
- Under the 24 h gate. Pilot: one relational anchor run of 1 round ×
  2,000 steps first, in `data/runs/2026-11-27_transfer_levers_pilot/`
  (outside the scored tree), to check the driver, the anchor's scale
  (`anchor_log.csv`: the term, and for relational the teacher's KL from
  uniform: near 0 would mean frozen X is flat at τ 0.07 and the term only
  spreads embeddings) and that the checkpoint loads in the scorer.

## Recipe

```bash
PY=G:/Projects/venvs/tcg-rocm/Scripts/python.exe
E=experiments/2026-11-27_transfer_levers
$PY $E/analysis/make_configs.py                       # configs/ from the base
PYTHONPATH=. $PY scripts/run_resident_training.py $E/configs/games10_d0.yaml   # control, arm G
PYTHONPATH=. $PY $E/analysis/anchored_training.py $E/configs/anchor_recon_b1.yaml --anchor recon --beta 1   # arm A
PYTHONPATH=. $PY $E/analysis/score_levers.py           # every encoder, TEST pass
# or the whole queue (control, anchors, game count, then scoring):
sh $E/analysis/run_queue.sh
$PY $E/analysis/summarise_levers.py                    # results/levers_*.csv
PYTHONPATH=. $PY $E/analysis/figures.py                # results/levers_frontier.png
```

Runs land in `data/runs/2026-11-27_transfer_levers/<name>/`; scores in
`data/runs/2026-11-27_transfer_levers/scores/scores.csv` (the parent's
long format); summaries in `results/`.

## Log

### 2026-11-26 23:38 · Design (PI; the human approved running follow-ups tonight)

What: designed from the parent's Phase 1 findings and the discussion of
2026-11-26 (the human: "Go for any more experiments or confirmations
you want to run tonight"; tomorrow's architect session rebuilds the GPU
tensor architecture for per-field pooled embeddings, GPU masking and
resident metric dojos). Why now: the anchor arm is a cheap stand-in for
metric dojos on the current code, and arm G says whether more game data
is the lever; both bear on that session. First version held only Gundam
out; changed before any run to the 10-game pool so that U5 gives five
unseen deck games instead of one.

### 2026-11-26 23:46 · Design review (experiment-critic) and changes (PI)

The critic found no blocking code bugs (decoder trained via the head's
optimizer, canonical slot, KL arithmetic, blend arithmetic and the
scorer hook checked) and raised seven concerns; all adopted:
1. HA could pass by construction (pulling toward frozen geometry moves
   U5 toward the frozen mean, as blending does): HA is now judged against
   the arm-W frontier at matched retained gain; the frontier gets six
   blend weights; what HA/HG together mean is written in the Aim.
2. Thin noise, many comparisons: SD = the larger of the 3-seed control
   and 5-seed base SDs; support needs the re-seeded best arm or a β
   trend.
3. HG weak and k mostly data volume (both random k = 1 draws are the two
   smallest pool games): support needs ρ > 0 and a > 2 SD gap; an
   MTG-only k = 1 run added; ρ with deck weight reported beside ρ with k;
   run counts corrected (10 game-count runs, 16 runs).
4. No aggregation script, ambiguous definitions: `analysis/summarise_levers.py`
   written with the Definitions above (deck AUC view, own games, retained
   gain); the 14-game blends judged on Gundam only.
5. The anchor was invisible in the logs: `AnchorTracker` logs the term
   per split every 2,000 TRAIN calls into `anchor_log.csv`, and for
   relational the teacher's KL from uniform.
6. The pilot would have been scored: it goes to a directory outside the
   scored tree.
7. Anchor flags only on the command line: the driver refuses a
   run_directory that does not name them (`anchor_<kind>_b<beta>`) unless
   `--pilot`; everything is committed before the first launch.

### 2026-11-27 00:36 · Pilots, then the queue launched (PI, inline)

What: two pilots of 1 round × 2,000 steps in
`data/runs/2026-11-27_transfer_levers_pilot/` (outside the scored tree).
- `relational_b1`: the first attempt crashed after setup
  (`mirror_log_into` needs the project's logging configuration; the
  driver had used `basicConfig`); fixed (commit fc39b33) and re-run.
  Anchor term 0.88 against a teacher KL from uniform of 1.90, so frozen
  X is far from flat at τ 0.07 and the term copies structure; InfoNCE
  near 7.5, so β = 1 adds about 12% to the loss and the 0.3-3 survey
  is on scale. 2,000 steps in 12.1 s (about 6 ms per step, base 1.7 ms).
  VRAM peak 2.3 GiB. The checkpoint loads in `score_levers.py` (decoder
  absent, as expected for relational).
- `recon_b1`: anchor term 1.04 at the start (about 1 − R², slightly above
  1 before the decoder learns); 2,000 steps in 9.9 s; no errors.
Then `analysis/run_queue.sh` (16 runs in the order control, relational,
recon, game count; then scoring), commit 9af773c onward, log
`data/runs/2026-11-27_transfer_levers/queue.log`. Estimated about 3 h of
training plus about 30 min of scoring. The best anchor arm's re-seeds
(seeds 1, 2) follow once it is known.

### 2026-11-27 03:20 · Queue done; scoring and analysis (PI, inline)

What: all 16 runs exit 0 (00:36-02:50; 5.5-11 min each; VRAM peak
2.3 GiB; `data/runs/2026-11-27_transfer_levers/queue.log`), then
`score_levers.py` (37 encoders, 02:50-03:15, peak working set 7.4 GiB),
`summarise_levers.py`, `figures.py`. The relational anchor term at the
end of training: 1.56 (β 0.3), 0.75 (β 1); the teacher's KL from uniform
about 1.89 throughout (`anchor_log.csv` per run). **Not run:** the best
anchor arm's re-seeds. They were there to confirm support, and no arm
is above the frontier (Results), so they could not change the verdict.

### 2026-11-27 03:50 · Conclusion review (experiment-critic) and changes (PI)

The critic confirmed the pre-registered verdicts (Problem not met, HA
and HG refuted, W fails) and raised eight concerns on wording and
record; all adopted:
1. The HA conclusion inferred information loss from anchors that sit
   below the frontier, against the Aim's own reading rule: removed;
   the anchors are described as a training-time blend that does worse
   than a post-hoc one.
2. The frontier came from seed 0 alone (the best control seed on U5
   deck AUC, about +1 SD) and one-seed-vs-one-seed noise was ignored:
   the blends of control seeds 1 and 2 were scored (12 encoders, no
   training; `score_levers.py --match ":games10_d0_s"`), the frontier is
   now the 3-seed mean (`results/levers_frontier_points.csv`), and each
   gap is also given in SDs of a one-seed minus three-seed-mean
   difference (SD × √(4/3)).
3. The per-game breakdown promised in the Aim was missing:
   `results/levers_per_game.csv` added; it changes the reading (Gundam,
   below).
4. The HG mechanism sentence (transfer falls with how far a head is
   trained from frozen) was unsupported: retained gain for k < 10 runs is
   measured mostly on games they never trained on. Removed; the
   game-count runs are taken off the frontier figure.
5. "More data" rested on diet weight: TRAIN decks and cards per run
   added to `results/levers_game_count.csv` from each run's log.
6. Rounding and untraced numbers fixed; Gundam SDs in
   `results/levers_noise.csv`; anchor terms in
   `results/levers_anchor_terms.csv`.
7. `run_queue.sh` logged an exit status that was probably date's, not
   the run's: fixed (`rc=$?`) for later use. "All 16 runs exit 0" rests
   on every run having `latest/encoder.pt` and a console log free of
   tracebacks. The launch configs in `configs/` differ from the recorded
   ones only in the whitening `stats_path` (each run records its own
   copy, `data/runs/2026-11-27_transfer_levers/<run>/resident_config.yaml`);
   left as launched. Recipe, dates, chance levels and environment added.
8. Promotions wait for the human's adoption of the conclusions.

## Results

TEST data only; every number from `results/levers_*.csv` (written by
`analysis/summarise_levers.py` from
`data/runs/2026-11-27_transfer_levers/scores/scores.csv`, 49 encoders).
Figure: `results/levers_frontier.png`. Chance: deck AUC and intruder AUC
0.5; completion recall@10 about 10 / the game's candidate pool (Gundam
1,087 cards: about 0.009). Noise (`levers_noise.csv`, the larger of the
3 control seeds and the 5 base seeds): U5 deck AUC 0.0035, U5 completion
0.0059, U5 intruder 0.0108; Gundam alone: deck AUC 0.0156, completion
0.0206. Environment: RX 6800 (ROCm venv, torch 2.10), 16 runs of 5.5-11
min, VRAM peak 2.3 GiB; scoring peak working set 7.4 GiB.

**The pool control and the references** (`levers_encoders.csv`):

| encoder | U5 deck AUC | U5 completion | U5 intruder | pool completion | retained gain |
|---|---:|---:|---:|---:|---:|
| frozen mean | 0.641 | 0.123 | 0.795 | 0.123 | 0 |
| pool control, 3 seeds (mean) | 0.591 | 0.051 | 0.703 | 0.382 | 1 |
| knob-sweeps base, 5 seeds (U5's other 4 games **in** its training) | 0.855-0.864 | 0.334-0.349 | 0.908-0.922 | 0.353-0.358 | 0.89-0.91 |

Training on the 10-game pool lifts its own games far above the frozen
mean (completion 0.382 vs 0.123) and leaves every U5 metric below it.
Training on a game lifts that game: the 14-game heads score 0.86 U5 deck
AUC where the pool heads score 0.59.

**HA: anchors against the control and the 3-seed frontier**
(`levers_anchor_tests.csv`; "diff SD" = SD × √(4/3)):

| anchor | retained gain | U5 deck AUC | vs control (SD) | vs frontier (diff SD) | U5 completion | vs control (SD) | vs frontier (diff SD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| relational β 0.3 | 0.88 | 0.603 | +3.4 | −3.8 | 0.068 | +2.8 | −3.0 |
| relational β 1 | 0.74 | 0.609 | +5.2 | −5.1 | 0.077 | +4.4 | −4.0 |
| relational β 3 | 0.52 | 0.617 | +7.4 | −5.3 | 0.085 | +5.7 | −5.0 |
| recon β 0.3 | 0.97 | 0.593 | +0.6 | −2.9 | 0.048 | −0.5 | −3.2 |
| recon β 1 | 0.97 | 0.602 | +3.2 | −0.7 | 0.060 | +1.6 | −1.4 |
| recon β 3 | 0.91 | 0.606 | +4.4 | −2.1 | 0.069 | +3.0 | −2.0 |

On the U5 macro mean both anchors are above the control, rising with β
(relational deck AUC 0.603 → 0.609 → 0.617), and cost in-game gain
(relational β 3 keeps 52%). None reaches the frozen mean, and none is
above the frontier: the relational arms are clearly below it (3-5 diff
SDs), recon β 0.3 and β 3 about 2-3 below, recon β 1 no clear
difference. Anchor terms at the end of training
(`levers_anchor_terms.csv`): relational 1.56, 0.75, 0.32 (β 0.3, 1, 3;
the frozen teacher's KL from uniform 1.89); recon 0.59, 0.49, 0.41
(about 1 − R²). The recon anchor raises unseen retention (0.649 → 0.740
from β 0.3 to 3, control 0.580), close to its own objective and not
evidence for HA.

**Per game** (`levers_per_game.csv`). The frozen mean is above every
anchor and control run on every one of Hearthstone, Flesh and Blood, One
Piece and Lorcana, on deck AUC and completion. The anchors' U5 gain over
the control comes from those four games, which were in the whitening
fit and the teacher build (Known confounds). On **Gundam**, the one U5
game outside both, the anchors show no consistent gain: deck AUC
0.554-0.603 (control 0.568-0.580, frozen 0.575; relational 0.586 →
0.554 → 0.566 with β), completion 0.054-0.116 (control 0.068-0.083,
frozen 0.144), against a Gundam seed SD of 0.016 and 0.021.

**HG: game count** (`levers_game_count.csv`):

| run | k | TRAIN decks | cards | own-game completion | U5 deck AUC | U5 completion |
|---|---:|---:|---:|---:|---:|---:|
| games1_d0 (Battle Spirits Saga) | 1 | 567 | 1,100 | 0.548 | 0.591 | 0.057 |
| games1_d1 (Dragon Ball Masters) | 1 | 287 | 6,480 | 0.514 | 0.605 | 0.073 |
| games1_mtg | 1 | 5,719,236 | 34,665 | 0.216 | 0.557 | 0.035 |
| games3_d0 | 3 | 2,955,151 | 21,890 | 0.406 | 0.573 | 0.037 |
| games3_d1 | 3 | 5,869,981 | 50,188 | 0.331 | 0.584 | 0.049 |
| games5_d0 | 5 | 3,027,404 | 14,143 | 0.525 | 0.599 | 0.061 |
| games5_d1 | 5 | 8,319,845 | 47,208 | 0.402 | 0.581 | 0.043 |
| pool control (3 seeds) | 10 | 9,254,234 | 83,458 | 0.381-0.384 | 0.589-0.595 | 0.047-0.054 |

ρ(k, U5 deck AUC) = +0.12, ρ(k, U5 completion) = −0.03; ρ with diet
weight −0.23 and −0.35. The k = 10 mean is below the two random k = 1
draws by 1.8 SD (deck AUC) and 2.3 SD (completion). MTG alone transfers
worst (9.5 SD below k = 10 on deck AUC). The two random k = 1 draws are
the two smallest games (287 and 567 TRAIN decks, trained for 100k steps
like every run): k = 1 vs k = 10 here also contrasts tiny with large
data, so "more games" and "more data" are not separated, and neither
helps.

**Spur W: blends** (`levers_frontier_points.csv`, 3-seed means;
`levers_frontier.png`): a = 0.1 keeps 99% of the gain at U5 completion
0.064; a = 0.25, 92% at 0.082; a = 0.4, 80% at 0.099; a = 0.5, 71% at
0.108; a = 0.75, 44% at 0.123 (the frozen mean 0.123; U5 deck AUC 0.641
vs 0.641, intruder 0.797 vs 0.795). No weight gives retained gain ≥ 0.8
**and** U5 completion ≥ the frozen mean's, so W as written fails; the
frontier is concave, so a = 0.5-0.75 keeps about half to two thirds of
the in-game gain for most of the frozen mean's transfer. On the 14-game
heads, judged on Gundam only: a = 0.75 gives Gundam completion
0.145-0.152 vs the frozen 0.145, within noise (`levers_blends.csv`).

## Proposed conclusions (for the human; not yet adopted)

- **Problem: not met.** No encoder trained on the pool is above the
  frozen mean on U5 completion; the closest, the a = 0.75 blend, equals
  it while keeping 44% of the in-game gain.
- **HA: refuted as framed.** No anchor arm is above the blend frontier:
  a training-time anchor toward frozen X behaves like a blend that is at
  best as good as (recon β 1) and mostly worse than blending the trained
  head with the frozen mean afterwards, at the same in-game cost. The
  anchors' gain over plain training on the U5 mean comes from the four
  games in the whitening fit and teacher build; on Gundam there is no
  consistent gain. One seed per anchor.
- **HG: refuted for 1-10 games.** Transfer to the held-out games does
  not grow with the number of training games, the diet weight or the
  TRAIN-deck count. What co-occurrence training learns lifts the games it
  trains on (U5 deck AUC 0.59 → 0.86 when four of the five are in
  training) and not the ones it does not. More games beyond 10 are
  untested.
- **Reading together (pre-registered): neither lever moves zero-shot
  transfer** at this head size and 100k steps. For new games the frozen
  text features are the transferable part, and an output-space blend is
  the practical dial between the two goals.
- **Next measure to build:** few-shot adaptation to a new game (a few
  hundred of its decks), the BERT-style use, against frozen and
  from-scratch baselines.
- Promotions (on adoption): `experiments/TODO.md` item A (the frontier
  result; anchors below it; few-shot as the next measure); the README
  verdict; the architect session (an embedding with a blend weight, and
  what metric dojos are for if not for zero-shot transfer).

## Open questions

- Few-shot adaptation: does a pre-trained head adapt to a new game's
  decks faster than one trained from scratch, or than a probe on the
  frozen mean?
- Does transfer appear at many more games (tens), or with a different
  objective (masked-field prediction across games, cross-game pairs)?
- Do real metric dojos (field prediction, not reconstruction of X) sit
  above the blend frontier on anything other than retention?
- How far is each head from frozen X (CKA or neighbourhood overlap), and
  does that distance, rather than game count, track transfer?
