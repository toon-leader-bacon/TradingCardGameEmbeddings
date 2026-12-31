# Large-run config sweep: batch size and head-bank merging

**Status:** concluded (verdict: B 2,048, merging on)
**Dates:** 2026-12-31 - 2026-12-31
**Parent:** [2026-12-29_step_program_parity](../2026-12-29_step_program_parity/NOTEBOOK.md) · **Branch:** chunk_refactor

> Which batch size (B 1,024, 2,048 or 3,072) and head-bank setting (merged or not) should the first large mixed-graph training run use?

## Aim

**Problem (industry R&D: the fix matters, not the understanding).** The
large run needs a config. The metric is the diet loss (the mean
normalized VALIDATION loss over the 152 diet dojos; 1.0 = the mean
predictor) at matched training wall time, with the mean deck AUC and
cards/s beside it. Current values (parity pilot, 12-29, before today's
speed work): B 1,024 0.643 at 6,000 steps (168 s of training), and B 2,048
0.643 (198 s); at 168 s B 2,048 was at ~0.653 (interpolated, its
learning rate not yet annealed), so at this sweep's 0.008 band B 1,024
led at matched wall time (the parent called it a tie under its wider
band). Bar: a chosen B and `pad_head_banks` setting, with the choice
resting on more than one seed, and a peak VRAM of at most 14 GiB
reserved (about 2 GiB under the 15.98 GiB device) so validation does not
spill into shared memory as B 4,096 did.

Secondary check: `pad_head_banks` (merging same-class head banks by
padding, commit bccbcb1) is a speed knob. It was shown equal per dojo on
CPU and equal to rel 1e-5 over a whole mixed run, but has been timed at
one seed and one round only.

## Background

- The parity pilot's batch-size survey (12-29, one seed, 12 x 500 steps):
  step time was mostly fixed cost (~24 ms + 3-7 ms per 1,024 cards), so
  cards/s rose steeply with B; diet loss per step barely moved until B
  4,096; deck AUC rose with B (0.812 -> 0.850); against training wall
  time B 1,024 and 2,048 tied. B 4,096 peaked at 17.20 GiB reserved on a
  15.98 GiB device and its evaluation slowed 3x.
- Since then (12-30 / 12-31), the step's fixed cost fell: batched
  BankAdamW (f73ed73) and `pad_head_banks` together took a B 1,024
  graph step from 27.2 to 23.0 ms (one round each,
  `../2026-12-29_step_program_parity/results/timing_*_adamw.json`). With
  less fixed cost, larger B gains less throughput relative to B 1,024.
- The VRAM probe is not conservative for mixed steps at large B
  (src/training/TODO.md); the trainer stops a run past the device's
  memory (`DeviceMemoryOverrun`). Interpolating 9.12 GiB (B 2,048) and
  17.20 GiB (B 4,096) puts B 3,072 near 13 GiB reserved.
- Larger batches with unscaled learning rates: the linear scaling rule
  (Goyal et al. 2017, arXiv:1706.02677) would raise the LR with B; this
  sweep holds the LR fixed, as the 12-29 survey did, so larger B is
  handicapped per step. Contrastive losses gain from more in-batch
  negatives (Chen et al. 2020, SimCLR, arXiv:2002.05709), which the deck
  AUC trend fits.

## Method

- **Data:** as the parity pilot: p0_smoke's 152 diet dojos over 15 games
  (chunk snapshots on C:), holdout seed 0 with tier ratios 8:1:1 and
  Gwent held out; 2,048 VALIDATION examples per dojo; deck scoring 512
  decks, seed 0.
- **Arms** (configs from `analysis/make_configs.py`; each is the parity
  pilot's `mixed_graph.yaml` with only these changed):

  | arm | B (cards a step) | slot budget | `pad_head_banks` | seed |
  |---|---|---|---|---|
  | `b1024` (control: the parity pilot's arm at today's code) | 1,024 | 32,768 | off | 0 |
  | `b1024_pad` | 1,024 | 32,768 | on | 0 |
  | `b2048` | 2,048 | 65,536 | off | 0 |
  | `b2048_pad` | 2,048 | 65,536 | on | 0 |
  | `b3072` | 3,072 | 98,304 | off | 0 |
  | `b3072_pad` | 3,072 | 98,304 | on | 0 |
  | `*_seed1` | as above | | | 1 |

  The `*_seed1` configs exist for all six; only those named by the
  decision rules below are run.
- **Held constant:** model (mean reader over ModernBERT-base token
  features, 3-block residual MLP head of 256), learning rates (encoder
  3e-4, heads 3e-3, 50 warm-up steps, cosine to 0.1), 12 rounds x 500
  steps (equal steps; B is the variable, so cards seen grow with B),
  every round swept (validated, scored, checkpointed), program engine,
  `reserved_shares` composer, graph mode, the machine (RX 6800, 16 GiB),
  commit 6e87a30 plus this folder.
- **Metrics:** from `analysis/summarize.py` (written before any run):
  s/step, cards/s, examples graded/s and evaluation seconds from the
  console log's windows; peak VRAM per round from the log; diet loss and
  mean deck AUC per round from `rounds.csv` / `scores.csv`; diet loss at
  equal steps (round 11) and at a common training wall time (the
  shortest arm's last training wall, linear between rounds). Training
  wall = wall minus the evaluation seconds, as in the parity pilot.
- **Noise band:** 0.008 diet loss (the parity pilot's band floor; its one
  mixed-graph seed pair differed by 0.0006 and the runway's same-seed
  repeat by 0.016, so the band is a working figure, untested at B 3,072).
  Differences within it are "no clear difference".

**Predictions (written before any run):**
- P0 (control): `b1024` reproduces the parent's `mixed_graph` within the
  band (0.6426 diet loss, 0.8272 deck AUC at 6,000 steps): the code
  changes since 12-29 (batched BankAdamW and others) left training
  unchanged.
- P1 (merging): at every B, `_pad` is faster (10-15% at B 1,024, less at
  larger B, where the fixed cost is a smaller share), with diet loss
  within the band of its unmerged twin at equal steps.
- P2 (speed, merged): ~23 ms a step at B 1,024, ~28 at 2,048, ~34 at
  3,072; cards/s rises with B (~44k, ~73k, ~90k).
- P3 (per step): diet loss at 6,000 steps falls a little with B (within
  or just past the band) and deck AUC rises with B.
- P4 (per wall time): at the common training wall time, B 1,024 and
  2,048 are within the band (as on 12-29); B 3,072 is no better than B
  2,048.
- P5 (memory): B 3,072 peaks near 13 GiB reserved, under the device; if
  the guard stops it, that is recorded and B 3,072 is ruled out.

**Decision rules (written before any run):**
- Merging: on for the large run if, at each B that finished, `_pad` is
  faster (log s/step and training wall per round agreeing; the log's
  s/step has 1 ms resolution), its diet loss is within the band of the
  unmerged twin, and its peak VRAM is no higher.
- B: the B with the lowest diet loss at the common training wall time,
  merged arms only. Within the band, take the larger B (more cards/s and
  negatives a step; the large run is longer than this sweep, so its
  per-step advantage has longer to count), unless its peak reserved
  VRAM exceeds 14 GiB. Because that read leans toward the smallest B
  (see confounds), equal steps and each arm's last round are read
  beside it; if the larger of the top two B is within 2 bands at the
  common wall but better at its own end, an equal-wall pair settles it
  (below).
- Equal-wall pair: the top two merged B with steps per round scaled so
  each arm's 12 rounds take about the same training wall (from the
  survey's training wall per round), so both anneal fully. Run only
  under the rule above; logged with its configs when run.
- Second seeds: seed 1 of the chosen B, merged and unmerged (the merging
  check's second seed), and seed 1 of the runner-up B, merged, if it was
  within the band. At most three runs.

**Known confounds:**
- Learning rates are not scaled with B, and contrastive scopes and
  negatives grow with B: a larger B changes the task, not only its size.
- Equal steps means unequal cards seen; equal wall time is read by
  interpolation over 12 points.
- The step is now close to host-bound (~18 ms host time outside replay
  against ~21 ms of GPU time at B 1,024), so other CPU load on the
  machine slows steps. During the queue only light CPU work runs beside
  it (reading and writing plans; no test suites).
- One seed per arm in the survey; second seeds only for the chosen arms.
- The common-wall read leans toward the smallest B: it is the shortest
  arm's end, where that arm's cosine schedule has finished annealing and
  the larger-B arms (at about round 7-10 of 12) have not. The parent
  met the same issue with `runway_long`.
- A stopped arm (P5) is left out of the common wall time; its rows are
  still written, with the rounds it finished.

**Cost:** ~10 min a run (training 2.5-4 min, 12 evaluations ~20 s each,
startup ~1.5 min), 6 survey runs ~1 h, plus up to 3 second seeds ~30 min.
Disk ~50 MB a run. Host RAM peaks 12-15 GB a run (queue waits for 12 GB
free; a run stops below 3 GB free).

## Recipe

- Data stages: as the parity pilot (chunk snapshots on C:, the feature
  cache `data/feature_cache/resident_v2_scale.sqlite`, the whitening
  stats `data/whitening/modernbert_tokens_holdout_seed0.pt`).
- Configs: `python experiments/2026-12-31_large_run_config_sweep/analysis/make_configs.py`.
- Runs (ROCm venv `C:\Users\ender\Projects\venvs\tcg-rocm`), from the
  project root, one at a time:
  `bash experiments/2026-12-31_large_run_config_sweep/analysis/run_queue.sh b1024 b1024_pad b2048 b2048_pad b3072 b3072_pad`.
  Each run writes `data/runs/2026-12-31_large_run_config_sweep/<arm>/{run,provenance.txt}`
  and `data/runs/2026-12-31_large_run_config_sweep/logs/<arm>.{log,resources.csv,ram.csv}`;
  the queue log is `data/runs/2026-12-31_large_run_config_sweep/logs/queue.log`.
- Results: `python experiments/2026-12-31_large_run_config_sweep/analysis/summarize.py`.

## Log

### 2026-12-31 · Design

What: the user approved the plan "a short sweep, then the large run"
and added B 3,072 to B 1,024 and 2,048. Arms, predictions and decision
rules as in Method. The queue runs B in increasing order, the riskiest
(B 3,072) last.
Why: the large run's config should rest on today's code (batched
BankAdamW, merging) and more than one seed; the 12-29 survey predates
both and had one seed.

### 2026-12-31 09:05 · Design revision after the experiment critic (no results read)

What: the critic (design mode) approved the running queue and raised
four fixes, applied before any result was read (the queue was in its
first run): (1) `summarize.py` now takes the common training wall time
from seed-0 survey arms that finished all 12 rounds, and skips the
throughput row of an arm with fewer than 2 log windows; (2) the Aim's
precedent is restated at this sweep's band (B 1,024 led B 2,048 by
~0.011 at 168 s on 12-29, not a tie); (3) the common-wall read's lean
toward small B is named as a confound, with an equal-wall pair as the
tie-breaker; (4) the merging rule no longer needs a 10-15% cut at every
B (the log's s/step has 1 ms resolution, and the fixed cost's share
falls with B): faster, loss within the band and VRAM no higher at each
B, cross-checked by training wall per round (a new `matched.csv`
column). Also: P0 (the control reproduces the parent's `mixed_graph`),
the band's wording, and one VRAM bar (14 GiB reserved).
Why: as each finding says; the critic's report is in this session's
record, not saved as a file.

- 2026-12-31 08:54-10:00 · survey queue: `b1024` 08:54-09:06, `b1024_pad` -09:15, `b2048` -09:26, `b2048_pad` -09:36, `b3072` -09:48, `b3072_pad` -10:01; all exit 0, 21-23 GB free at each start (`logs/queue.log`). No bench notes (short inline runs).

### 2026-12-31 10:10 · Survey read, a confound in merging, and the follow-up runs

Seen (`results/throughput.csv`, `results/matched.csv`):
- P0 holds: `b1024` 0.6461 diet loss, 0.8251 deck AUC at 6,000 steps
  against the parent's 0.6426 / 0.8272 (within the band).
- **Merging changes the step's content, not only its speed.** Merged
  arms grade ~21% more examples (B 1,024: 4.49M against 3.72M over the
  run's logged windows) at the same dojo-steps; every non-metric family
  is equal, the metric dojos grade 19-38% more (e.g.
  `metric.flesh_and_blood` ~102 examples a step against ~73). Cause, from
  the code: lesson budgets are per head shape
  (`src/training/resident/lesson_budgets.py`), so a merged bank pools
  its members' budgets into one block that any drawn member can fill.
  The CPU equality checks of commit bccbcb1 held the step's input fixed,
  so they could not see this. P1's "loss within the band" therefore
  compares two different tasks: merged arms train on more metric lessons
  a step. Merged minus unmerged diet loss at 6,000 steps: -0.016 (B
  1,024), -0.019 (B 2,048), +0.012 (B 3,072), mixed in sign; each past
  the 0.008 band, which suggests the band is too narrow, the content
  change matters, or both. The second seeds below give a first look at
  seed noise at B 2,048.
- Merging is faster at every B (log s/step 26.0 -> 23.0, 32.0 -> 28.3,
  37.0 -> 33.0 ms; training wall per round 13.1 -> 11.4, 16.1 -> 14.3,
  18.7 -> 16.7 s) with the same peak VRAM (5.67, 9.17, 12.64 GiB
  reserved), while grading more.
- P5 holds: B 3,072 peaked at 12.64-12.66 GiB reserved, under the 14
  GiB bar; evaluation took 27 s a round against 18-21 s.
- Decision rule for B (merged arms, common training wall 138.8 s):
  `b1024_pad` 0.6305, `b2048_pad` 0.6375 (within the band of it),
  `b3072_pad` 0.6651. Within the band, take the larger: **B 2,048**,
  provisionally. The equal-wall rule fires too (`b2048_pad` at its own
  end, 0.6249, is better than `b1024_pad`'s 0.6305).

What next, by the rules written before the survey: the equal-wall pair
(`b1024_pad_eqwall`: 12 x 627 steps, about `b2048_pad`'s training wall;
its partner is `b2048_pad` itself) and the second seeds
(`b2048_pad_seed1`, `b2048_seed1`, `b1024_pad_seed1`). The merging
verdict is left to the human with the confound above.

- 2026-12-31 10:01-10:43 · follow-up queue: `b2048_pad_seed1`, `b2048_seed1`, `b1024_pad_seed1`, `b1024_pad_eqwall` (12 x 627 steps); all exit 0, 22-23 GB free at each start (`logs/queue.log`).

### 2026-12-31 10:50 · Follow-up read (second seeds, equal-wall pair)

Seen (`results/matched.csv`, `results/curves.csv`, `results/throughput.csv`):
- **Seed noise, first look:** diet loss at 6,000 steps, seed 0 / seed 1:
  `b1024_pad` 0.6305 / 0.6352 (0.005), `b2048_pad` 0.6249 / 0.6289
  (0.004), `b2048` 0.6441 / 0.6332 (0.011). Seed-to-seed differences
  reach the 0.008 band and pass it once; one pair per arm.
- **Merging at B 2,048, two seeds:** merged 0.6249 / 0.6289 against
  unmerged 0.6441 / 0.6332: merged lower at both seeds (by 0.019 and
  0.004; mean 0.012), with deck AUC 0.845 / 0.842 against 0.834 / 0.841.
  Speed is reproduced (28.3 / 28.2 against 32.0 / 32.0 ms a step).
  Merging still changes the step's content (more metric lessons), so
  this is the merged *setting* doing at least as well, not evidence
  about padding alone.
- **Equal-wall pair:** `b1024_pad_eqwall` (12 x 627 steps, 182.6 s of
  training) 0.6237 diet loss, 0.8414 deck AUC; `b2048_pad` (12 x 500
  steps, 172.9 s) 0.6249, 0.8453. No clear difference in loss at about
  equal training wall time once both anneal; B 2,048 sees 1.6x the
  cards a second (72k against 43k) and has the higher deck AUC.
- By the decision rules: B 1,024 and 2,048 (merged) within the band at
  the common wall time and at equal wall time, so the larger, **B 2,048
  with merging on**, peak 9.1 GiB reserved (under 14). Awaiting the
  human's verdict before concluding (merging's confound above).

### 2026-12-31 11:35 · Verdict on B and merging; the B 3,072 pair (design, before launch)

The human accepts **B 2,048 with merging on** as the large-run config,
with merging's confound (about 21% more metric lessons a step) named.
They asked for one more check first: whether B 3,072 was judged unfairly.
At 138.8 s of training B 3,072 is at round 7 of 12, still early in its
cosine decay; and the learning rates were held fixed across B. Two arms,
both `b3072_pad` at `b2048_pad`'s training wall per round (12 x 428 steps,
500 x 14.3 / 16.7; warm-up unchanged at 50 steps):
- `b3072_pad_eqwall`: the base learning rates;
- `b3072_pad_lr15_eqwall`: encoder and head learning rates x1.5 (the
  linear scaling rule from B 2,048).
Partner: `b2048_pad` (0.6249 / 0.6289 over two seeds, 172.9 s).

Predictions (one seed each, the 0.008 band):
- **P6:** if `b3072_pad_eqwall` lands within the band of `b2048_pad`,
  the fixed-step gap was the schedule, not B; the verdict stands (the
  smaller B is cheaper in VRAM and validation).
- **P7:** if `b3072_pad_lr15_eqwall` beats `b2048_pad` by more than the
  band at both its final loss and deck AUC, B 3,072 with a scaled
  learning rate is worth a seed-1 check before the large run; otherwise
  the verdict stands. Worse than the band: 1.5x is too high at this
  schedule (no claim about the rule in general).

- 2026-12-31 16:52-17:16 · B 3,072 pair queue: `b3072_pad_eqwall`, `b3072_pad_lr15_eqwall`; both exit 0, 22 GB free at each start, no failed steps, no quarantines (`logs/queue.log`, `logs/<arm>.log`).

### 2026-12-31 17:20 · B 3,072 pair read

Seen (`results/matched.csv`, `results/curves.csv`, `results/throughput.csv`):
- **`b3072_pad_eqwall`** (12 x 428 steps, 177.0 s of training): 0.6368
  diet loss, 0.8369 deck AUC; against `b2048_pad` 0.6249 / 0.6289 (172.9 s,
  two seeds; mean 0.6269), 0.845 / 0.842 AUC. Worse by 0.012 and 0.008
  (0.010 from the mean): at the band's edge against seed 1, past it
  against seed 0 and the mean, and lower in AUC than either seed. Its
  curve sits above `b2048_pad`'s at every matched training time from
  round 1 on. 34.0 ms a step, 90k cards/s, 12.7 GiB reserved, 27.6 s a
  validation (`b2048_pad`: 20.6 s).
- **`b3072_pad_lr15_eqwall`**: 0.6925, 0.8019 AUC: well past the band,
  worse at every round, still falling steadily at the end (no divergence,
  no failed steps).
- By P6: B 3,072 at equal training time does not reach B 2,048; the
  fixed-step comparison was not hiding a gain. By P7: 1.5x is too high at
  this schedule (no claim about the scaling rule in general: one seed,
  warm-up not scaled). The verdict, **B 2,048 with merging on**, stands.

### 2026-12-31 18:15 · Correction to two headings above; conclusion

What: the heading "11:35 · Verdict on B and merging" carries the wrong
time. That entry was written just before the B 3,072 pair's queue
started (16:52, `logs/queue.log`), around 16:45; its content stands.
The pair's read ("17:20") was written about 17:20, as headed. The human
asked to conclude with B 2,048 and merging on; Results, Conclusions and
Open questions below, revised once after the experiment critic
(conclusion mode: provenance, the tie-break change in P6, merging
adopted against its rule, the equal-wall seed count; all applied).

## Results

All 12 arms finished their 12 rounds, exit 0, no failed steps, no
quarantines (`logs/queue.log`). From `results/matched.csv` and
`results/throughput.csv` (diet loss: mean normalized VALIDATION loss of
the 152 diet dojos, 1.0 = mean predictor; "common wall": 138.8 s of
training, the shortest finished survey arm's end):

| arm | steps | ms/step | cards/s | examples/s | peak reserved GiB | eval s | diet loss (end) | at common wall | deck AUC (end) |
|---|---|---|---|---|---|---|---|---|---|
| `b1024` (control) | 6,000 | 26.0 | 39,451 | 23,863 | 5.65 | 17.8 | 0.6461 | 0.6529 | 0.8251 |
| `b1024_pad` | 6,000 | 23.0 | 44,522 | 32,554 | 5.67 | 17.7 | 0.6305 | 0.6305 | 0.8338 |
| `b1024_pad_seed1` | 6,000 | 23.1 | 44,354 | 32,454 | 5.66 | 17.8 | 0.6352 | 0.6361 | 0.8328 |
| `b1024_pad_eqwall` | 7,524 | 23.9 | 42,881 | 31,363 | 5.65 | 18.6 | 0.6237 | 0.6384 | 0.8414 |
| `b2048` | 6,000 | 32.0 | 64,000 | 34,581 | 9.12 | 20.7 | 0.6441 | 0.6703 | 0.8337 |
| `b2048_seed1` | 6,000 | 32.0 | 64,087 | 34,685 | 9.12 | 20.8 | 0.6332 | 0.6526 | 0.8408 |
| `b2048_pad` | 6,000 | 28.3 | 72,245 | 47,111 | 9.17 | 20.6 | 0.6249 | 0.6375 | 0.8453 |
| `b2048_pad_seed1` | 6,000 | 28.2 | 72,691 | 47,443 | 9.14 | 20.5 | 0.6289 | 0.6452 | 0.8420 |
| `b3072` | 6,000 | 37.0 | 83,027 | 42,496 | 12.66 | 27.1 | 0.6231 | 0.6582 | 0.8485 |
| `b3072_pad` | 6,000 | 33.0 | 92,968 | 57,235 | 12.64 | 27.1 | 0.6353 | 0.6651 | 0.8413 |
| `b3072_pad_eqwall` | 5,136 | 34.0 | 90,450 | 55,755 | 12.68 | 27.6 | 0.6368 | 0.6539 | 0.8369 |
| `b3072_pad_lr15_eqwall` (LR x1.5) | 5,136 | 33.0 | 92,988 | 57,319 | 12.72 | 27.0 | 0.6925 | 0.7121 | 0.8019 |

Training wall at the end: `b2048_pad` 172.9 s, `b1024_pad_eqwall`
182.6 s, `b3072_pad_eqwall` 177.0 s, `b3072_pad_lr15_eqwall` 174.2 s
(`results/curves.csv`); curves in `results/curves.png`.

Against the predictions:
- **P0 holds:** `b1024` 0.6461 / 0.8251 against the parent's 0.6426 /
  0.8272.
- **P1 half holds:** merging is faster at every B (26.0 -> 23.0, 32.0 ->
  28.3, 37.0 -> 33.0 ms) at the same peak VRAM; its loss is not
  "within the band" of the twin (-0.016, -0.019 / -0.004 over two
  seeds, +0.012), and the comparison is confounded: merged banks pool
  lesson budgets, so metric dojos grade 19-38% more examples a step
  (Log, 10:10).
- **P2 holds:** 23.0 / 28.3 / 33.0 ms and 44.5k / 72.2k / 93.0k cards/s
  merged.
- **P3 partly:** deck AUC rises with B in the unmerged arms (0.825,
  0.834 / 0.841, 0.849); merged it peaks at B 2,048 (0.834, 0.845 /
  0.842, 0.841). Diet loss at 6,000 steps spans 0.023 unmerged (about 3
  bands, not monotone in B) and 0.010 merged.
- **P4 holds:** at the common wall `b1024_pad` and `b2048_pad` are within
  the band (0.6305 / 0.6375); B 3,072 is no better (0.6651), also at
  equal training wall once annealed (0.6368 against 0.6249 / 0.6289).
- **P5 holds:** B 3,072 peaks at 12.64-12.72 GiB reserved, under 14.
- **P6 does not hold** (B 3,072 at equal wall is 0.010 worse than the
  B 2,048 merged mean: 0.012 and 0.008 from each seed, at the noise
  level); **P7: 1.5x LR is worse** by 0.068.

Seed noise (one pair each): 0.004-0.011 diet loss at 6,000 steps.

**Code per run** (`data/runs/2026-12-31_large_run_config_sweep/<arm>/provenance.txt`;
Method named 6e87a30): `b1024` at 5541313; the other five survey arms
at 9b7679e; the four follow-ups at c48e424; the B 3,072 pair at
634b54d. `src/`, `scripts/` and `configs/` are identical from 6e87a30
to c48e424 (`git diff --stat`). c48e424 -> 634b54d adds warm resume
(b60ac73): round-end bookkeeping (the best before head resets as
before; latest/ now saved after the window decision, with the
trainer's state) and the resume path; the step, its graders and the
optimizers' math are unchanged for a fresh run, and the pair's step
times (34.0 / 33.0 ms) match `b3072_pad`'s (33.0) at 9b7679e.

The merging-content counts (graded examples, Log 10:10) are from the
console logs' window lines, `data/runs/2026-12-31_large_run_config_sweep/logs/<arm>.log`
(not in `results/`).

## Conclusions

**Verdict (the problem): solved. The first large mixed-graph run uses
B 2,048 (slot budget 65,536) with `step.pad_head_banks: true`, the
learning rates unchanged (encoder 3e-4, heads 3e-3).** Accepted by the
human, 2026-12-31.

Evidence, claim by claim:
- **B 2,048 over B 1,024:** no clear loss difference at equal training
  wall time (0.6249 against 0.6237 once both anneal, seed 0 only; within
  the band at the common wall too, where each has two seeds), and the
  decision rule, written before the runs, takes the larger B within the
  band: 1.6x the cards a second (72k against 43k), at 9.2 GiB reserved.
  Deck AUC is about level at equal wall (0.845 / 0.842 against 0.841).
- **B 2,048 over B 3,072:** B 3,072 is not better: worse at the common
  wall (0.6651), and at equal training wall once annealed by 0.010
  (0.6368, one seed: at the noise level, so "not better" rather than
  "worse"), with lower deck AUC (0.837 against 0.845 / 0.842) and a
  curve above B 2,048's at every matched time; with the linearly
  scaled learning rate clearly worse (0.6925, one seed). It costs 1.4x
  the VRAM and 1.3x the validation time. Tie-break: the rule written
  before the survey takes the larger B within the band (B 3,072 is
  under the 14 GiB bar); P6, written before the pair ran, kept the
  smaller one on a tie for its VRAM and validation cost, at the human's
  request for this check. Under either tie-break B 3,072 is not chosen
  here, since it is not within the band on the AUC and curve together.
  Narrow claim: at these learning rates, this schedule length and this
  diet.
- **Merging on, by the human's call, not by the rule:** the rule written
  before the runs asked for loss within the band of the unmerged twin;
  it was not met at any B (-0.016; -0.019 / -0.004; +0.012, worse at B
  3,072). At B 2,048 merging is 12% faster per step (both seeds), with
  lower diet loss at both seeds (by 0.019 and 0.004) and equal VRAM.
  This is a claim about the merged *setting*, not about padding alone:
  merging also gives the metric dojos ~21% more graded examples a step,
  so speed and content are confounded. The human kept it because at
  the chosen B it was at least as good on both measures; what it does to a long run's
  balance between metric and contrastive dojos is not measured here.
- **The 0.008 band is about one seed's noise** (0.004-0.011 between
  seeds): differences under ~0.01 here are not findings.

Where each conclusion went:
- The config: `src/training/TODO.md`, "Large-run config" (B 2,048, slot
  budget 65,536, merging on; the VRAM probe item already defers its fix
  past ~B 3,000).
- Merging's content change (per-member lesson budgets, to make merging
  a pure speed knob): `src/training/TODO.md`, the same entry.
- Learning rate and warm-up against B, and the band: `experiments/TODO.md`,
  "Batch size against card vocabulary".

## Open questions

- Does merging's extra metric share help or hurt over a long run? Per-
  member lesson budgets would separate speed from content.
- Is there a learning rate (or warm-up) at which B 3,072 beats B 2,048?
  Only 1x and 1.5x were tried, at 12 rounds; a lower or warm-up-scaled
  rate, or a longer run, are untested.
- The noise band rests on three seed pairs; a long run's differences
  need their own seeds.
