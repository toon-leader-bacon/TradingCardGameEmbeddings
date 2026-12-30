# Step program parity: is the new training harness comparable to the runway?

**Status:** concluded (closed by the user, 2026-12-30)
**Dates:** 2026-12-29 - 2026-12-30
**Parent:** `experiments/2026-12-23_resident_v2_shakeout` · **Branch:** `chunk_refactor`

> The step program (mixed steps, graph mode) is ~2.5x slower per example
> than the old runway path; we measure whether it is still comparable in
> what matters (training loss against wall clock, or any throughput unit),
> as the baseline for the speed work that follows.

## Aim

A problem first (engineering R&D: **the fix matters**), with one
hypothesis about why the problem might be smaller than the throughput
gap suggests. This notebook is also the running record of the speed
work's R&D: later tuning steps come back here as new steps under the
same aim, until the bar is met or the approach is judged unable to meet
it.

- **Problem P (the keep bar).** The user will keep the refactor if the
  step program is directly comparable to the runway in at least one
  measure (user, 2026-12-29). Operationalized here, for the mixed graph
  arm against the runway, **any one** of:
  - **P1 (quality against wall clock):** at equal training wall time,
    M's final diet loss is no worse than the wall-matched runway
    (`runway_long`) by more than the noise band (defined below);
  - **P2 (throughput):** M's steady-state examples graded/s, cards/s or
    steps/s is at least 90% of the runway's.

  Current values (dev benchmark 2026-12-29, 300 steps, not this
  experiment's runs): examples graded/s 19k vs 48k (0.40x), cards/s 32k
  vs 72k (0.44x), steps/s 30 vs ~75 (0.40x). P1 is unmeasured.
- **Hypothesis H (sample efficiency).** A mixed step, which trains every
  diet dojo's head every step, learns at least as much per step as a
  one-dojo step with the same card budget B. **Refuted** if, at equal
  steps (6,000), M's final diet loss is worse than the runway's by more
  than the noise band.
- **Check O (harness overhead).** The program engine with one-dojo steps
  (`one_eager`) does the runway's training math through the new harness.
  Its loss per step should match the runway's within noise; its extra
  wall time is the harness's own cost, apart from mixing.

Priority: the verdict on P. H explains P1's result and is second.

## Background

- **Dev benchmark, 2026-12-29** (`data/runs/dev_step_program/b2_*`;
  300 steps each, p0 smoke; not in this experiment's record, quoted
  as motivation only): runway ~13 ms/step; one_dojo eager 25; mixed
  eager 74; mixed graph 33 (host composing 19.3 ms of it, GPU run/wait
  9.1, rest 3.2). Mixed steps grade 0.59 examples per card vs the
  runway's 0.67. The round's validation and scoring took ~17 s on the
  runway and ~27 s on the mixed graph run (log timestamps).
- **Step program**: `plans/archive/step_program.md` (built in steps
  1-5). One-dojo steps reproduce the runway's batch arrays under fixed
  seeds (build step 1's golden test); graph steps equal eager steps
  bitwise (`tests/training/resident/test_step_graph.py`).
- **Multi-task batching.** Mixing tasks in one step versus one task per
  step trades gradient diversity against interference between tasks:
  conflicting task gradients, PCGrad (Yu et al. 2020, arXiv:2001.06782);
  examples-proportional and temperature mixing, T5 (Raffel et al. 2019,
  arXiv:1910.10683), whose temperature rule our diet uses.
- `2026-12-23_resident_v2_shakeout` (awaiting review): the p0 smoke
  config these arms are built from, and the full-scale bottleneck list.

## Method

**Data and model.** The shake-out's p0 smoke config
(`experiments/2026-12-23_resident_v2_shakeout/configs/p0_smoke.yaml`):
15 games with chunk snapshots on C:, 152 dojos in `rounds.csv` (every contrastive kind
per game plus 21 metric dojos whose data is on C:), Gwent held out,
holdout seed 0, tiers 8:1:1. Frozen ModernBERT-base (fp16) with token
whitening, tree chunker at base depth 1, mean reader, residual MLP head
256/512/3. B 1,024 cards, slot budget 32,768. Diet: the p0 table
(decks 30, other deck styles 15, self pairs 5, teacher 10, misfits 2,
metric 38; temperature 0.5 within). Encoder lr 3e-4, head lr 3e-3,
warm-up 50 steps, cosine to 0.1.

**Terms.** *Arm*: one configuration, run once. *Diet loss*: the mean
normalized VALIDATION loss over the phase's diet dojos (1.0 = each
dojo's input-ignoring baseline; lower is better), as the trainer's
default checkpoint selection computes it, from each round's
`rounds.csv` (2,048 VALIDATION examples per dojo). *Wall time*: the
run's `elapsed_seconds` (from the start of `Trainer.run` to the end of
each round's scoring), and *training wall time*, the same less every
earlier round's validation and scoring time.

| arm | engine | composer, mode | seed | steps (rounds x steps) | config |
|---|---|---|---|---|---|
| `runway` (control) | runway | - | 0 | 12 x 500 = 6,000 | `configs/runway.yaml` |
| `one_eager` | program | one_dojo, eager | 0 | 12 x 500 = 6,000 | `configs/one_eager.yaml` |
| `mixed_graph` (M) | program | reserved_shares, graph | 0 | 12 x 500 = 6,000 | `configs/mixed_graph.yaml` |
| `runway_long` | runway | - | 0 | 12 x 1,250 = 15,000 | `configs/runway_long.yaml` |
| `runway_seed1` | runway | - | 1 | 12 x 500 = 6,000 | `configs/runway_seed1.yaml` |
| `runway_repeat` (added 12-29, see Log) | runway | - | 0 | 12 x 500 = 6,000 | `configs/runway_repeat.yaml` |
| `mixed_graph_seed1` (added 12-29, see Log) | program | reserved_shares, graph | 1 | 12 x 500 = 6,000 | `configs/mixed_graph_seed1.yaml` |
| `runway_long_seed1` (added 12-29, see Log) | runway | - | 1 | 12 x 1,250 = 15,000 | `configs/runway_long_seed1.yaml` |

Every round is swept (`staging.sweep.every_rounds: 1`), so every round
is validated, scored (deck AUC) and checkpointed. `runway_long`'s 2.5x
budget matches M's expected wall time (33 vs 13 ms per step in the dev
benchmark); every arm has 12 rounds, so the per-round evaluation cost
is paid the same number of times. Mixed eager is left out: its steps
equal the graph's bitwise, and the dev benchmark already gives its
speed.

**Control.** `runway`, today's default engine.

**Noise band.** max(2 x |runway - runway_seed1| / sqrt(2), 0.008) in
final diet loss. The pair gap estimates about sqrt(2) seed SDs; the
band is 2 SDs, the knob sweeps' rule ("within 2x the spread = no clear
difference"). The floor 0.008 is 2 x the 5-seed diet-loss SD of ~0.004
measured in `2026-11-22_resident_knob_sweeps` (a different, prototype
config, so only a floor). Every comparison below has three outcomes:
better by more than the band, **no clear difference** (within it), or
worse by more than the band.

**Wall-time matching for P1.** M's final round is compared with
`runway_long`'s final round if `runway_long`'s training wall time is
within ±15% of M's. Otherwise, with `runway_long`'s round nearest M's
training wall time, flagged as off-schedule (mid-cosine, at a higher
learning rate than a finished schedule). P1 is met if M is better or
shows no clear difference.

**Held constant.** Data, holdout, model, B, slot budget, diet weights,
learning rates and warm-up, 12 rounds, the machine, the commit.

**Metrics.**
- Diet loss per round, against steps, wall time and training wall time;
  the number of diet dojos below 1.0 at the last round.
- Per family of dojos (decks, other deck styles, self pairs, teacher,
  misfits, metric): mean normalized loss at the last round, since mixing
  may help some families and hurt others.
- `mean.deck_auc.all` per round (0.5 = chance), as a second quality view.
- Throughput from the log windows (250 steps each, the first window of
  each run left out): s/step, examples graded/s (the sum of the
  per-dojo lines), cards/s (B / s per step).
- Startup time (process start to the first window) and per-round
  evaluation time, apart.

**Predictions, written before any run.**
- P2 is **not met**: about 0.4x on every throughput unit, as in the
  dev benchmark.
- H is **supported**: at 6,000 steps M's diet loss is below the
  runway's by more than the band. Within the band is "no clear
  difference" (H not refuted, not supported); above it, refuted. The runway visits each of 152 dojos about 39 times on
  average, many rare dojos far fewer; M trains every dojo every step.
- P1 is **not met**, narrowly: `runway_long` sees 2.5x the steps, and we
  expect that to outweigh M's per-step gain, but by less than 2.5x
  would suggest.
- `one_eager` matches `runway` to float rounding: one-dojo steps
  reproduce the runway's batch arrays under fixed seeds, and training at
  a fixed seed was deterministic on this machine
  (`2026-11-11_teacher_vs_real_pairs` wrap-up). Only the kernels differ
  (bank matmuls, BankAdamW). A final diet-loss gap above 0.002 is read
  as a harness bug to find, not as noise. Step time about 2x the
  runway's.
- A result where M is worse than `runway` at equal steps would mean the
  mixing itself costs quality (interference, or the share rules), and
  speed work alone cannot reach P1.

**Known confounds.**
- `runway_long`'s cosine schedule spans 15,000 steps, not 6,000: at
  matched wall time the two arms are at different points of their own
  schedules. Each arm finishes its own schedule, which is what a user
  with a fixed time budget would do.
- Wall time includes each round's validation and scoring, which costs
  more on the program engine (~27 vs ~17 s per round in the dev
  benchmark); training wall time removes it, at 1 s log resolution.
- M grades fewer examples per card (0.59 vs 0.67): equal steps mean
  equal cards, not equal examples. Examples graded are reported beside
  steps.
- M's per-step diet comes from the reserved shares, the runway's from
  sampling one dojo per step from the same weights; their realized
  per-dojo example counts may differ, and are reported.
- M's first window includes graph warm-up and capture; startup and the
  first window are reported apart.
- One seed per arm (two for the runway): a pilot, not a result.
- **H tests the mixed step as built, not mixing alone.** Besides putting
  every dojo in every step, M changes: each head's update count (an
  AdamW step every step, against ~39 visits per dojo on the runway); the
  examples per dojo per step (a share of B, not all of B); the loss (a
  sum over dojos before one shared gradient clip, `step_program.py`,
  rather than one dojo's loss); and reserved shares in place of sampled
  dojos. Separating these is later work; P is the priority.
- A small head (256) on a smoke config: the step-time ratio may change
  at scale (bigger heads move cost from host to GPU).

**Cost.** Per arm, startup ~6 min (dev benchmark) plus training plus 12
rounds of evaluation: runway ~11 min, one_eager ~12, mixed_graph ~15,
runway_long ~13, runway_seed1 ~11; about 65-70 min in all, one run at a
time. Disk: 12 checkpoints of ~7.4 MB per arm, under 1 GB in all. Peak
RAM about 7.5 GiB per run (shake-out); the queue waits for 12 GB free
before each arm and the watchdog stops a run below 3 GB free.

## Recipe

- **Data stages first:** the shake-out's data (snapshots from
  `scripts/build_training_snapshots.py --all`, the whitening file
  `data/whitening/modernbert_tokens_holdout_seed0.pt`, the feature cache
  `data/feature_cache/resident_v2_scale.sqlite`); see that notebook's
  Recipe.
- **Configs:** `python experiments/2026-12-29_step_program_parity/analysis/make_configs.py`
  writes `configs/<arm>.yaml` from p0_smoke.
- **Runs**, from the project root with the ROCm venv:
  `bash experiments/2026-12-29_step_program_parity/analysis/run_queue.sh runway one_eager mixed_graph runway_long runway_seed1`.
  Each arm runs `scripts/run_resident_training.py configs/<arm>.yaml`
  under the shake-out's `ram_watch.py`.
- **Outputs:** `data/runs/2026-12-29_step_program_parity/<arm>/run/`
  (`rounds.csv`, `scores.csv`, `run.log`, checkpoints) and
  `.../logs/<arm>.{log,resources.csv,ram.csv}`, `logs/queue.log`.
- **Analysis:** `analysis/summarize.py` writes `results/`.

## Log

### 2026-12-29 · Design

What: the opening above, written with the user. The user chose to run
the parity pilot before the speed work, as a baseline, and set the keep
bar ("comparable metrics compared to the old style, in cards/s, training
loss per wall-clock time, batches per second, lessons per second or
something"); the 90% throughput line and the noise band are this
notebook's reading of "comparable".
Why: the dev benchmark shows a 2.5x throughput gap, but mixed steps may
learn more per step; how much speed work the refactor needs depends on
that.

### 2026-12-29 · Design check (experiment-critic, design mode)

What: one pass; verdict "launch", with three cheap fixes applied before
launch and one confound added. (1) The noise band was one seed pair
floored at 0.005, about 1 SD: now 2 SDs from the pair, floored at 0.008
from the knob sweeps, with three outcomes per comparison. (2) P1 had no
rule for matching wall times: now the ±15% rule above. (3) `one_eager`
was predicted to match "within noise"; it is the same math, so a gap
above 0.002 now means a harness bug. (4) H tests the mixed step as
built; what else it changes is listed under confounds. The critic also
asked for `analysis/summarize.py` to be written with these rules before
results are read, and for the folder to be committed before the first
arm.

### 2026-12-29 14:45 · Queue stopped for low memory; 2 of 5 arms done

What: the queue (`logs/queue.log`) ran `runway` (14:10-14:19, exit 0)
and `one_eager` (14:19-14:29, exit 0). `mixed_graph` was stopped by this
experiment's RAM watchdog at 14:33:43 (exit 99: free RAM 2.83 GB, under
the 3 GB floor), about 30 s into training. `runway_long` was stopped the
same way at 14:38:34 during startup (2.44 GB free). Claude Code's own
memory protection then stopped the queue during `runway_seed1`'s
startup (about 14:43). No run process was left alive; 16.6 GB was free
afterwards.
Why: every run's Python process peaked at 11.6-14.6 GB working set
(`logs/<arm>.resources.csv`), about twice the 7.5 GiB the README's
environment figures give; the queue's 12 GB start check passed with 16-18
GB free, leaving 2-4 GB. The watchdog's child columns read 0 (it watches
the venv launcher, not the real process). Not fixed yet: waiting on the
user before any retry.
Seen (interim, from `analysis/summarize.py` on the two finished arms;
verdicts wait for every arm):
- `one_eager` does **not** match `runway` to float rounding: diet loss
  0.9877 vs 0.9873 at round 0, already apart at round 1 (1.0286 vs
  1.0329), 0.8691 vs 0.8930 at round 11 (gap 0.024, over the 0.002
  tolerance). The gap is spread unevenly: Battle Spirits Saga's dojos
  account for the largest per-dojo differences. Mean deck AUC agrees
  closely (0.6866 vs 0.6847). The runway's own curve moves by up to 0.04
  between neighbouring rounds (0.8981 -> 0.9395 -> 0.8828, rounds 7-9),
  so this config's diet loss is much noisier than the knob sweeps' 0.004
  SD suggested. Whether this is a harness difference or run-to-run
  divergence needs a same-seed repeat of the runway.
- Throughput at `log_every` 250: runway 7.8 ms/step (84k examples
  graded/s), one_eager 21.7 ms/step (30k/s); the dev benchmark's runway
  (13 ms) was slowed by logging every 50 steps.

### 2026-12-29 · Retry, with a same-seed repeat of the control

What: the user closed other apps (24.4 GB free) and approved a retry.
The stopped attempts are kept aside (`mixed_graph/run_attempt1_memstop`,
`logs/<arm>.attempt1.*`). Rerunning `mixed_graph`, `runway_long` and
`runway_seed1`, plus one new arm, `runway_repeat`: `runway`'s config at
seed 0 in its own folder. Same commit for every arm; `runway` and
`one_eager` are not rerun.
Why: `one_eager` diverged from `runway` beyond the harness tolerance
(previous entry). If `runway_repeat` also differs from `runway` by a
similar amount, the training path is not deterministic run to run at
this config and the gap is noise, not a harness bug; if it matches
`runway` closely, the harness difference is real and is looked for.
This is a design change after seeing an interim result, made to
interpret Check O; the verdict rules for P1, P2 and H are unchanged.

- 2026-12-29 15:02-15:32 · retry queue: `mixed_graph` 15:02-15:13, `runway_repeat` 15:13-15:19, `runway_long` 15:19-15:26, `runway_seed1` 15:26-15:32, every one exit 0, 24 GB free at each start, Python peak working set 14.0-14.4 GB (`logs/queue.log`, `logs/<arm>.resources.csv`). No bench notes: short inline runs.

### 2026-12-29 15:40 · Results read (PI, inline); two after-the-fact analyses

What: ran `analysis/summarize.py` (rules committed before any result,
`beaf8cc`) and, after reading its output, wrote `analysis/allocation.py`
to check one explanation of the size of the gap: that mixed steps simply
spread examples differently over dojos than the diet does.
Seen:
- The P1 matching rule fell through: `runway_long` finished its whole
  schedule in 0.65x of M's training wall time (108.9 vs 168.0 s), so the
  rule's "nearest round" was its final round, which the script labels
  off-schedule. It is in fact on schedule and *shorter* than M; the
  comparison favours the runway. M's round at no more than that time
  (round 6, 98.5 s) is the fairer equal-wall point and is quoted too.
- The runway is **not deterministic run to run**: `runway_repeat` (same
  seed, same config) matches `runway` exactly at round 0 (diet loss
  0.9873, deck AUC 0.5692 both) and drifts after (0.8774 vs 0.8930 at
  round 11). So Check O's "match to float rounding" premise was wrong;
  `one_eager`'s 0.024 gap is the size of the runway's own same-seed
  (0.016) and seed (0.039) gaps, and is no evidence of a harness bug.
- `runway` and `one_eager` ran in the first queue, under memory pressure
  with other apps open; the runway's step time there (7.8 ms) is slower
  than the three runway arms of the retry (6.8-7.0 ms). Throughput
  ratios below use `runway_repeat`, from the same queue as M.

### 2026-12-29 · Confirmation step: second seeds of M and runway_long

What: the user reviewed the draft verdicts and asked for the
confirmation before concluding: `mixed_graph_seed1` and
`runway_long_seed1`, the two arms P1 rests on, at seed 1, same commit
otherwise. The "why" question went to `experiments/TODO.md` ("Why do
mixed steps learn so much more per step?").
Why: P1 and H rest on one run of M. Prediction: both seed-1 arms land
within the noise band (0.055) of their seed-0 runs, and M stays below
`runway_long` by more than the band.

- 2026-12-29 15:45-16:02 · confirmation queue: `mixed_graph_seed1` 15:45-15:55, `runway_long_seed1` 15:55-16:02, both exit 0, 24 GB free at each start (`logs/queue.log`).

### 2026-12-29 16:05 · Confirmation read (PI, inline)

Seen (`results/curves.csv`, `results/throughput.csv`):
- **M reproduces across seeds:** final diet loss 0.6432 (seed 1) vs
  0.6426 (seed 0), deck AUC 0.8262 vs 0.8272; at round 6 (~99 s training
  wall) 0.6906 vs 0.6864. Step time 27.9 vs 27.5 ms.
- **The long runway does not:** final 0.8444 (seed 1) vs 0.7729
  (seed 0), deck AUC 0.7099 vs 0.7447, a 0.07 gap, beyond the pilot's
  0.055 band. With the 6,000-step pair (0.893/0.854/0.877 over three
  runs), the runway's diet loss is high-variance on this config, M's is
  not: one dojo per step makes which dojos get trained a matter of luck.
- P1 holds on both seeds: M at ~99 s (0.686, 0.691) is below both
  `runway_long` finals at 105-109 s (0.773, 0.844) by 0.08-0.16. H holds:
  M at 6,000 steps (0.643, 0.643) against the runway's three 6,000-step
  runs (0.854-0.893).

### 2026-12-29 16:15 · Next steps under the same aim: a profile, then a batch-size survey

What: the user keeps this notebook open as the running record of the
speed work. Two steps, both on the mixed graph arm's config:
1. `prof_mixed_graph`: 3 rounds of 500 steps under py-spy (100 Hz,
   non-blocking, `analysis/run_pyspy.sh`); `analysis/pyspy_split.py`
   splits the samples under the program engine's `take` by function.
   Question: where the ~19 ms of host composing per step goes, to choose
   between overlapping it (a planner thread) and making it cheaper.
2. **Batch-size survey** (`mixed_b512`, `mixed_b2048`, `mixed_b4096`;
   B 1,024 is `mixed_graph`): B cards per step, slot budget scaled with
   B (32 slots per card), everything else as `mixed_graph`, 12 x 500
   steps, seed 0. A one-seed survey (the knob-sweep practice: survey,
   then a grid around chosen points).
Predictions (before any run): step time grows less than linearly with B
(part of composing is per dojo, not per card), so cards/s and examples
graded/s rise with B; at equal steps diet loss falls with B; against
training wall time B 2,048 is best, with B 512 worst. Confounds:
learning rates are not scaled with B; contrastive scopes and negatives
grow with B, so the per-step task changes as well as its size; the
VRAM probe may refuse B 4,096 (then it is recorded and skipped). The
noise band for one seed of M is small (0.0006 between M's two seeds),
but that is one pair.

- 2026-12-29 16:2x-17:15 · profile and survey queue: `prof_mixed_graph` (py-spy) to 16:34, `mixed_b2048` 16:34-16:45, `mixed_b512` 16:45-16:55, `mixed_b4096` 16:55-17:15; all exit 0, 24 GB free at each start (`logs/queue.log`).

### 2026-12-29 17:20 · Profile read: where a mixed graph step's host time goes

Seen (`results/pyspy_prof_mixed_graph_{inclusive,leaf}.csv`; 3,470
samples under the program engine's `take`, of 24,501 in all; shares are
of `take`, a ~28 ms step):
- **Composing, 43%** (`StepComposer.compose`, ~12 ms). Most of it is the
  feeds' draws (34%): the host planner placing each example's chunks
  (`planned_examples` 21%, its stage two 10%) and the chunk mods
  (`pointer_mod_forms.applied_to` 10%, selection draws 4%); then the
  builder's bookkeeping (`_pending_cards` 9%, `add_lessons` 7%), and the
  serving pass (`_lessons_served` 7%).
- **Graph replay, 37%** (`CUDAGraph.replay`, ~10 ms, all leaf time):
  the host sits in `replay` for about the step's GPU time, so replay
  does not return early on this ROCm build; composing the next step
  runs only after the GPU finishes. Overlapping the two is therefore
  worth up to the smaller of them (~10 ms of ~28).
- **The ledger, ~11%** (`_record_rows` 10.7%, `record_step` 9.0%, of which
  `_count_failure` 5.3% as leaf, ~1.5 ms): about ten small device ops
  per dojo row per step (~9 rows a step). Vectorizing it to one set of
  ops over all of a step's dojos is a small fix.
- Finishing and copying the step (`finish`, `copy_to`): ~4-5%.

### 2026-12-29 17:25 · Batch-size survey read (one seed each)

Seen (`results/throughput.csv`, `results/curves.csv`,
`results/families.csv`):

| B | ms/step | cards/s | examples graded/s | diet loss at 6,000 steps | deck AUC | training wall (s) | eval per round (s) |
|---|---|---|---|---|---|---|---|
| 512 | 25.9 | 19,758 | 13,311 | 0.6516 | 0.8122 | 158.5 | 21.4 |
| 1,024 (`mixed_graph`) | 27.5 | 37,207 | 22,506 | 0.6426 | 0.8272 | 168.0 | 17.9 |
| 2,048 | 33.0 | 62,061 | 33,533 | 0.6433 | 0.8312 | 198.2 | 20.7 |
| 4,096 | 46.3 | 88,375 | 43,804 | 0.6274 | 0.8504 | 281.5 | 60.3 |

- **Step time is mostly fixed cost:** about 24 ms a step plus 3-7 ms
  per 1,024 cards (rising with B), so cards/s and examples graded/s rise steeply
  with B, as predicted. At B 4,096 the step is 0.59x the runway's
  cards/s (150k at B 1,024), against 0.25x at B 1,024.
- **Per step, larger B helps little until 4,096:** 0.652 / 0.643 /
  0.643 / 0.627 diet loss; deck AUC rises steadily with B (0.812 ->
  0.850), as more negatives per step would predict. Learning rates were
  not scaled with B.
- **Against training wall time, B 1,024 and 2,048 tie and B 4,096 is
  worst so far:** at ~93-98 s, B 512 0.694 (round 6), B 1,024 0.686
  (round 6), B 4,096 0.704 (round 3); at ~160-170 s, B 1,024 0.643 vs B
  4,096 0.665. The prediction that B 2,048 is best against wall time is
  not borne out: no clear difference from 1,024. One seed each.
- **B 4,096 overran the VRAM probe:** round peak 12.67 GiB allocated,
  **17.20 GiB reserved**, on a 15.98 GiB device, against the probe's
  worst case of 15.24 GiB (`logs/mixed_b4096.log`). The excess was
  probably served from shared system memory: evaluation took 60 s a
  round against ~20 s at the other sizes. At B 2,048 the peak (9.12 GiB
  reserved) stayed under the probe's 14.83. The probe measures a runway
  step, not a mixed step or its graph, so it is not conservative for
  the program engine at large B. B 4,096's wall-time figures are
  suspect for this reason.

### 2026-12-29 · Code change: vectorized ledger and a device-memory guard (commit 13b9e24)

What: a code change in the middle of the experiment (a confound for
anything after it): `StepLedger.record_steps` counts a mixed step's
dojos in one vectorized call (was ~10 device ops per dojo row,
`_count_failure`, 5.3% of a step's host time in the profile), same
semantics (a fuzzed reference test); and the trainer now stops a run
whose peak reserved VRAM passes the device's memory
(`DeviceMemoryOverrun`), since the probe still measures a runway step.
Every arm above ran before it. Two short checks after it:
`mixed_ledger_fix` (the profiled run's config, 3 x 500 steps, no
py-spy) for the step time against `mixed_graph`/`mixed_graph_seed1`
(27.5-27.9 ms), predicted ~1-1.5 ms faster; `mixed_b4096_guard`
(`mixed_b4096`'s config), predicted to stop with `DeviceMemoryOverrun`
at its first log window.

- 2026-12-29 19:18-19:27 · check queue: `mixed_ledger_fix` 19:18-19:22 exit 0; `mixed_b4096_guard` 19:22-19:27 exit 1 (`DeviceMemoryOverrun`, as intended) (`logs/queue.log`).

### 2026-12-29 19:35 · Checks after 13b9e24 read (PI, inline)

Seen:
- **The guard works, and places the overrun:** `mixed_b4096_guard`
  passed every log window of round 0 and stopped at round 0's end:
  "torch reserved 17474 MiB at its peak, past the device's 16368 MiB"
  (`logs/mixed_b4096_guard.log`). So training steps alone fit at B
  4,096; the spill comes with the round's validation and scoring, run
  while the captured graph's pool is still held. A program-engine probe
  must measure the training step and the scoring step together.
- **The ledger change does not change training:** at the same
  3-round schedule, `prof_mixed_graph` (before, under py-spy) and
  `mixed_ledger_fix` (after) reach 0.8884/0.7764/0.7228 and
  0.8811/0.7714/0.7234 diet loss at rounds 0-2 (from their
  `rounds.csv`), within the same-seed drift seen on the runway.
- **Step time, about 1-1.5 ms faster, as predicted, at the edge of
  resolution:** the log windows read 0.027 s/step before and after (ms
  resolution). Training wall per 500-step round, rounds 0-2
  (`results/curves.csv`, 1 s timestamps): 13.05 s after against 13.65
  and 13.95 s for `mixed_graph` and `mixed_graph_seed1`, i.e. 1.2-1.8 ms
  a step. One run; a finer timer would settle it.

### 2026-12-30 · Compose-ahead spike: design and predictions

Step 0 of `plans/compose_ahead.md` (the runway carries step program
steps). Engineering, not an aim of this notebook; logged here as the
speed work's record. Two parts:

- **Synthetic** (`analysis/spike_synthetic.py`): a 600-kernel graph
  (small matmuls). A pure-Python counter thread's rate idle, while the
  main thread loops on `replay()`, and while the main thread runs
  Python; host time in `replay()` against GPU time from events; capture
  beside a thread that queries and waits on CUDA events, in
  `capture_error_mode` "thread_local" and "global".
- **Real** (`analysis/spike_real.py`, `configs/spike_gil.yaml` and
  `configs/spike_capture.yaml`: `mixed_ledger_fix` with one round): the
  same counter beside a real run, its counts split into time inside
  `StepGraph` replays and outside; host and GPU time of each replay; and
  a run whose graph is captured with "thread_local" beside the polling
  thread.

Predictions:
1. Replay releases the GIL: the counter runs at ≥ 80% of its idle rate
   during replay (against ≤ ~50% while the main thread runs Python).
   Held → the plan stops; a planner process replaces it.
2. In the real run the host's time in replay is about the GPU time
   (it waits), not launch work: GPU time ≥ 80% of the host's.
3. "thread_local" captures beside the poller on ROCm; "global" may
   raise.

### 2026-12-30 07:20-08:30 · Compose-ahead spike: read

Synthetic (`analysis/spike_synthetic.py`, 600-kernel graph; printed
summary, not saved):
- **Replay releases the GIL.** The counter ran at its idle rate (24.8M/s
  idle, 25.1M/s with the main thread looping on replay; 11.8M/s while the
  main thread ran Python). Prediction 1 met.
- **Replay is asynchronous here:** 0.76 ms of host time a call for
  19.6 ms of GPU work.
- **A spinning Python thread costs the main thread heavily:** beside the
  counter, host time in replay rose from 0.76 to 16.2 ms and the
  event-to-event GPU time from 19.6 to 32.2 ms (the main thread waits
  for the GIL after each release).
- **Capture beside a polling thread:** "thread_local" captured; "global"
  raised `hipErrorStreamCaptureInvalidated` (the poller's
  `hipErrorStreamCaptureUnsupported`). Prediction 3 met.

Real runs (one round, `mixed_ledger_fix` otherwise; `results/spike_*.json`):

| arm | host ms in replay | host ms between replays | GPU ms per replay (events) | step period ms |
|---|---|---|---|---|
| spike_timing | 8.7 | 17.9 | 23.6 | 26.6 |
| spike_capture (poller, thread_local) | 8.9 | 18.4 | 24.0 | 27.4 |

- **The step is close to GPU-bound.** The graph runs ~23.6 ms of the
  26.6 ms step (~89%); the host's composing already overlaps it, since
  replay returns before the graph is done. Prediction 2 was framed
  wrongly: the profile's "37% in replay" was the host's share, not the
  GPU's, and the GPU time is ~2.7x the host's time in the call. Composing
  ahead can save at most ~3 ms a step (~1.1x), under the plan's 1.3x
  decision rule.
- **thread_local capture holds in the real run** beside a poller
  (145,326 polls, no error, the loss unchanged in kind), at +0.8 ms a
  step.
- **spike_gil (counter in the real run): stopped by hand twice.** First
  with the counter running from the start: loading stalled for 45 min
  behind the spinner (moved aside as `spike_gil_stalled`). Then with the
  counter over replays 50-250 only: ~1 s a step under the counter
  against ~0.05 s without, stopped at the user's call after ~4 min
  (`spike_gil_stopped`; no JSON written). A pure spinner is not the
  planner (the planner_contention experiment measured a real planner
  thread at ~1.9 ms a step); the synthetic part already answers the
  GIL question.

Decision (by the plan's rule, with the user): compose ahead is not the
next speed step. The GPU time of the step is. The B survey fits a large
fixed GPU cost per step (25.9 ms at B 512, 27.5 at B 1,024): many small
kernels (18 head banks, the encoder). Next: time the step's GPU work by
kernel and bank (`plans/head_bank_dedup_options.md`, its first step),
before any deduplication.

## Results

All numbers from `results/` (generated by `analysis/summarize.py` and
`analysis/allocation.py`). One run per arm; diet loss is the mean
normalized VALIDATION loss over 152 dojos (1.0 = each dojo's
input-ignoring baseline); deck AUC 0.5 = chance. Figure:
`results/curves.png`.

**Quality** (`results/curves.csv`, final round; training wall time
excludes per-round evaluation):

| arm | steps | training wall (s) | diet loss | dojos below 1.0 | mean deck AUC |
|---|---|---|---|---|---|
| runway | 6,000 | 51.7 | 0.8930 | 112 | 0.6847 |
| runway_repeat | 6,000 | 42.8 | 0.8774 | 112 | 0.6840 |
| runway_seed1 | 6,000 | 45.7 | 0.8542 | 114 | 0.6729 |
| one_eager | 6,000 | 133.5 | 0.8691 | 113 | 0.6866 |
| runway_long | 15,000 | 108.9 | 0.7729 | 118 | 0.7447 |
| mixed_graph | 6,000 | 168.0 | **0.6426** | 129 | **0.8272** |
| mixed_graph, round 6 | 3,500 | 98.5 | 0.6864 | - | 0.7999 |
| mixed_graph, round 1 | 1,000 | 30.3 | 0.8213 | - | 0.6967 |
| runway_long_seed1 | 15,000 | 105.5 | 0.8444 | 102 | 0.7099 |
| mixed_graph_seed1 | 6,000 | 169.4 | 0.6432 | 129 | 0.8262 |
| mixed_graph_seed1, round 6 | 3,500 | 99.4 | 0.6906 | 133 | 0.7988 |

Noise band (`results/verdicts.md`): seed pair gap 0.0388, band 0.0549.

**Throughput** (`results/throughput.csv`, windows after the first):

| arm | ms/step | cards/s | examples graded/s | startup (s) | evaluation per round (s) |
|---|---|---|---|---|---|
| runway_repeat | 6.8 | 150,013 | 95,569 | 165 | 11.0 |
| runway_long | 7.0 | 146,286 | 93,421 | 166 | 11.1 |
| one_eager | 21.7 | 47,293 | 30,129 | 216 | 18.7 |
| mixed_graph | 27.5 | 37,207 | 22,506 | 220 | 17.9 |

M against `runway_repeat`: 0.25x steps/s, 0.25x cards/s, 0.24x examples
graded/s (the script's ratios against `runway`, which ran under memory
pressure, are 0.27-0.28x).

**Where the examples went** (`results/allocation_families.csv`,
`results/common_dojos.csv`): over 6,000 steps the runway graded 3.92M
examples and M 3.72M, in nearly the same family shares (decks 23.5% vs
23.8%, metric 56.8% vs 61.4%, other deck styles 6.1% vs 2.8%). The
runway trained only 133 of the 152 dojos (`runway_long` 144); M trained
all 152. The untrained dojos sit at 1.257 on the runway (a random head).
Over the 132 dojos every arm trained, the final diet loss is runway
0.8378, `runway_long` 0.7393, M 0.6140: the gap holds without them.

**Per family** (`results/families.csv`, final round): M is lowest in
every family: decks 0.972 (runway 1.112, runway_long 1.036), other deck
styles 0.725 (0.980, 0.859), self pairs 0.133 (0.542, 0.387), teacher
0.908 (1.114, 1.012), misfits 0.045 (0.389, 0.245), metric 0.600 (0.782,
0.659).

**Against the predictions:**
- P2 not met, as predicted, but worse than predicted: 0.25x, not 0.4x
  (the runway is faster than the dev benchmark measured).
- H supported, as predicted, by far more than predicted: M is 0.25
  below the runway at equal steps, about 4.5 noise bands.
- P1 **met, against the prediction**: M at 98.5 s (0.686) is below
  `runway_long`'s final round at 108.9 s (0.773) by 0.087, more than the
  band; M's round 1 at 30.3 s (0.821) is already below every runway
  endpoint.
- Check O: the prediction (match to float rounding) was wrong, because
  the runway itself is not deterministic; no harness bug is indicated.

## Conclusions

Concluded with the user on 2026-12-30 (the pilot verdicts below were
reviewed in conversation on 2026-12-29; the speed work's findings follow
them).

- **P (keep bar): met, through P1.** P1 met: at equal or less training
  wall time, mixed graph steps reach a lower diet loss (0.686 vs 0.773)
  and a higher deck AUC (0.800 vs 0.745) than the wall-matched runway;
  confirmed at seed 1 (0.691 vs 0.844). P2 not met: 0.24-0.25x on every
  throughput unit. Two seeds of M and of `runway_long`.
- **H: supported, for the mixed step as built.** 0.643 vs 0.893 at
  6,000 steps with about the same examples graded (3.72M vs 3.92M) in
  about the same family shares. Not separated: every head updating
  every step, shares of B per dojo, the summed loss with one clip, and
  coverage (the runway never reached 19 dojos; the gap holds without
  them).
- **O: no harness bug indicated;** the runway is not deterministic at a
  fixed seed on this config, so the tolerance rule's premise failed.

Speed work recorded here after the pilot (engineering, not part of the
aim; see the Log):
- **Profile (B 1,024, mixed graph):** host time a step ~28 ms:
  composing 43%, the host inside graph replay 37%, the ledger ~11%,
  finish and copy ~5%.
- **Batch size:** B 1,024 and 2,048 tie on loss against wall time; B
  4,096 is worst (and spills past device memory at round end while the
  graph pool is held). B 1,024 stays the default.
- **Vectorized ledger (13b9e24):** the loss is unchanged; about 1.2-1.8
  ms a step faster, at the edge of resolution.
- **Compose-ahead spike (2026-12-30):** the step is close to GPU-bound
  (the graph runs ~23.6 ms of a 26.6 ms step), so composing ahead saves
  at most ~3 ms; `plans/compose_ahead.md` is on hold. Replay releases
  the GIL, and on ROCm a graph captures beside a polling thread in
  `capture_error_mode="thread_local"` (not in "global").

Promoted:
- `src/training/TODO.md`, "Mixed steps: speed work": the GPU profile by
  kernel and head bank (next GPU task), the compose-ahead hold, the
  runway one-dojo ledger check, the VRAM probe's large-B gap.
- `experiments/TODO.md`: why mixed steps learn more per step (five
  variants).
- `plans/head_bank_dedup_options.md`: fewer head banks (low, medium,
  high).
- Memory `step-trainer-decisions`: the keep bar is met (the user's call on keeping the refactor stands).


## Open questions
