# Step program parity: is the new training harness comparable to the runway?

**Status:** running
**Dates:** 2026-12-29 -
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

## Results

## Conclusions

## Open questions
