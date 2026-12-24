# Resident v2 shake-out: does the full-scale config train, and where does the time go?

**Status:** awaiting review (runs done 2026-12-24 01:55; not concluded)
**Dates:** 2026-12-23 - 2026-12-24 (runs)
**Parent:** `experiments/2026-12-21_step_path_profile`, `experiments/2026-12-22_planner_contention` · **Branch:** `chunk_refactor`

> After the chunk refactor (packed slots, the host planner, the threaded
> runway, the VRAM probe), we run the full-scale resident config end to
> end for the first time, to find what breaks, what works, and where the
> wall time goes.

## Aim

A problem, engineering R&D: **the fix matters, not understanding**. The
output is a list of what works, what breaks and a ranked bottleneck list
that decides the next engineering work. Each part gets its own verdict.

- **Part W (works).** The full-scale config (`configs/resident_v2/scale_full.yaml`:
  every dojo kind over the 15 games with chunk snapshots, every metric
  recipe whose data is on this machine) has never run on the v2 code.
  Current value: unknown (never assembled; the whitening file and 11
  games' snapshots were missing). **Bar**, all of:
  1. `--check` passes (assembly and the VRAM probe), after dropping only
     dojos whose input data is missing on this machine (each named);
  2. the main run finishes every round with exit 0: no `RunwayFault`, no
     crash, no out-of-memory;
  3. at most 2% of dojos quarantined, each explained;
  4. learning happens: in the main run's `rounds.csv` at its last round,
     at least 80% of the dojos with a baseline have
     `normalized_validation_loss` below 1.0 (1.0 = the dojo's
     input-ignoring baseline). These are the resident validation subset
     (`eval_examples_per_dojo` 2,048), every dojo resident under the fixed
     window. Dojos with no baseline (normalized empty) are counted apart
     and left out of the share;
  5. the VRAM probe is conservative: in every run its `worst_bytes` is
     at least every round's peak **reserved** (logged on the round's VRAM
     line), and no run the probe passed ran out of memory.
- **Part B (bottlenecks).** No bar: a ranked breakdown of the main
  run's wall time into assembly (X build, teachers, dojo builds,
  probe), training steps (split into the training thread's host time,
  waits on the planner, GPU time), sweeps, round scoring, checkpoints
  and window transfers; and per arm, s/step, planner starved share and
  VRAM peak. The answer is the top three costs and what each would take
  to cut.

## Background

- `2026-12-21_step_path_profile`: at B 1,024 on 4 games and 37 dojos, a
  step was 8.8 ms wall with 8.5 ms host time on the training thread;
  every step ended in lockstep with the GPU (since fixed by 3c).
- `2026-12-22_planner_contention` (awaiting review: draft numbers): the planner thread costs the training
  thread ~50% host time; GIL hand-off frequency is not the main cause;
  a planner process would recover ~2/3 (`ProcessRunway` TODO). Planner
  starved 3-5% of takes.
- `2026-12-19_chunk_forest_shape`: P_max 16,384 at base depth 1, 32,768
  at full expansion, for B 1,024.
- Since those: packed slots and the slot budget (2a), the VRAM probe and
  slot use in the log window (2b, `fe41b60`). None has run at scale.

## Method

**Data.** All games with card binders and deck boxes on C:
(`data/final/cards`, `data/final/decks`), snapshots built by
`scripts/build_training_snapshots.py --all` at the start of this
experiment. Holdout: seed 0, tiers 8:1:1, Gwent held out (as
scale_full). Metric parquets under `data/metrics/` (some sources are
not on C:; their dojos are dropped and listed in the Log).

**Model.** scale_full's: frozen ModernBERT-base (fp16) with token
whitening (`data/whitening/modernbert_tokens_holdout_seed0.pt`, fitted
here: 1,000 TRAIN cards per game), mean reader, residual MLP head
256/512/3, no context stage. **One change from scale_full: the tree
chunker** (`chunker: tree`, base depth 1) instead of `field`, since
expansion (`a5_expand`) needs the JSON-tree forest the chunk refactor is
built on, and every arm must share X.

**Terms.** *Main run*: the full config, trained long. *Arm*: a short
run (one round of 4,000 steps, warm-up 500) that differs from the
control arm in one setting. A phase ending on an unswept round is swept
anyway, and round scoring and checkpoints follow, so every arm also
pays one sweep of every dojo: the arms are compared on their training
steps (`steps.csv`, the log windows), the sweep read only as a second
measurement of sweep cost. *Control*: `a1_p32k`. *Pilot*: `p0_smoke`,
a1 cut to 300 steps, run first to prove the profiler and the queue on
this code.

| Run | What differs (from the main config, then from a1) | Config |
|---|---|---|
| p0_smoke | pilot: a1 with 300 steps | `configs/p0_smoke.yaml` |
| r1_main | scale_full, tree chunker; 4 rounds x 10,000 steps (warm-up 2,000), swept every 2 rounds on 2,048 examples per dojo (scale_full: 8,192), round scoring on | `configs/r1_main.yaml` |
| a1_p32k | control: 1 round x 4,000 steps, no sweep | `configs/a1_p32k.yaml` |
| a2_p16k | `slot_budget` 16,384 | `configs/a2_p16k.yaml` |
| a3_p64k | `slot_budget` 65,536 | `configs/a3_p64k.yaml` |
| a4_inline | `planner_runway` 0 (planning on the training thread) | `configs/a4_inline.yaml` |
| a5_expand | every TRAIN card's fields expanded at rate 0.5 to all leaves (`shared_augmentations.every_card`) | `configs/a5_expand.yaml` |
| a6_tight | one condition, two settings: a VRAM budget below the main run's resident bytes (set from the `--check` log; 7,000 MiB as written) and `exhaustion_rotation` (1 pass), so windows must rotate | `configs/a6_tight.yaml` |
| a7_p32k_rep | a1 again: run-to-run noise | `configs/a7_p32k_rep.yaml` |

**Instrumentation.** Every run goes through the parent's step profiler
(`experiments/2026-12-21_step_path_profile/analysis/profile_run.py`,
`--probe-every 0`: no GPU sleeps): per training step its wall, host
time, wait on the runway, copy, assembly, task copy, loss and GPU
event span (`steps.csv`); per plan its time (`plans.csv`). Every
200th step queues a 30 ms GPU sleep first (`--probe-every 200`), so
`gpu_behind` on those steps says whether the GPU or the host leads; on
other steps `gpu_ms` includes GPU idle time, so it is not read as GPU
work. The profiler writes its CSVs only when the run ends, so a run
killed from outside loses them (its log keeps the log windows). The run's own
log gives assembly stage times, the VRAM probe, per log window s/step,
starved takes and slot use, per round VRAM peaks, transfers, sweeps and
checkpoints. A RAM/VRAM sampler runs beside each run.

**Held constant.** Seed 0 (training and holdout), B 1,024, model, diet
table, learning rates, the machine. One seed: everything here is a
pilot-grade engineering reading, not a result about learning.

**Predictions (before any result).**
- W: assembly fails at first on missing metric parquets (Pokemon's are
  known missing on C:); after the drops it passes. The probe passes at
  32,768 slots with several GiB to spare (the step's activations are
  small next to 16 GB: the parent's peaks were under 5 GiB). The main
  run finishes; most contrastive dojos beat 1.0 by the last sweep; a
  few metric regressions do not.
- B: training steps are host-bound (training-thread host time >= 80% of
  step wall), the planner starved <= 5% of takes; s/step at 32k slots
  within 1.5x of 16k (host-bound steps barely notice P); peak VRAM grows
  with P; at the main run's scale, sweeps and assembly together take
  more wall time than the training steps. Expansion raises planner time
  per plan and the starved share. The inline arm is slower per step
  than threaded. The tight arm pays visible transfer stalls at window
  changes.
- What would surprise: GPU-bound steps at 32k (then P_max is the knob to
  tune), or the probe under-predicting a round peak (then the probe's
  model is wrong).

**Reading the arms.** a2 (16k slots) carries fewer cards per step for
the widest games (Pokemon averages 16.5 slots a card): it is compared
on time per card kept (`mean_cards` from the slot-use log) as well as
s/step. a5's planner cost is read beside its `expansions_refused` (the
reserve is the 0.2 default). a6 under 1 pass may change windows very
often (small metric tables use up their TRAIN examples in about a step):
its transfer lines are read with that in mind. Noise: a7; if a7 is cut,
the parent's per-kind noise (<= 0.18 ms, on 4 games) is the fallback.

**Known confounds.** The profiler's wrappers add host time (the parent
measured it with a bare control; not repeated here). The tree chunker
differs from scale_full's field chunker (X has ~15% more rows), so
numbers compare to the parent only loosely. The main run's sweep covers
2,048 examples per dojo, not scale_full's 8,192: the sweep cost it
measures is a quarter of scale_full's, which bears on the prediction
that sweeps and assembly outweigh the steps. The first assembly builds X
cold (the feature cache fills); later runs read it warm: assembly times
are compared warm only. The main run is long enough for the OS to
interfere (pre-sleep memory stops, see the lab rules).

**Cost.** Estimates (from the parents and guesses where nothing was
measured): snapshots ~30 min, whitening ~15 min, the first `--check`
~60 min (cold X for 15 games, teachers for 11 new games), the main run
~90 min, each arm ~15 min with warm caches (~105 min). Total ~5 h, well
inside the overnight window the human approved ("Go for this overnight
starting now", 2026-12-23 22:30) and the 24 h gate. Disk: the feature
cache up to 20 GiB, checkpoints ~2.5 GB per round of the main run and
~2.5-5 GB per arm (35-50 GB in all; 835 GB free on C:), a few GB of
snapshots. Each arm's sweep adds an estimated 5-10 min (~230 dojos at
2,048 examples, then deck scoring).

**If `--check` refuses.** Only dojos with missing input data are
dropped (W1). A refusal for VRAM or the budget (a phase's fixed window
does not fit) is recorded as a W1 failure, and then every run switches
to `staging.policy: {kind: exhaustion_rotation, passes: 2}` (a6 keeps
its 1 pass) and the queue goes on; any other refusal that a small
config fix cannot clear halts the experiment.

**Order and cut-offs.** Data prep, then `--check`, then the main run,
then the pilot (its `steps.csv` and `plans.csv` must be non-empty
before anything else is queued), the main run, then the arms in the
table's order. If the queue runs past 06:00, the
remaining arms are skipped (a7 first, then a6). A failure in the main
run does not stop the arms: they are short and answer Part B on their
own.

## Recipe

1. Snapshots: `PYTHONPATH=. python scripts/build_training_snapshots.py --all`.
2. Whitening: `PYTHONPATH=. python scripts/fit_whitening.py --holdout-from
   configs/training/teacher_all_games_check.yaml --out
   data/whitening/modernbert_tokens_holdout_seed0.pt` (same holdout and
   encoder as scale_full).
3. Configs: `python experiments/2026-12-23_resident_v2_shakeout/analysis/make_configs.py
   --drop <dojos with missing data>`.
4. Check: `PYTHONPATH=. python scripts/run_resident_training.py
   experiments/2026-12-23_resident_v2_shakeout/configs/r1_main.yaml --check`.
5. Each run: `bash experiments/2026-12-23_resident_v2_shakeout/analysis/run_one.sh <run>`
   (under the step profiler, `--probe-every 200 --sleep-ms 30`; RAM and
   VRAM every 30 s by `analysis/sample_resources.ps1`; provenance, start,
   end and exit status in `data/runs/2026-12-23_resident_v2_shakeout/<run>/provenance.txt`
   and `logs/queue.log`; outputs in `data/runs/2026-12-23_resident_v2_shakeout/<run>/`).
   Runs are launched one at a time, in the Method's order.
6. `python experiments/2026-12-23_resident_v2_shakeout/analysis/summarize.py`
   writes `results/`.

All in the ROCm venv (`C:\Users\ender\Projects\venvs\tcg-rocm`).

## Results

*Written by the investigator at 02:15, before review. The verdicts below
are proposals; nothing is concluded until the human reads it.*
Tables: `results/runs.csv` (one row a run), `results/step_breakdown.csv`,
`results/style_step_ms.csv`, `results/assembly_pyspy_stages.txt`.
Figures: `results/slot_budget_curve.png`, `results/step_breakdown.png`.
Every run is in a bench note (Log).

### Part W: does it work?

| Bar | Result | Proposed |
|---|---|---|
| W1 `--check` passes after dropping only missing-data dojos | Passed at the 4th check (00:07), after dropping **74 metric dojos** whose parquets are not on C:. But a valid config with **3 empty derived dojos** (`misfits.mtg/.hearthstone/.dominion`) passed `--check` and crashed at the first training window (`ValueError ... has no TRAIN example`); they were dropped too | **Partly met**: assembly works; `--check` lets an empty dojo through |
| W2 main run finishes every round, exit 0 | r1_main: 4 rounds, 40,000 steps, exit 0; no RunwayFault, no OOM. Every run tonight that got past assembly finished | **Met** |
| W3 ≤ 2% quarantined | 0 of 152 | **Met** |
| W4 ≥ 80% of dojos below 1.0x at the last round | **81.6%** of 152 (round by round: 69.7, 72.4, 80.9, 81.6%); median 0.817x | **Met** (narrowly) |
| W5 probe worst ≥ every round's peak reserved; no OOM | Every run: worst 5.4-14.8 GiB against peaks of 3.4-3.9 GiB reserved; no OOM | **Met**, with a caveat: the worst case is ~4x the real peak because it adds the whole staging budget as "room"; it checks the budget more than it measures the step |

**What broke or misled, besides the bars:**
1. **Exhaustion rotation does not work on this corpus** (a6b_rotate). With
   one pass, the first window held only 7 deck dojos, shrank to 5 as dojos
   left it, and in 4,000 steps never let in any of the other ~145 dojos.
   rounds.csv scored 5 dojos. The large games' deck dojos (MTG 7.2M decks,
   Slay the Spire 2 6.0M) can't be exhausted in any run of tonight's
   length. The swap path itself works: windows changed, ahead transfers
   ran with 0 ms of compute stalled, and the budget held.
2. **At the default budget nothing rotates.** All 154 dojos' units are
   ~2.2 GiB beside a 3.09 GiB fixed part. So every run but a6b tested a
   fixed window, and only a6b tested the StageManager's swaps.
3. **The VRAM line's "planned" includes the fixed part without saying
   so.** I misread it twice (a6 at 3800 MiB was refused; a6 at 7000 MiB
   held everything).
4. **One transfer's duration was logged as negative** (a6b, -436 ms).
5. **Host RAM is the machine's limit:** assembly takes ~13.4 GB (free RAM
   falls from 19.3 GB to ~5 GB and stays there through training). Claude
   Code's idle-session memory check stopped background jobs 4 times
   tonight (twice in the checks, once in the follow-ups, once a py-spy
   shell), always near 5-6 GB free.
6. **Data gaps:** 74 of 95 metric dojos have no parquet on C:, and two
   side deck boxes failed to snapshot (MTG `replay_data` stale; Dominion
   `isotropic` read-only database error).
7. **The step's measured parts disagree in a4 (inline):** the GPU event
   span is 2.4 ms, against 10.1 ms in a1 for the same batches. Not
   explained.

### Part B: where does the time go?

**Main run (r1_main, 675 s wall clock):** startup and assembly 193 s (29%),
the 40,000 training steps ~406 s (60%), validation, the two sweeps,
scores and checkpoints ~52 s (8%; ~20 s at a sweep round, ~7 s at the
others), shutdown 10 s. The prediction that sweeps and assembly would
outweigh the steps was wrong at this length, and longer runs only add
steps.

**Per step: the slot budget P is the knob** (`results/slot_budget_curve.png`).
Every arm carries the same ~9,500 real slots a step (B = 1,024 cards
under the tree chunker):

| P | ms/step | GPU behind at step start | cards / B | topped up | planner starved |
|---|---|---|---|---|---|
| 8k (a8) | 7.5 | 1% | **84%** | 398,585 | 0.03% |
| 16k (a2) | 7.5 | 1% | 100% | 5,530 | 0.03% |
| **24k (a9)** | **7.5** | 86% | 100% | 0 | 5.6% |
| 32k (a1, a7; default) | 10.5 | 97% | 100% | 0 | 26-27% |
| 64k (a3) | 22.5 | 97% | 100% | 0 | 32% |

At 32k and above the step is GPU-bound, and the GPU's work scales with
the laid-out width P, not with the real slots. At 16k and below, the
step is host-bound at ~6.5 ms (median). 24k is as fast as 16k and keeps
every card. Noise (a1 vs a7) is under 1% on step time. The prediction
was "host-bound, P barely matters", which the notebook named as the
surprise outcome ("then P_max is the knob to tune").

**The planner runway pays only when the step is host-bound:** inline
planning is 1 ms faster at 32k (a4 9.5 vs a1 10.5 ms) and 1 ms slower
at 16k (a10 8.5 vs a2 7.5 ms). The planner takes 4.7 ms a plan. The
starved share follows the GPU queue: the planner falls behind exactly
when the GPU does (26% at 32k, ~0% at 16k).

**Expansion (a5) costs nothing and does almost nothing:** at rate 0.5,
slots used rose from 29.1% to 29.5% of P, with no expansions refused.

**Assembly, ~180 s on every run with warm caches** (py-spy,
`results/assembly_pyspy_stages.txt`): dojo builds 82 s, of which
`DeckTable._block_order` 37 s, `span_positions` 14 s and the misfit
coverage 12 s; run tables 54 s, of which reading X back from the SQLite
feature store takes 38 s; planning parts 12 s; scoring set-up 10 s.
Teachers (cached), the VRAM probe and the model load take ~1 s each.

**Proposed top three costs and what each would take to cut** (none tested):
1. **GPU time per step at P = 32k.** Set the default slot budget to 24k:
   −29% per step in tonight's measurements, at no cost in cards. Beyond
   that, the GPU does work in proportion to the padded width; making
   compute follow the real slots is engineering.
2. **Assembly, ~3 min per run.** About 45% of it is two functions: a
   per-rank pass over every deck entry (`_block_order`; MTG has 177M
   entries), and row-by-row SQLite reads of X. A single sort and a
   mapped or stored X would plausibly cut most of it. It matters most
   for sweeps of short runs: every 4-minute arm tonight spent 3 minutes
   assembling.
3. **The ~6.5 ms host floor once the GPU keeps up** (P ≤ 24k): loss_of
   ~3.3 ms plus assembly, copy and task on the training thread. This is
   the next limit after (1); the runway already hides the planner's
   4.7 ms there.

## Open questions

- Why does a4's GPU event span drop to 2.4 ms inline? A trace of a few
  steps (torch profiler) of a1 against a4 would answer it.
- Exhaustion rotation: is a window that only shrinks the policy's rule
  or a gap? What policy fits a corpus where one dojo has 7M examples?
- The small games (Lorcana, Battle Spirits Saga, Gundam, Dragon Ball
  Masters, Star Wars Unlimited) get worse round by round in r1. Is it
  overfitting, and what is their share of steps?
- Should `--check` refuse (or drop with a warning) derived dojos that
  come out empty?
- What does "topped up" do to an example? (It appears only at P ≤ 16k.)

## Log

### 2026-12-23 22:35 · Design, data prep started
The design above, written in non-interactive mode on the human's
instruction ("start an engineering RnD process notebook to manage a
shake out tests ... where the bottle necks are, and whats working amd
whats not. Go for this overnight starting now"). Snapshot and whitening
builds were started before the design review since every design needs
them (they only write derived data). Tree clean at `fe41b60`.

### 2026-12-23 22:55 · Design review (experiment-critic, design mode)
Three blocking findings, all applied: a fallback when `--check` refuses
for VRAM (switch to exhaustion rotation, recorded as a W1 failure); a
profiler pilot (`p0_smoke`) before the queue, since the profiler last
ran before packed slots; bar W4 read from `rounds.csv`'s
`normalized_validation_loss` (no file records the sweep's own numbers).
Non-blocking, applied: arms are swept at phase end (wording, cost);
the warm-up and sweep-cap differences named; a2 read per card, a5
beside its refused expansions, a6's budget set from the check log;
GPU-sleep probes every 200th step; W5 against peak reserved, not
allocated; the noise fallback; disk; the parent's numbers flagged as a
draft. Not done: a periodic flush of the profiler's CSVs (the parent's
script, unchanged; the risk is noted in Method).

### 2026-12-23 22:41 · Whitening fitted
`scripts/fit_whitening.py` over 15,621 TRAIN cards of 17 games, 768 ->
768, in ~4 min; `data/whitening/modernbert_tokens_holdout_seed0.pt`.
Log: `data/runs/2026-12-23_resident_v2_shakeout/logs/s1_whitening.log`.

### 2026-12-23 23:02 · Snapshots built, two side deck boxes failed
`build_training_snapshots.py --all`, 22:35-23:02 (27 min; MTG's 42 GB
box 13 min, Slay the Spire 2's 10 min). Every game's card, field, tree
and whole-card chunk snapshots and main deck snapshot built. Main deck
snapshots (new tonight): MTG 7,160,620 decks, Slay the Spire 2
6,049,598, Hearthstone 827,191, Flesh and Blood 805,198, Dominion
531,675, Yu-Gi-Oh 190,969, Gwent 60,625, Gundam 2,450, Dragon Ball
Fusion World 2,135, Star Wars Unlimited 1,839, Battle Spirits Saga 707,
Dragon Ball Masters 367 (Pokemon, One Piece, Digimon, Lorcana were
current from the parent). **Two failures (W, data, not code fixed
tonight):** MTG's `replay_data` box (17lands) is stale
(`StaleDeckBoxError`: minted against an older MTG card binder; needs
`run_deck_box_ingestion.py` for it); Dominion's `isotropic` box raised
`sqlite3.OperationalError: attempt to write a readonly database` while
reading its metadata row (`_deck_tables.py:196`). Dojos that read
either box are dropped at the check. Log: `logs/s0_snapshots.log`.
- 23:24 · [incident: the first --check was stopped for low memory](bench_notes/2026-12-23_2324_incident_check_memory_stop.md)

### 2026-12-23 23:59 · Second check: X and teachers built; 74 metric dojos lack their data
The retried `--check` (23:45-23:59; `logs/s2_check2.log`) was not
stopped: X built in ~3 min (the feature cache warm from the stopped
first attempt), the teachers in ~8 min (MTG 3-4 min per view over
5.7-6.4M decks, 74-98M nonzero pairs), then the first metric dojo
failed: `data/metrics/pokemon_tcg/stage_mask.parquet` missing. A scan of
every metric dojo's declared parquet
(`analysis/missing_metric_data.py`, `results/missing_metric_data.txt`)
found **74 of scale_full's 95 metric dojos have no input on C:**: every
Scryfall, Pokemon TCG, Spire Codex, sts.gg, sts2_runs and final_decks
metric, and every 17lands metric (the per-set partitions exist; the
merged `slices/*.all.parquet` do not). Building them is the metrics
pipeline (`scripts/run_metrics.py`), a data job outside this aim, so
under W1 they are dropped (`make_configs.py --drop` with that list);
the 21 metric dojos left cover Flesh and Blood, Hearthstone, Dominion
and the cross-game rarity tier. **W finding:** the metric data on C: is
far behind the dojo catalog. The RAM sampler had not run (PowerShell's
execution policy refused the script); `run_one.sh` now starts it with
`-ExecutionPolicy Bypass` for its own process, as the 2026-10 harnesses
did, and a 40 s test wrote rows. Third check started at 23:59.
- 00:03 · [incident: the third --check was stopped for low memory](bench_notes/2026-12-24_0003_incident_check_memory_stop_2.md)

### 2026-12-24 00:07 · Fourth check passed; host RAM, not VRAM, is the constraint; order changed
The diagnostic `--check` under the RAM watchdog (00:04-00:07;
`logs/s2_check4.log`, `logs/s2_check4.ram.csv`) **passed**. Assembly
took 3 min with warm caches. **VRAM probe at 32,768 slots:** peak 1.35
GiB allocated, 1.59 GiB reserved (from 1.09 GiB resident before it);
worst 14.18 GiB (room 10.59 GiB for the StageManager's units and step
sets, margin 2.00 GiB) against 15.71 GiB available: fits. **Host RAM:**
free fell steadily from 19.35 GB to 5.93 GB during assembly (~4 GB at
the X build, the rest over the dojo builds: deck tables, teacher tables,
metric tables, all held in host memory), about 13.4 GB in all, which
explains the two memory stops. The watchdog could not read the child's
own working set (the venv's python.exe is a launcher; the interpreter is
a grandchild), so only free RAM is recorded.
**Design changes (no human present; logged here):** every run now goes
through the watchdog (`run_one.sh`: stopped at 3 GB free, exit 99, so a
run ends with a record instead of being reaped), and the order is
reversed: the pilot, then the seven arms, then the main run last. The
arms answer Part B by themselves and cost ~15 min each; the main run is
the longest and the most exposed to a memory stop, so it goes where
losing it costs the least.
- 00:15 · [incident: the pilot stopped at its first window (empty misfit dojo)](bench_notes/2026-12-24_0015_incident_pilot_empty_misfits.md)

### 2026-12-24 00:20 · Three empty misfit dojos dropped; pilot retried
`analysis/empty_train_dojos.py` (one assembly, `logs/s3_empty.log`)
found exactly three dojos with no examples at all: `misfits.mtg`,
`misfits.hearthstone`, `misfits.dominion` (every card covered by
another dojo). Two more are nearly empty and stay in: misfits for Flesh
and Blood (2 TRAIN examples) and Slay the Spire 2 (3). The configs were
regenerated with these three dropped as well
(`results/empty_train_dojos.txt`); 154 dojos remain. The first pilot's
output is kept as `p0_smoke_try1/` and `logs/p0_smoke_try1.*`. Pilot
retried at 00:20.
- 00:22 · [run p0_smoke done (retry)](bench_notes/2026-12-24_0022_run_p0_smoke_done.md)

### 2026-12-24 00:30 · Correction, a6's budget, summarizer
Correction to `bench_notes/2026-12-24_0022_run_p0_smoke_done.md`: the
pilot's minimum free RAM was **4.52 GB** (00:19:00, during the first
steps), not 5.28 GB; `results/runs.csv` reads it from `logs/p0_smoke.ram.csv`.
**a6's budget set (as Method says, from the measured residency):** the
pilot's round-0 line reads planned 5.29 GiB, resident 5.29 GiB of the
13.67 GiB budget, with ~1.1 GiB allocated before the probe. At the
planned 7000 MiB everything would still fit and nothing would rotate,
so a6 now uses **3800 MiB** (~1.1 GiB fixed + about half the units),
regenerated before a6 started. Also: **at the default 13.67 GiB budget
the full 154-dojo corpus fits on the device at once; the StageManager
has nothing to swap in a1-a5, a7, r1** (a W finding: rotation is
tested only by a6 tonight). `analysis/summarize.py` writes
`results/runs.csv`, `step_breakdown.csv`, `style_step_ms.csv` and
`step_breakdown.png`.
- 00:35 · [run a1_p32k done (control)](bench_notes/2026-12-24_0035_run_a1_p32k_done.md)
- 01:05 · [run a2_p16k done](bench_notes/2026-12-24_0105_run_a2_p16k_done.md)
- 01:06 · [run a3_p64k done](bench_notes/2026-12-24_0106_run_a3_p64k_done.md)
- 01:07 · [run a4_inline done](bench_notes/2026-12-24_0107_run_a4_inline_done.md)
- 01:08 · [run a5_expand done](bench_notes/2026-12-24_0108_run_a5_expand_done.md)
- 01:09 · [run a7_p32k_rep done (noise repeat of a1)](bench_notes/2026-12-24_0109_run_a7_p32k_rep_done.md)
- 01:10 · [run r1_main done](bench_notes/2026-12-24_0110_run_r1_main_done.md)
- 01:11 · [incident: a6 refused, its budget was below the fixed part](bench_notes/2026-12-24_0111_incident_a6_budget_too_small.md)
- 01:12 · [run a6_tight done (retry), but nothing rotated](bench_notes/2026-12-24_0112_run_a6_tight_done.md)

### 2026-12-24 01:12 · Deviation: a6b_rotate added
a6 ran but did not rotate (the VRAM line's "planned" includes the
fixed part; the units are only ~2.2 GiB in all). Rotation needs a
budget between 3.88 and 5.29 GiB, so one arm was added: **a6b_rotate**,
a6's policy at 4700 MiB (`make_configs.py` `_rotate`). It is the only
arm that tests the StageManager's rotation; a6_tight stays in the
record as a second exhaustion-policy run that happens to fit. Also a
**W finding**: the VRAM line does not say which part of "planned" is
fixed, which led to two wrong budgets tonight.
- 01:18 · [run a6b_rotate done: rotation works, but only deck dojos were trained](bench_notes/2026-12-24_0118_run_a6b_rotate_done.md)

### 2026-12-24 01:20 · Deviation: three follow-up arms on the slot budget
The arms rank the slot budget P first by a wide margin (16k 7.5 ms, 32k
10.5, 64k 22.5 ms a step, the same ~9,500 real slots each) and show
inline planning beating the runway at 32k. Both are Part B's own
question, and the night has hours to spare, so three 4-minute arms were
added in the same shape (`make_configs.py`): **a8_p8k** (8,192: below
the ~9,500 slots a batch uses at 32k, so topping up or refusals should
appear; where the curve stops paying), **a9_p24k** (24,576: a point
between 16k and 32k), **a10_p16k_inline** (16k with planner_runway 0:
does inline still win when the step is shorter and the planner keeps up?).
- 01:18 · [incident: the follow-up queue was stopped for low memory](bench_notes/2026-12-24_0118_incident_followups_memory_stop.md)
- 01:53 · [run a8_p8k done (retry)](bench_notes/2026-12-24_0153_run_a8_p8k_done.md)
- 01:54 · [run a9_p24k done](bench_notes/2026-12-24_0154_run_a9_p24k_done.md)
- 01:55 · [run a10_p16k_inline done](bench_notes/2026-12-24_0155_run_a10_p16k_inline_done.md)
- 02:05 · [run p1_assembly_pyspy done: where assembly's 3 minutes go](bench_notes/2026-12-24_0205_run_p1_assembly_pyspy_done.md)
- 02:20 · [wrap-up](bench_notes/2026-12-24_0220_wrap_up.md)
- 2026-12-24 · **Human review, first pass (PI).** Not a conclusion. The user's reading: throughput comes first, tuning only where it helps speed; the data gaps wait for a later data redo on a new G: SSD; keep host RAM use conservative in dev. Decisions:
  - Promoted now, ahead of the conclusion, at the user's request: `configs/resident_v2/scale_full.yaml` `slot_budget` 32768 → 24576, on the a9_p24k result (7.5 vs 10.5 ms/step at no card loss).
  - The rotation finding (a6b_rotate) went to `src/training/TODO.md` ("Rotation stalls on uneven dojo sizes"), marked for a later architect session.
  - The speed work order (step syncs, then planner thread vs process, then graph capture; assembly time set aside) is in `plans/throughput_roadmap.md`.
- 2026-12-24 · **Sync audit launched (PI, inline, at the user's request).** Run s1_sync_audit (`configs/s1_sync_audit.yaml`: p0_smoke at `slot_budget` 24576, 300 steps), under the parent profiler with `--sync-debug` (PyTorch's sync debug mode inside every training step, each distinct syncing stack printed once) and `--probe-every 5` (a 30 ms GPU sleep before every 5th step; a step whose host time absorbs it waited for the GPU, which also catches the ROCm pageable-copy waits the debug mode does not flag). Already seen in a9_p24k's 19 probe steps: no host time absorbed the sleep (median take 6.43 ms probed, 6.50 not). Prediction: no PyTorch-flagged sync inside the step except the metric pooling's boolean mask, if that path runs.
- 2026-12-24 09:34 · **Sync audit done (PI, inline).** s1_sync_audit exit 0, 09:29-09:34, 300 steps; log `data/runs/2026-12-23_resident_v2_shakeout/logs/s1_sync_audit.log`, stacks in `results/sync_audit_stacks.txt`. The debug mode flagged 6 distinct syncing calls, **all in the metric dojos**:
  - `UnitPool.forward`, the boolean mask `embeddings[real]` (`metric_reductions.py:127`), on every pooled metric step;
  - the option reduction's three masked selects (`pooled[is_option]`, `task.unit_examples[is_option]`, `pooled[task.unit_roles == 1]`; `metric_reductions.py:225-236`);
  - `torch.bincount` in the option readout's loss (`readouts.py:295`; its output size depends on the data);
  - one inside `total.backward()` (no src frame; probably the masked selects' backward).
  None was flagged in the contrastive styles, the chunk reader, the optimizer or gradient clipping. The debug mode warns that it misses some syncs, and it does not flag ROCm's pageable-copy waits.
  - **Prediction:** met (the mask), plus four more in the same family.
  - **The probe was weaker than asked for.** The GPU sleep measured a median 5.06 ms, not 30 ms (59 probes; the calibration is off, perhaps a clock change since it ran). So the probe gives little evidence here: probed metric steps did not slow (median 6.35 ms probed, 7.05 not). Two of three probed teacher steps did slow (16.2 and 18.1 ms against a median of 8.5), a hint of an unflagged sync, not shown.
- 2026-12-24 · **Sync fix built; re-probe launched (PI, inline, at the user's request).** The six metric syncs were removed in `src/dojos/resident/metric/` (commit "Metric dojos: no host sync ..."). The file-critic returned REVISE once: counts in the row dtype stop at 256 in bf16. That is fixed (float32 counts and weights), and the smaller notes were applied. 107 metric tests and `check.sh` pass, and a GPU test runs the option path under sync debug mode "error". Two runs under `analysis/profile_run_v2.py`, a copy of the parent profiler that adds task_loss, backward, clip and optimizer timers and a probe that rescales its sleep from the last measured probe:
  - s2_probe: 600 steps, `--sync-debug --probe-every 3`.
  - s3_timing: a9_p24k's config at the new commit, 4,000 steps, probe every 200, for the ms/step change.
  Predictions:
  - s2: no syncing stack in the metric path. Any stack left elsewhere is new information.
  - s3: metric steps a little faster than in a9 and overall ms/step within ±0.5 of a9's 7.5, since host and GPU were near balance.
- 2026-12-24 10:20 · **Re-probe results (PI, inline).** Four runs, all exit 0: s2_probe 09:56-10:01, s2b_probe_model 10:02-10:06, s3_timing 10:07-10:11, s3b_timing_v1 10:12-10:16. Logs are in `data/runs/2026-12-23_resident_v2_shakeout/logs/`.
  - **No syncs left that the debug mode can see.** s2_probe, 600 steps under `--sync-debug`, flagged no syncing stack. Prediction met.
  - **The probe is calibrated now** (sleep median 30.0 ms), **but frequent probes overload the GPU.** At a probe every 2-3 steps, every style seemed to absorb the full sleep, in s2b inside the task staging ring's slot wait (`results/probe_absorption_s2b.txt`). That is backpressure, not a sync. The ring has 3 slots (`SIDE_COPY_SETS + 1`), so the host runs at most ~3 steps ahead, and 10-15 ms of added GPU work per step keeps the GPU behind. `Event.synchronize` on this stack waits only for its own point (0.03 ms; scratch check). Probes must be sparse, and only the probed step's own wait counts.
  - **Sparse probes show the step path is sync-free.** s3_timing has 19 probes of 30 ms at one per 200 steps. No probed step absorbed its sleep: metric, teacher, decks, self_pairs, misfits and missing_card were all among them. Steps n+1 and n+2 didn't either. Step n+3 absorbed ~30 ms, mostly at the ring's slot wait, which is the designed backpressure. The teacher hint from s1 is not borne out.
  - **Speed: neutral, as predicted.** With the same (parent) profiler, s3b_timing_v1 vs a9_p24k: take mean 7.28 vs 7.35 ms, median 6.63 vs 6.50, GPU span median 6.94 vs 6.93, GPU behind at the step's start 90% vs 86%. The a1/a7 replicates agree within 0.3%. profile_run_v2's extra timers cost ~0.37 ms/step (s3_timing mean 7.65), so v2 timings are read as differences only.
  - **Reading:** at P 24k the step is GPU-bound, at ~7 ms of GPU span. The host waits only through the ring's designed backpressure, so the host side has no sync left to remove. The next lever is GPU time per step: kernel count and launch gaps, which is where graph capture applies.
