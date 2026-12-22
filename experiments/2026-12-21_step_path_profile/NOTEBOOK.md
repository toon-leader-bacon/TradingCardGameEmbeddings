# Step path profile: where a resident training step's time goes

**Status:** concluded
**Dates:** 2026-12-21 - 2026-12-22
**Parent:** none · **Branch:** chunk_refactor (code at 2fbead4)

> Problem: the open throughput decisions in `plans/step_planner.md` and
> `plans/packed_slots.md` (pinned task buffers, the planner's thread vs
> process, host vs device pointer mods, graph capture) all wait on
> numbers; measure where a planned step's time goes on this machine and
> which of those levers would pay.

## Aim

**Problem (industry R&D: the decisions matter, not a paper claim).**
Measure, for the current one-path step planner at the default B = 1,024:

- the training thread's host time per step, split into its parts
  (waiting for the plan, the bay copy's enqueue, assembly, the task
  copy, forward and loss, backward and optimizer);
- the GPU time per step (the compute stream, the bay copy);
- the planner's time per step, on its thread and inline;
- how often the training thread waits for the planner.

Answered when each decision below gets a call (build, don't build, or
needs another measurement) backed by a number from `results/`:

| decision | owner | built if |
|---|---|---|
| D1 pinned task buffers | `step_planner.md` "From a ready plan to the device" | on the kinds pinning makes sync-free, pinned_b1024's wall per step is >= 5% below base_b1024's and the gap exceeds the base/base_rep difference |
| D2 planner speed: host stage 2 vs device pointer mods | `step_planner.md` "Open" | the uncontended planning time per step (inline_b1024's wait) is above the threaded step's wall time (the runway cannot keep up) |
| D3 planner process (GIL) | `step_planner.md` "Runway" | on sync-free kinds, pinned_b1024's training-thread host time is > 10% above pinned_inline_b1024's host time minus its planning |
| D4 graph-capture spike | `step_planner.md` "Later: graph capture" | on sync-free kinds at B = 1,024 (pinned), host time >= clean GPU time |

The plan's own timing target ("under about 1 ms per step for the whole
planned step") is also checked.

## Background

- `plans/step_planner.md` "Timing" sets the planner's budget and asks
  for the per-window counters (starved takes, ready plans, the
  training thread's host time); the first two are built and logged by
  the trainer, the third is not (3a's open item).
- Slice 3b (`1ee9ba6`) measured that a side stream never overlaps the
  compute stream on this ROCm Windows build (memory note), so a copy's
  gain is only the host not waiting.
- The prototype's graph spikes (`plans/archive/graphed_steps.md`,
  2026-11-19) found the old step host-bound (~20-30 us per op,
  ~120-150 ops) with graph replay paying ~1.2x at B = 1,024 and nothing
  at B >= 2,048; the plan says re-measure on the real step first.
- `experiments/2026-12-19_chunk_forest_shape` sized the forest
  (W_max 32 at depth 1); this run uses those shapes through the real
  chunk snapshots.
- torch.profiler is not usable here: on this build it attributes host
  time to the GPU (a probe of 9 matmuls of 4 ms each reported 531 ms of
  "CUDA" time, the first call's host time). CUDA (HIP) events are used
  instead.

## Method

**Data.** Four games with fresh level-2 snapshots (built 2026-12-21 by
`scripts/build_training_snapshots.py`, log
`data/runs/2026-12-21_step_path_profile/snapshots.log`): pokemon
(nested cards), one_piece, digimon, lorcana. Holdout seed 0, tiers
8:1:1, Gwent held out. MTG is left out: its 42 GB deck box takes
minutes to read and the step's cost depends on step shapes, not on X's
row count.

**Dojos.** Every contrastive kind of `configs/resident_v2/scale_full.yaml`
on the four games (decks, missing_card, odd_one_out, cross_slice,
slice_match, card_in_contexts, self_pairs with the `dimmed` mod,
teacher neighbours, misfits: 36 dojos) plus one metric dojo,
`metric.cross_game.rarity_tier` on pokemon (the Pokemon metric parquets
are not on C:). The diet is scale_full's table (metric 38%, decks 30%,
the deck-slice kinds 15%, teacher 10%, self pairs 5%, misfits 2%). The
built-in game suites (shared augmentations) are on, as by default.

**Model.** Field chunker, frozen ModernBERT-base (fp16), mean reader,
residual MLP head 256/512/3, no context. No whitening (the stats file
is not on C:; whitening changes X's values, not the step's cost).

**Terms.** An *arm* is one configuration; a *run* is one process of
one arm. Every run trains one phase of 2 rounds x 3,000 steps (warm-up
500 steps of lr); statistics drop the first 500 steps.

**Instrumentation** (`analysis/profile_run.py`, no change to `src/`):
the script wraps the step path's methods with `perf_counter` timers and
CUDA events, then runs `scripts/run_resident_training.py` in the same
process. Per training step: `TrainingStep.take` wall time; inside it the
runway take (the wait, or inline the planning), `StepCopies.copied`,
`PlannedRunner.loss_of`, `PlannedAssembler.assembled`, the dojo's
`device_task`; compute-stream events around the step and side-stream
events around `DeviceStep.copy_from`. Per planned step on the planner
thread: `ThreadedRunway._outcome_of` wall time. Thread CPU time
(`time.thread_time`) is recorded but Windows counts it in ~15.6 ms ticks,
so it is only usable as a sum over many steps.

**GPU time.** An event span only measures GPU work when the GPU is
behind the host; otherwise it includes the GPU idling for the host. So
every 20th step queues a GPU sleep first (`torch.cuda._sleep`, its real
length recorded by events: under load it runs ~0.26x the calibrated
length, so the runs ask 120 ms for ~31 ms, several step times). A probe
is *clean* when the GPU was still behind (its start event not done) when
the host finished the step; its span is then the GPU time with no idle.
A probe step whose host time grows by more than 1 ms over its kind's
steady median synchronizes with the GPU: the probe doubles as a sync
detector, and such a probe is not clean (the GPU idles after the sync).
The probe step and the three after it are dropped from the wall-time
statistics (20% of steps).

**Sync-free kinds.** No arm is free of syncs: the pilot shows the
metric dojo (38% of the diet) syncs in its forward and backward, and
cross_slice in its task copy, even pinned. D1, D3 and D4 are therefore
judged per dojo kind (`results/kinds.csv`, `results/probes.csv`), on the
kinds whose probes show no sync in the arm compared; the whole-arm
medians are reported beside them. With ~275 probes per run spread by
diet weight, each sync-free kind gets roughly 5-40 probes per arm.

**Arms.**

| arm | differs from base | tests |
|---|---|---|
| base_b1024 | (control) planner_runway 2, B 1,024, hooks on | the step as built |
| base_b1024_rep | a second run of base | run-to-run noise |
| bare_b1024 | no hooks (wall time from run.log only) | instrumentation overhead |
| inline_b1024 | planner_runway 0 (planning on the training thread) | D2, D3 |
| pinned_b1024 | `--pin-tasks`: `to_device` pins each task tensor first | D1 (what pinned task buffers would remove) |
| pinned_inline_b1024 | pinned + planner_runway 0 | D3 without the task sync |
| pinned_b512 | pinned, B 512 | D4 |
| pinned_b2048 | pinned, B 2,048 | D4 |

The pinned arms are a what-if, not the design: real pinned task
buffers would be allocated once per dojo, while `pin_memory()` per call
allocates from torch's caching host allocator every step (an extra host
cost, so the pinned arms underestimate the gain).

**Held constant.** Seed 0, holdout, dojos and diet, model, lr schedule,
steps, `extra_slots` 16, `vram_budget_mib` 14,000, machine (RX 6800,
Ryzen 7 3700X, ROCm venv `C:\Users\ender\Projects\venvs\tcg-rocm`, torch
2.10.0+rocm7.13.0a20260421, HIP 7.13.26154), commit 2fbead4. Desktop apps open; no other GPU job.

**Metrics** (medians over steps 500+, probes excluded unless stated):
- `wall_ms`: start-to-start time of consecutive training steps;
- `host_ms` = take - wait: the training thread's own host time;
- its parts: copy, assemble, task, forward-and-loss (loss_of minus
  assemble and task), backward-and-optimizer (take minus the rest);
- `gpu_clean_ms`: the compute-stream span of probe steps;
- `plan_ms`: planner wall per request (threaded), or `wait_ms` inline;
- starved takes (trainer log) and the fraction of steps with the GPU
  behind the host.
No chance level applies; the baseline is base_b1024 and the noise
is |base - base_rep|.

**Predictions** (written after the pilot below and before the main
runs; the pilot's numbers shaped them):
- P1 (D1): the task copy syncs every step (the pilot shows it); pinned
  removes the sync for decks and teacher steps but not for metric
  (mask indexing) or cross_slice. On the kinds made sync-free,
  pinned_b1024's wall per step is 5-15% below base (D1's rule decides).
- P2 (D2): the uncontended planning time (inline wait) is 1-3 ms per
  step, so above the plan's 1 ms target but well below the ~8-9 ms step:
  the host stage 2 keeps up, device pointer mods not needed now.
  Refuted if the inline planning exceeds the threaded step time.
- P3 (D3): threaded plan wall (pilot ~5.5 ms) is mostly GIL waiting;
  on sync-free kinds the training thread's host time is 10-30% higher in
  pinned_b1024 than in pinned_inline_b1024 (its host minus its planning).
  The unpinned pair (base vs inline) is not used for D3: their task sync
  releases the GIL for ~2.5 ms a step, hiding contention.
- P4 (D4): on sync-free kinds of the pinned arms, host time >= clean
  GPU time at B 512 and 1,024 (host-bound), and GPU time > host time at
  2,048.
- P5: starved < 1% of takes in every threaded arm.
- P6: hooks cost < 5% of the wall per step (bare vs base, run.log).

**Known confounds.** The hooks add host time (P6 measures it). The
probe's sleep perturbs the steps right after it (dropped). The pinned
what-if adds a per-call pin. Sync-free steps can let the host run up to
the device step sets' depth ahead, which changes what "wall" means
(throughput, not latency): wall is what matters for the decisions.
One seed and one run per arm except base. pinned_b2048 doubles B on
the same 14,000 MiB budget and 2,048 MiB activation reserve: it may run
out of memory; a crash is recorded with its exit code (run_arms.sh), not
silently skipped.

**Cost.** A run is ~2-3 min (startup ~15 s after the first, steps
~1 min, the end-of-phase sweep); 8 runs ~25 min, disk < 100 MB in
`data/runs/2026-12-21_step_path_profile/`.

## Recipe

1. Snapshots for the four games (once, ~2 min):
   `PYTHONPATH=. python scripts/build_training_snapshots.py --game <g>`.
2. Check the config: `PYTHONPATH=. python scripts/run_resident_training.py
   experiments/2026-12-21_step_path_profile/configs/base_b1024.yaml --check`.
3. One run per arm (ROCm venv; see `analysis/run_arms.sh` for the exact
   flags and overrides of every arm):
   `PYTHONPATH=. python experiments/2026-12-21_step_path_profile/analysis/profile_run.py
   <config> --out data/runs/2026-12-21_step_path_profile/<arm>/profile
   --set run.run_directory=data/runs/2026-12-21_step_path_profile/<arm>/run [--pin-tasks]`.
4. `python experiments/2026-12-21_step_path_profile/analysis/summarize.py`
   writes `results/`.

## Log

### 2026-12-21 23:55 · Setup
What: built the four games' snapshots; wrote `configs/base_b1024.yaml`
from scale_full (Pokemon metric dojos dropped: parquets missing on C:);
`--check` passed in 15 s (teacher tables already cached).
Why: no `data/derived` existed on C: since the move.
Seen: snapshot build exit 0.

### 2026-12-22 00:02 · Pilot 1: base, 600 steps
What: one round of 600 steps, hooks on; statistics over steps
100-599 (~500 steps, probes every 50th). Outputs:
`data/runs/2026-12-21_step_path_profile/pilot/`, `pilot.log`.
Seen: wall ~9.0 ms/step, host ~8.8 ms, task copy ~2.5 ms, GPU span
~8.9 ms, never behind the host, even right after a GPU sleep. Probe
steps grew by ~6.5 ms, all inside `device_task`. Planner wall ~5.5 ms
per step, its thread CPU time ~2% of that (coarse ticks); starved 1 of
500.
Interpretation: every step synchronizes in the task copy.

### 2026-12-22 00:03 · Probe: pageable non-blocking copies sync here
What: scratch probe: a 30 ms GPU sleep, then `tensor.to(cuda,
non_blocking=True)`.
Seen: from pageable memory the call returned after 29.0 ms (1,024
int64) and 32.3 ms (1 M); from pinned memory after 0.05 ms;
`torch.as_tensor(numpy, device=cuda)` 29.0 ms.
Interpretation: on this stack a non-blocking copy from pageable memory
waits for the stream. `src/utils/device_copy.py:to_device` says
"without a device sync", and 3b's README says the whole GPU step runs
with no host sync: both are false for task data on ROCm Windows. Added
`--pin-tasks` to the harness.

### 2026-12-22 00:05 · Pilot 2: pinned tasks; sync debug
What: pilot 1 with `--pin-tasks`; then with `--sync-debug`
(`torch.cuda.set_sync_debug_mode("warn")` inside steps; the run's
logging captures warnings, so the hook is installed at the first step).
Outputs: `data/runs/2026-12-21_step_path_profile/{pilot_pinned,pilot_sync}/`,
`pilot_pinned.log`, `pilot_sync.log`; ~500 steps each.
Seen: task copy ~2.5 -> ~0.35 ms; wall ~9.0 -> ~8.4 ms. Probe steps of
decks and teacher no longer grow; metric probe steps grow in the
forward (~10 ms vs ~2.7), cross_slice probe steps still in
`device_task` (8.8 ms). Sync debug names two more syncs:
`src/dojos/resident/metric/metric_reductions.py:156`
(`embeddings[task.units >= 0]`, boolean-mask indexing) and one inside
`backward()` (C++: no Python frame; likely the same indexing's
backward). The cross_slice copy is not flagged (debug mode does not see
every sync).

### 2026-12-22 00:20 · Design review
What: experiment-critic, design mode, once.
Seen and done: (1) the 30 ms-asked sleep runs ~7.8 ms, below a step's
host time, so probes would not be clean: runs ask 120 ms, and only
probes with the GPU still behind at the step's host end count as clean.
(2) No arm is sync-free: D1/D3/D4 judged per dojo kind on sync-free
kinds; probes every 20th step for enough samples. (3) D1's rule fixed
to the wall gain on sync-free kinds. (4) D3's pair named (pinned vs
pinned inline). (5) run_arms.sh recorded `date`'s exit status: fixed.
(7) pilot outputs named. (8) the B 2,048 memory risk noted.

### 2026-12-22 00:09 · Main queue
- 2026-12-22 00:09-00:22 · main queue, 8 runs, every exit 0
  (`data/runs/2026-12-21_step_path_profile/queue.log`; per arm
  `<arm>/{run,profile,console.log}`), commit 964a951 (harness) on
  2fbead4 (code). Run inline, no bench notes (~13 min in all).

### 2026-12-22 00:25 · First read of the results
What: `analysis/summarize.py` -> `results/`; window timing added to it
(the trainer prints s/step to 1 ms only, too coarse for P6).
Seen: below. Validation losses are identical in every arm at round 0
(`data/runs/2026-12-21_step_path_profile/<arm>/run/run.log`, the
"round 0 (step 3000) validation loss" line), so neither the hooks nor runway depth nor pinning changes
what is trained (determinism holds). `time.thread_time` sums are
unusable (`train_cpu_frac` 0.5-4%: Windows does not charge these
threads' time at this granularity); dropped from the reading.

### 2026-12-22 00:40 · Conclusion review
What: experiment-critic, conclusion mode, once; the human agreed with
the verdicts. Applied: 55% -> 50% (traced), noise bound 0.18 ms, D4's
rule met and the deferral marked as a judgment, pinning's cost on
syncing kinds, D3 reworded (GIL suspected), each run's recorded config
copied to `configs/`, HIP version, log paths, promotions.

## Results

All medians over steps 500-5,999 less the probe windows (4,400 steps
per arm), ms per step; one run per arm, base twice. Sources:
`results/arms.csv` (whole arm), `results/kinds.csv` and
`results/probes.csv` (per dojo kind), `results/windows.csv` (trainer log
windows). Noise: base vs base_rep differ by 0.08 ms in wall (8.825 vs
8.745) and 0.10 ms in host time; per kind by <= 0.18 ms (self_pairs
8.917 vs 8.734).

**Where the time goes (base_b1024, whole arm).** Wall 8.83; training
thread host 8.51 = copy enqueue 0.62 + assembly 0.63 + task copy 2.50 +
forward and loss 2.07 + backward and optimizer 2.63 (+ the rest). The
GPU is never behind the host (`gpu_behind_frac` 0.000): every step ends
in lockstep. Every probe step's host time grows by about the sleep
(28.3 ms growth for a 30.0 ms sleep): every kind syncs every step.

**Syncs by kind (probes.csv).** Pinned, five kinds stop syncing
(host growth -0.6 to 0.0 ms): decks, teacher, self_pairs, misfits,
odd_one_out (the single-card and odd-one-out styles). Still syncing
(growth ~29 ms): metric (mask indexing, pilot 2), and the four
pooled-units kinds cross_slice, slice_match, missing_card,
card_in_contexts (in `device_task`, pilot 2).

**D1, pinned task copies** (sync-free kinds, pinned_b1024 vs base_b1024):

| kind | base wall | pinned wall | change |
|---|---|---|---|
| decks | 8.788 | 6.952 | -20.9% |
| teacher | 8.900 | 7.028 | -21.0% |
| self_pairs | 8.917 | 6.985 | -21.7% |
| misfits | 8.734 | 6.819 | -21.9% |
| odd_one_out | 8.160 | 6.276 | -23.1% |

Whole arm: 8.825 -> 8.306 (-5.9%), the net of the gain and a cost: on
the kinds that still sync (2,205 of 4,400 steady steps, 50%; 53% by
diet weight) pinning adds 0.1-0.3 ms (cross_slice 8.905 -> 9.218,
missing_card 8.972 -> 9.250, card_in_contexts 8.949 -> 9.186,
slice_match 8.985 -> 9.171, metric 8.819 -> 8.937), the per-call
`pin_memory()` named as a confound. Task copy 2.50 -> 0.32 ms (the
per-call pin included).

**D2, planning time.** Uncontended (inline_b1024 wait): 3.64 ms median
(pinned_inline 3.69). On the planner thread: 5.32 ms median, p90 6.56
(base); B 512 3.96, B 2,048 7.91 (p90 10.29). The plan's target
(under ~1 ms) is missed by ~3.6x. The runway kept up at B <= 1,024:
starved 2 of 6,000 takes (base), 48 (pinned 1,024: 0.8%), 52 (B 512),
but 287 of 6,000 at B 2,048 (4.8%), where planning nears the step time.

**D3, the planner thread's cost to the training thread** (sync-free
kinds, host time per step, pinned_b1024 vs pinned_inline_b1024):

| kind | threaded | inline | change |
|---|---|---|---|
| decks | 6.588 | 4.353 | +51% |
| teacher | 6.663 | 4.401 | +51% |
| self_pairs | 6.594 | 4.370 | +51% |
| misfits | 6.437 | 4.395 | +46% |
| odd_one_out | 5.938 | 3.663 | +62% |

Every part slows, unevenly: copy enqueue 0.13 -> 0.71 (5.4x), assembly
0.28 -> 0.62 (2.2x), forward and loss 1.40 -> 2.48 (1.8x; whole arm,
pinned pair; base pair alike), backward and optimizer least (decks
2.37 -> 2.77, 1.17x). The planner-thread hooks also hold the GIL, which
inflates the threaded arms a little. Inline still loses on wall (decks 7.256 vs 6.952) because it
pays the 3.7 ms planning in series.

**D4, host vs GPU** (sync-free kinds, pinned arms; clean GPU time from
90 decks probes per arm, every probe of these kinds clean):

| B | decks host (threaded) | decks host (inline, B 1,024 only) | clean GPU | host / GPU |
|---|---|---|---|---|
| 512 | 6.526 | | 2.888 | 2.26 |
| 1,024 | 6.588 | 4.353 | 4.854 (inline arm 4.971) | 1.36 (inline 0.88) |
| 2,048 | 6.568 | | 9.604 | 0.68 |

The host time does not depend on B (6.5-6.6 ms at every B): it is a
fixed number of launches and array operations, as the plan requires.

**Instrumentation overhead (P6).** Bare 8.478 ms per step (log
windows); base 10.302 with probes, ~8.89 without (the probes add
~28.3 ms every 20 steps, ~1.42 ms per step): the hooks cost ~0.41 ms
per step, ~4.8%.

**Against the predictions.**
- P1: supported and larger: -21 to -23% on sync-free kinds (predicted
  5-15%); -5.9% on the whole arm.
- P2: planning 3.6 ms, just above the predicted 1-3 ms; the runway
  keeps up at B <= 1,024 as predicted.
- P3: supported and larger: +46 to +62% (predicted 10-30%).
- P4: supported: host-bound at 512 and 1,024, GPU-bound at 2,048.
- P5: holds at B <= 1,024 (<= 0.9%); refuted at B 2,048 (4.8%).
- P6: just met (~4.8% against a 5% bar).

## Conclusions

Agreed with the human 2026-12-22. One seed, one run per arm, base
twice, noise <= 0.18 ms; every deciding gap is more than 10x that.
Scope: 4 games, 37 dojos, one metric dojo, B 512-2,048, this machine.

- **D1 pinned task buffers: build.** The task copy is a full host sync
  every step on this stack; removing it cuts the wall by ~21% on the
  kinds left sync-free (bar: 5% and beyond noise). Fix the claim in
  `src/utils/device_copy.py:to_device` and 3b's README ("no host sync")
  at the same time. Pinned buffers alone are not enough: the metric
  mask indexing (`metric_reductions.py:156`, and its backward) and the
  pooled-units styles' task copy also sync, and together they are 55%
  of this diet's steps (50%; 53% by diet weight).
- **D2 device pointer mods: not now.** Uncontended planning (3.6 ms)
  is under the step time at B <= 1,024 and the runway keeps up (<= 0.9%
  starved). But it is 3.6x the plan's 1 ms target, and at B 2,048 it
  nears the step (4.8% starved). Reducing planner cost becomes needed
  once the step gets faster (the fixes above aim at ~5 ms).
- **D3 contention from the planner thread: real (GIL suspected, not
  shown), the largest lever left.** The planner thread makes the
  training thread ~50% slower (~2.2 ms a step); the mechanism is not
  separated here (GIL, or CPU cache and core contention, which a
  process planner would not remove). First test the switch interval
  the runway lowers (`PLANNER_SWITCH_INTERVAL_S`, 0.5 ms), which this
  experiment did not vary; the process planner behind the same Runway
  interface is the escape if the GIL is confirmed.
- **D4 graph capture: worth a spike later, not first.** The rule
  written before launch is met (threaded decks host 6.588 >= clean GPU
  4.854, 1.36x), so by the rule it is built; deferring it is a
  judgment made after the results: inline the same step is balanced
  (0.88x), with the contention gone, graphs would save little at
  1,024; they would pay at B 512 (2.26x). Re-measure after D1 and D3.
- **Order:** remove the syncs (D1 + metric indexing + pooled-units
  copy), then the contention (D3), then re-profile with this harness
  and decide D2/D4. Estimated sync-free, uncontended step at B 1,024:
  ~max(host 4.4, GPU 4.9) ~ 5 ms, vs 8.8 ms today.

Promoted to: `plans/step_planner.md`, new section "Profiled
(2026-12-22)" (D1-D4, the sync sites, the removal order and the
no-sync conventions); the `to_device` docstring and 3b's README claim
are corrected by the sync-removal slice that section describes (code,
not this notebook); `experiments/README.md` row verdict.

## Open questions

- Why does the planner thread slow the training thread's parts so
  unevenly (1.2x-5.4x)? The GIL with the lowered switch interval is the
  likely cause; vary `PLANNER_SWITCH_INTERVAL_S` (and the default) to
  separate it from CPU cache or core contention.
- The pooled-units styles' sync is not flagged by sync debug mode:
  find the call (a `torch.as_tensor(..., device=)` or another pageable
  copy) before building D1.
- Planning cost by mod: self_pairs and misfits (with the `dimmed` mod)
  and metric planned slowest in pilot 1 (6.3-7.0 ms vs ~4.4;
  `data/runs/2026-12-21_step_path_profile/pilot/profile/plans.csv`); a
  per-stage split of the planner would show where its 3.6 ms goes.
- The 1-in-20 probes cost 1.4 ms per step; later profiles can probe
  less once the kinds' sync status is known.

## Addendum 2026-12-22 · the pooled-units sync located

What: after concluding, a scratch run of the harness with extra timers
(probes every 5 steps, `--sleep-ms 120`, 600 steps; log
`data/runs/2026-12-21_step_path_profile/find_sync.log`) and two
standalone probes.
Seen: the layouts' `units_of` and mask helpers do not sync (0.15-0.29
ms behind a 40 ms GPU sleep). The sync is the task copy itself:
`PooledUnitsStyle.device_task`'s `to_device(torch.from_numpy(order.rows))`
gets a non-contiguous view ((256, 4) and (341, 3) int64, contiguous
False), and a non-contiguous pinned tensor's non-blocking copy waits
for the GPU (37 ms behind the sleep; the same values made contiguous:
0.04 ms). The pinned what-if pinned the view but kept it
non-contiguous, so these kinds kept syncing. A new pinned block's
first allocation also waits once (16 ms), then the cache serves it.
Correction to Results ("in `device_task`, not yet located"): located;
the conventions in `plans/step_planner.md` now require contiguous
sources.
