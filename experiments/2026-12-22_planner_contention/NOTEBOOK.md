# Planner contention: does the switch interval slow the training thread?

**Status:** awaiting review (steps 2-4 in)
**Dates:** 2026-12-22 -
**Parent:** `experiments/2026-12-21_step_path_profile` · **Branch:** `chunk_refactor`

> With the step syncs removed, the planner thread still slows the training
> thread's host work by about half; we test whether that is the GIL
> hand-off forced by the runway's 0.5 ms switch interval, and whether a
> longer interval fixes it without starving the planner.

## Aim

Combined: a problem and a hypothesis about its cause. **The fix matters
more this time** (industry R&D): the result decides between a one-line
default change and an architect session for a planner process.

- **Problem.** Metric: the training thread's host time per step
  (`host_ms` = `TrainingStep.take` wall less the wait inside
  `Runway.take`), median over steady steps of the sync-free kinds, B
  1,024. Current value (parent, pinned what-if, before 3c): 6.6 ms
  threaded vs 4.4 ms inline, a gap of ~2.2 ms (+51%). **Bar:** some
  switch interval brings the threaded arm's gap to inline down by at
  least 75% (to <= ~0.55 ms on the parent's numbers; judged on this
  experiment's own inline arm) while the planner stays ahead: starved
  takes <= 1% of steps.
- **Hypothesis (H).** The slowdown is GIL hand-off between the planner
  and training threads, made frequent by the runway's 0.5 ms switch
  interval (`PLANNER_SWITCH_INTERVAL_S`; Python's default is 5 ms).
  **Refuted** if the host gap at 5 ms and at 20 ms stays above 75% of the
  gap at 0.5 ms (beyond the run-to-run noise measured by the 0.5 ms
  repeat). Supported if the gap falls with the interval toward the
  inline arm. Refuting H rules out hand-off *frequency* only, not the
  GIL: the planner may simply hold the GIL for most of its ~3.6 ms of
  Python per step (serialization), which no interval changes.
- **What the fix changes besides the cause.** A longer interval also
  delays the planner's turns: it plans later and may starve the training
  thread (counted), and it changes when other threads run (the run has
  none doing steady work). A shrinking gap with a growing starved count
  says the GIL is shared work, not hand-off overhead: then no interval
  fixes the problem and a process planner is the candidate.
- **Secondary check (not a verdict).** After slice 3c (commit e639be6)
  every dojo kind should be sync-free: the probe steps' host time should
  not grow behind a GPU sleep for any kind (parent: 5 of 10 kinds
  synced when pinned).

## Background

- Parent experiment (concluded 2026-12-22): every step synced; with
  pinned task copies the sync-free kinds' wall fell 21%; the planner
  thread slowed the training thread +51% on those kinds (host 6.59 vs
  4.35 ms decks); planning is 3.6 ms uncontended and keeps up at B <=
  1,024 (<= 0.9% starved). Its D3 decision: "test the switch interval
  first, the process planner if the GIL is confirmed."
- Slice 3c (`plans/step_planner.md`, 3c; commit e639be6) removed the
  syncs the parent found: pinned task staging, contiguous pooled-unit
  rows, a host-sized metric slice, device-built shape ids.
- The runway lowers the interval when its planner thread starts and logs
  it (`src/training/resident/README.md`, `threaded_runway.py`); `stop`
  restores it.
- CPython's GIL: a waiting thread asks the holder to drop it after the
  switch interval (`sys.setswitchinterval`, default 0.005 s); each
  forced hand-off costs a condition-variable round trip and cache
  effects (Beazley, "Understanding the Python GIL", PyCon 2010; the
  "new GIL" in CPython 3.2). Both threads here are mostly Python and
  numpy, and numpy releases the GIL only inside larger kernels.

## Method

**Arms** (one run each unless stated; B 1,024; the parent's
`configs/base_b1024.yaml` with only the run directory and the stated
override changed):

| arm | runway | switch interval | role |
|---|---|---|---|
| `inline` | inline (`run.planner_runway=0`) | (no planner thread) | control: uncontended host time |
| `si0p5` | threaded | 0.5 ms (today's default) | post-3c baseline |
| `si0p5_rep` | threaded | 0.5 ms | repeat, last in the queue: noise and drift |
| `si1`, `si2`, `si5`, `si20` | threaded | 1, 2, 5, 20 ms | the sweep |

**Held constant:** the code (commit dd0e829, slice 3c included), the
config (4 games: pokemon, one_piece, digimon, lorcana; 37 dojos: the
parent's diet), B 1,024, 1 phase of 2 rounds x 3,000 steps (lr warm-up
500), the harness's hooks and probes (a ~30 ms GPU spin every 20th step,
asked 120 ms at the calibrated rate), the machine (RX 6800, ROCm 7.13 on
Windows, torch 2.10.0+rocm7.13.0a20260421), idle otherwise. The interval
is set by `analysis/contention_run.py`, which patches the module
constant before the parent harness runs; each run's log records the
interval that ran.

**Metrics** (medians over steps 500+, probe windows excluded, as the
parent's `summarize.py`):
- `host_ms` per kind group: sync-free kinds (those whose probe steps do
  not grow, by the parent's 1 ms rule) and all kinds;
- `wall_ms` (start to start), `plan_ms` (planner thread, per plan);
- starved takes / takes (trainer log windows);
- host gap to inline = `host_ms` - inline `host_ms` (same group).

**Noise:** the parent's per-kind run-to-run noise was <= 0.18 ms; the
0.5 ms repeat measures it here. Differences under the larger of the two
are "no clear difference".

**Predictions (written before any run).** "Gap(x)" is the host gap to
inline at interval x; "noise" is the larger of 0.18 ms and the 0.5 ms
repeat's difference.
- Gone already: gap(0.5) <= noise. -> the problem went with the syncs
  (3c); no change; record and conclude.
- H true, fixed: gap non-increasing with the interval (within noise),
  and some interval with gap <= 25% of gap(0.5) and starved <= 1%.
  -> raise the default to the smallest such interval.
- H partly: some interval gives gap 25-75% of gap(0.5) with starved
  <= 1%. -> hand-off is part of it: raise the default to the best such
  interval, and treat the rest as serialization (next item).
- Hand-off, but shared work: the gap falls, but starved passes 1% before
  the gap meets the bar. -> the GIL is the cause and no interval fixes
  it; architect session for a planner process.
- H refuted: gap(5) and gap(20) > 75% of gap(0.5). -> not hand-off
  frequency; GIL serialization or shared hardware (memory bandwidth,
  thread pools, allocator locks), not yet separated. Next step, before
  any process work: inline runway plus a dummy thread at the planner's
  duty cycle, once spinning pure Python (GIL only) and once copying
  large numpy arrays (bandwidth only, GIL released).
- Secondary: every kind's probe host growth < 1 ms in every threaded
  arm.

**Confounds:**
- One run per interval (a sweep survey, not a result per point); the
  repeat bounds noise at one point only.
- The probes and hooks add ~5% host time (parent), equally in every arm.
- The order of arms is fixed (not shuffled); the repeat last detects
  drift (thermal, background).
- The inline arm's host time excludes planning by construction (planning
  is its wait); its starved count is every take by construction (not
  reported).
- The harness's planner-thread hooks hold the GIL briefly per plan;
  their share may change with the interval (small: the parent measured
  the hooks at ~5% in all).
- The sync-free group is one fixed set of kinds for every arm: those
  whose probes do not grow in any arm (so every gap compares the same
  kind mix); per-kind gaps are also written.

**Cost.** ~2-3 min per run (parent), 7 runs ~20 min, disk < 100 MB in
`data/runs/2026-12-22_planner_contention/`. No pilot: the harness and
config ran in the parent; the wrapper only sets a constant (checked in
the first run's log).

## Recipe

1. The parent's snapshots must exist: `data/derived/{card,chunk,deck}_snapshots/`
   for pokemon, one_piece, digimon, lorcana (parent Recipe step 1).
2. From the project root, the ROCm venv:
   `bash experiments/2026-12-22_planner_contention/analysis/run_arms.sh`
3. Step 2: `bash experiments/2026-12-22_planner_contention/analysis/run_dummies.sh`
   (the dummy loads' pilot: `python .../analysis/dummy_load.py`).
4. Step 3: `bash experiments/2026-12-22_planner_contention/analysis/run_probes.sh`
   (the GIL sampler's calibration: `python .../analysis/gil_probe.py`).
5. `python experiments/2026-12-22_planner_contention/analysis/summarize.py`
6. Each run's recorded `run_config.yaml` is copied to `configs/<arm>.yaml`.
   The interval is not a config key (a patched constant): the threaded
   arms' configs are identical, and each arm's interval is in its
   `run.log` ("switch interval ... s") and `console.log`.

## Log

### 2026-12-22 · Design
The design above, agreed with the human in conversation ("start the tests
now"): the parent's D3 says the switch interval first. Tree clean at
dd0e829.

### 2026-12-22 · Design review (experiment-critic, design mode)
No blocking finding. Applied: the refuted branch no longer sends the
work to hardware alone (serialization under the GIL looks the same; a
dummy-thread follow-up separates them); outcomes for "gone already" and
a partial drop; "non-increasing within noise" in place of a strict
order; one fixed sync-free kind set for every arm, plus per-kind gaps;
the inline arm's starved count not reported; the interval's home (logs,
not configs); the planner hooks as a confound. Not added now: the
dummy-thread arms (only if H is refuted).

### 2026-12-22 09:40 · First queue: six arms crashed at import; wrapper fixed
What: the queue's first pass (09:39-09:41). `si0p5`, `inline`, `si1`,
`si2`, `si5`, `si20` exited 1 within seconds, before any step:
`contention_run.py` loaded the parent harness without registering it in
`sys.modules`, and its `@dataclass` failed (`AttributeError: 'NoneType'
object has no attribute '__dict__'`). Fixed by registering the module
before `exec_module` (one line in the wrapper; nothing the runs
measure). The fix landed while the queue was still running, so the last
arm, `si0p5_rep`, ran with it and completed (09:40:55-09:42:14, exit 0,
6,000 steps; run.log: "switch interval 0.0005 s (was 0.0050 s)").
Consequence for the design: the repeat ran first, not last, so it
bounds noise but no longer detects drift over the queue. The six crashed
arm directories (each only a console.log of the import error) were
deleted and the queue re-run; `si0p5_rep` is skipped as existing.

### 2026-12-22 09:45-09:53 · Main queue
What: the six re-run arms, then `summarize.py`. Every arm exit 0, 6,000
steps each (~75 s; inline ~87 s); each threaded run's log shows the
interval asked (0.0005, 0.0010, 0.0020, 0.0050, 0.0200 s). Run inline,
no bench notes (~15 min in all). Recorded configs in `configs/`: the
threaded arms differ only in run directory (the interval is in the
logs), `inline` also in `planner_runway: 0`.

### 2026-12-22 · Human review of the draft verdicts; default raised
The human read the draft verdicts and decided: raise
`PLANNER_SWITCH_INTERVAL_S` to 5 ms (Python's default) for now
(commit 811f81f), and track "find ways to improve the performance of the
planner thread to target 0.5 ms" in `src/training/TODO.md`. Then run
the dummy-thread pair (step 2, below). The draft verdicts stand until
step 2 is in; the conclusion-mode critic waits for it.

### 2026-12-22 · Step 2 design: dummy-thread pair
Same aim: to separate GIL serialization from shared hardware as the
cause of the ~1.9 ms that no interval removes. Each arm runs the inline
runway (no planner thread), with `analysis/dummy_run.py` starting
a dummy second thread at the planner's duty cycle (work 4.4 ms, the
threaded plan median at >= 1 ms; idle 1.9 ms, the rest of a 6.3 ms
step) from `analysis/dummy_load.py`:
- `dummy_spin`: pure-Python arithmetic, so it holds the GIL and touches
  almost no memory.
- `dummy_copy`: `np.copyto` of 32 MB slices over two 256 MB arrays, so
  it releases the GIL during each copy and streams DRAM (~14 GB/s
  alone).
- `inline_ctl` before and `inline_ctl2` after: no dummy (`--dummy none`,
  same wrapper), today's control and a drift check against the morning
  `inline` (4.28 ms).
Same config, flags and B as step 1. The interval is 5 ms throughout
(the inline runway never sets it). Cost ~6 min, < 50 MB.

Pilot (`dummy_load.py` run as a script, main thread pure Python):
beside `copy` the main thread keeps 1.00-1.02 of its alone throughput,
and beside `spin` 0.70-0.71. So the copier releases the GIL and the
spinner holds it. Duty fidelity is poor against a pure-Python main
thread: idle stretches to ~10 ms, and the copier's busy time to ~13 ms,
because each GIL re-take waits out a 5 ms interval. Sleeps alone are
accurate (1.9 ms gives 2.0 ms). Each run prints its achieved duty to
console.log, and the duties are compared before the gaps.

**Predictions (written before any run).** G = 1.87 ms, the threaded gap
at 1-20 ms (si1/si2). Noise = the larger of 0.18 ms and |inline_ctl -
inline_ctl2|. The gaps are each dummy arm's host_ms less the mean of
the two controls.
- GIL: gap(spin) >= 0.75 G and gap(copy) <= max(noise, 0.25 G). -> GIL
  serialization is enough to explain the gap, and hardware is not:
  architect session for a planner that holds the GIL less (a process,
  or GIL-releasing kernels).
- Hardware: gap(copy) >= 0.75 G. -> shared memory bandwidth alone can
  cost this much; a planner process would not fix it. Next: measure the
  planner's actual memory traffic.
- Mixed: gap(copy) between 0.25 G and 0.75 G. -> both mechanisms
  contribute; no single fix.
- Neither: gap(spin) < 0.75 G and gap(copy) <= 0.25 G. -> the cost is
  specific to the planner itself, for example its CUDA calls from a
  second thread (event queries, pinned writes) contending for driver
  locks, or the allocator. Next: instrument those calls.

**Confounds:**
- The spinner holds the GIL for all of its work time, and the real
  planner holds it only for its Python and small-numpy parts, so a
  large gap(spin) shows the GIL *can* cost this much, not that it does.
- The copier streams far more than the planner likely does, so it is
  an upper bound on bandwidth contention. A small gap(copy) rules
  hardware out; a large one does not rule it in for the planner.
- Achieved duty may differ from the planner's (pilot above).
- One run per arm.

### 2026-12-22 13:41-13:50 · Step 2 queue
What: `analysis/run_dummies.sh` (inline_ctl, dummy_spin, dummy_copy,
inline_ctl2), then `summarize.py`. Every arm exit 0, 6,000 steps
(~85 s each, dummy_spin 205 s). Run inline, no bench notes. Achieved
duty (console.log): spin busy 4.42 / idle 2.28 ms per cycle (duty 0.66,
asked 0.70); copy busy 5.63 / idle 2.25 ms (duty 0.71), 11.8 GB/s while
busy, so ~8.4 GB/s averaged. Both are near the asked duty, unlike the
pilot: the training thread releases the GIL far more often than a
pure-Python loop does. The summarizer's sync-free kind set now comes
from step-1 arms only, so step 1's tables are unchanged by step 2.

### 2026-12-22 · Step 3 design: the planner's GIL share and memory traffic
The human asked for the probe step 2 named ("build and test that probe
now"). Same aim. Two measurements and two interpretation arms:
- **GIL sampler** (`analysis/gil_probe.py`): a third thread sleeps a
  random 1-3 ms in 0.5 ms timer steps and records how late it got the
  GIL back. Held share = 1 - on-time share under load / on-time share
  alone (on time: <= 0.05 ms late). Calibrated against a main thread
  with irregular holds of known share (pure Python; mean holds 0.1-3
  ms; releases are numpy copies): reads 0.00 for 0 and 1.00 for 1, and
  within +/-0.06 of 0.25, 0.5 and 0.75, a little high (+0.06 to +0.11)
  for mean holds >= 2 ms. Two
  passes agree within 0.04. Two earlier versions failed calibration
  and were replaced: fixed periods phase-locked to the load (2 ms holds
  read 0.98), and fractional periods put 93% of alone wakes late
  (timer rounding).
- **Per-plan memory** (`--mem`): tracemalloc's peak traced bytes per
  plan over the plan's start (numpy arrays included), plus the bytes of
  the bay's buffers (written each plan) and of the plan's draft arrays.
- **Planner-only** (`--planner-only`): `TrainingStep.take` takes the plan
  and hands the bay straight back, so the planner thread plans flat out
  and the training thread waits with the GIL released. The sampler then
  measures the planner's own share.
- Two dummy arms (step 2's wrapper, inline runway, same duty): `sort`,
  in-place sorts of a 256 KB array (GIL released, data in the core's L2:
  core time without DRAM traffic), and `trickle`, one 8 MB copy per
  cycle (~1.2 GB/s average, a tenth of `copy`). Pilot: the main thread
  keeps 0.99-1.00 of its alone throughput beside both.

Arms (`analysis/run_probes.sh`): `po_gil` (planner-only, sampler),
`po_mem` (planner-only, tracemalloc), `inline_gil` and `si5_gil` (the
inline and threaded runways at today's 5 ms default with the sampler,
which also checks the sampler's own cost on host_ms against
`inline_ctl` and `si5`), `dummy_sort`, `dummy_trickle`. Cost ~12 min.

Derived: the planner's GIL time per plan t_p = held(po_gil) x po_gil's
wall per plan. Bytes per plan = peak + bay + draft (a floor for its
traffic: each byte written once, read once or more); the planner's rate
= bytes per plan x plans per second at the threaded rate (~1 / 6.3 ms).

**Predictions (written before any run).** G = 1.87 ms; noise 0.18 ms.
- GIL: t_p >= 0.75 G (1.4 ms). -> the planner holds the GIL long enough
  to explain the gap: work on the planner's Python (or a process).
- Not the GIL: t_p <= 0.25 G (0.47 ms). -> serialization is a minor
  part; the cost is elsewhere.
- Core sharing: gap(sort) >= 0.75 G. -> any busy second thread costs
  this much, with or without DRAM traffic: the "hardware" is the core
  (SMT siblings, clocks, scheduling), not bandwidth; try thread
  affinity before any planner change.
- Bandwidth: gap(sort) <= 0.25 G and the planner's byte rate is at or
  above trickle's while gap(trickle) >= 0.5 G. -> DRAM traffic at the
  planner's rate costs the training thread; cut the planner's bytes.
- Not bandwidth: the planner's byte rate is well below trickle's and
  gap(trickle) <= noise.
- Several can hold at once (each is judged on its own).

**Confounds:**
- The sampler misses holds shorter than ~0.05 ms and reads long holds a
  little high.
- Planner-only planning runs alone, faster than beside training, so its
  t_p is a floor for the threaded case.
- tracemalloc slows planning and counts only what passes through the
  traced allocators (numpy and Python, not torch's pinned bay; the bay
  is counted from its buffers).
- The peak is a footprint, not a traffic count: a plan that reuses a
  buffer many times moves more bytes than its peak.
- One run per arm.

### 2026-12-22 15:36-15:49 · Step 3 queue: two wrapper bugs, one re-cut
What: `analysis/run_probes.sh`, three passes, then `summarize.py`. Run
inline, no bench notes.
- Pass 1 (15:36-15:40): `po_gil`, `po_mem` and `si5_gil` completed
  (6,000 steps each). `inline_gil` crashed at argument parsing: the
  script put its `--set run.planner_runway=0` before the config path, so
  the harness read the override as the config (FileNotFoundError, no
  step taken). `dummy_sort` and `dummy_trickle` exited at once:
  `dummy_run.py`'s `--dummy` choices did not list the new kinds. Both
  fixed in the scripts (overrides after the config; the two kinds
  added).
- Pass 2 (15:40-15:45): `inline_gil`, `dummy_sort`, `dummy_trickle`
  completed. But the GIL sampler had run for the whole process,
  including ~25 s of setup where the main thread loads data with the
  GIL held, so its share was not the steady steps'. The sampler now
  timestamps each wake, and the wrapper records each
  `TrainingStep.take`'s start (`probe/takes.csv`). The summarizer keeps
  only wakes from take 500 to the last take. The three sampler arms
  were renamed `*_wholerun` (kept, superseded: whole-run held shares
  0.115 po, 0.060 inline, 0.217 si5).
- Pass 3 (15:45-15:49): `po_gil`, `inline_gil`, `si5_gil` re-run with
  timestamps; all 6,000 steps, exit 0.
- Deviation: `trickle` was meant to average ~1.2 GB/s, but its idle is
  the shared 1.9 ms (asked) rather than the rest of a 6.3 ms step. It
  ran 8 MB per 3.0 ms cycle, so ~2.8 GB/s on average: a third of
  `copy`, not a tenth. Kept as run; the rate is the measured one.
- Recorded configs: `configs/{po_gil,po_mem,inline_gil,si5_gil,
  dummy_sort,dummy_trickle}.yaml` (the probes are wrapper flags, in
  each `console.log`).

### 2026-12-22 · Step back with the human; step 4 design: the process twin
The human asked whether to move the planner to a process instead of a
thread, and whether planning several batches at once could bring the
amortized plan time near 0.5 ms. From the parent's threaded plan times
at B 512 / 1,024 / 2,048 (3.96 / 5.29 / 7.91 ms; `../2026-12-21_step_
path_profile/results/arms.csv`), planning is ~2.65 ms per plan plus
~2.6 us per row: batching 5 plans shares only the first part (~3.2 ms
a plan at B 1,024), so 0.5 ms needs a cheaper per-row path. The human
chose to test the process idea now and, if it holds, record it as a
top-level TODO (no architect session now: performance is not on the
critical path).

Design: `analysis/run_twin.sh`. `twin_planner` is a planner-only run
(step 3's `--planner-only`, `configs/twin_planner_input.yaml`: the base
config at 12 rounds, so it outlasts the training run) in its own
process, planning flat out (duty ~1, above the real planner's ~0.7).
Once it is planning, `twin_inline` runs an inline training run beside
it (no planner thread), with the same flags as the controls. This is
the process design without building it: a planner sharing the machine
but not the interpreter.

**Predictions (written before the run).** Gap = twin_inline's host_ms
less the mean of inline_ctl and inline_ctl2 (4.25 ms); G = 1.87 ms;
noise 0.18 ms.
- A process recovers the gap: gap <= 0.25 G (0.47 ms). -> TODO: a
  `ProcessRunway` behind the `Runway` protocol.
- A process does not help: gap >= 0.75 G (1.40 ms). -> the cost is
  machine-wide; no TODO for a process.
- Between: a process recovers part; record the share.

Confounds: the twin plans flat out, harder than the real planner; it
holds its own CUDA context (planner-only takes copy nothing, so it
launches almost no GPU work); one run.

### 2026-12-22 16:10-16:12 · Step 4 run stopped: low memory
What: `run_twin.sh` started `twin_planner` at 16:10:44. It was planning
by 16:11:10, when `twin_inline` started. At about 16:11:30, while
`twin_inline` was still loading (the text encoder) and `twin_planner`
was in its first round, Claude Code stopped the job because the system
was critically low on memory. Both processes ended, and no
`twin_inline` step was taken. Afterwards 18.9 of 31.9 GB was free.
Not a code failure: two full runs, each with its data, encoder and
4 GiB RAM feature cache, do not fit beside the rest of the machine's
load. Partial directories `twin_planner/` and `twin_inline/` were left
in place. Not retried without the human's OK (the project's rule for
low-memory stops). A retry would shrink the planner process
(`feature_cache.ram.capacity_mib` small: it embeds nothing) and watch
free RAM.

### 2026-12-22 17:57-18:01 � Step 4 retried with a lighter planner process; ran clean
The human OK'd a retry (they suspect a periodic Windows service, not
the runs, for the earlier memory use). The partial directories were
renamed `twin_planner_stopped1/` and `twin_inline_stopped1/`. Before
that, they showed the planner-only process finishing a 3,000-step round
in ~14 s and then running a GPU validation pass and a checkpoint, a
GPU load the design did not intend. Two deviations, both made before
the retry:
- `configs/twin_planner_input.yaml`: one round of 60,000 steps (was 12
  rounds of 3,000), so there are no validation or checkpoint stops
  while `twin_inline` runs; `feature_cache.ram.capacity_mib` 256 (was
  4,096).
- `run_twin.sh`: a watchdog logs free RAM every 3 s (`ram.csv`) and
  stops both processes below 3 GB.

Run: `twin_planner` started 17:57:34, was planning by 17:57:57, when
`twin_inline` started. `twin_inline` ended 17:59:30 (exit 0) with the
planner still planning, and `twin_planner` ended 18:01:45 (exit 0). Free
RAM never dropped below 12.4 GB, so the watchdog never fired. The planner
made 60,000 plans in ~228 s, at 3.7 ms mean (`twin_planner/profile/
plans.csv`): ~1.6x the rate the real planner needs at one plan per
~6 ms step. Driver log: `twin_driver.log`.

## Results

All medians over steps 500-5,999 less the probe windows (4,400 steps per
arm, one run per arm, B 1,024). Tables: `results/contention.csv`,
`results/kind_gaps.csv`, `results/arms.csv`, `results/probes.csv`,
`results/log_rates.csv`. Noise: the 0.5 ms pair differs by 0.14 ms in
host time (6.49 vs 6.63) and 0.14 ms in wall; the parent's per-kind
bound was 0.18 ms, used here.

**Secondary check: every kind is sync-free after 3c.** No kind's probe
steps grow by the 1 ms rule in any arm (largest arm median growth 0.24
ms; `probes.csv`), against 5 of 10 kinds syncing in the parent's pinned
arm. The GPU is now sometimes behind the host (`gpu_behind_frac` 0.26-
0.34 threaded, 0.05 inline; parent 0.0-0.05): the host runs ahead.
Wall at today's 0.5 ms is 6.86 ms (parent: 8.83 base, 8.31 pinned
what-if), with the same config at a different commit.

| arm | interval | host ms | gap to inline | gap / gap(0.5) | wall ms | plan ms (p90) | starved |
|---|---|---|---|---|---|---|---|
| inline | - | 4.28 | 0 | - | 7.62 | (3.64 as wait) | (all, by construction) |
| si0p5 | 0.5 ms | 6.49 | 2.21 | 1.00 | 6.86 | 5.37 (7.24) | 4.6% |
| si0p5_rep | 0.5 ms | 6.63 | 2.35 | 1.06 | 6.99 | 5.44 (7.36) | 4.4% |
| si1 | 1 ms | 6.15 | 1.87 | 0.85 | 6.31 | 4.38 (5.70) | 3.2% |
| si2 | 2 ms | 6.14 | 1.87 | 0.84 | 6.30 | 4.35 (5.66) | 3.4% |
| si5 | 5 ms | 6.19 | 1.91 | 0.86 | 6.34 | 4.41 (5.74) | 3.4% |
| si20 | 20 ms | 6.09 | 1.82 | 0.82 | 6.28 | 4.30 (5.52) | 3.4% |

(gap / gap(0.5) against `si0p5`; against the pair's mean, 2.28 ms, the
1-20 ms arms are 0.80-0.84.)

- **Hand-off frequency explains ~15% of the gap, all of it between 0.5
  and 1 ms.** From 0.5 to 1 ms the gap falls 0.34 ms (beyond noise);
  from 1 to 20 ms it moves 0.09 ms at most (within noise). The same
  step lowers planning 5.4 -> 4.4 ms (inline planning: 3.6 ms) and wall
  6.86 -> 6.31 ms (-8%).
- **The rest of the gap, ~1.8-1.9 ms, does not move with the interval**,
  in every kind alike (`kind_gaps.csv`: 1.8-2.3 ms per kind at 1-20 ms).
- **The planner falls behind 3.2-4.6% of takes in every threaded arm**,
  above the 1% bar, steady over the run (after-step-500 rates equal the
  whole-run rates; worst 500-step window 19-29 starved). The parent
  measured 0.8% at this B: steps are now faster (wall 6.3-6.9 vs 8.3
  ms) than threaded planning's p90 (5.5-7.4 ms). The waits are short
  (median wait 0.01-0.08 ms).
- **Threaded still beats inline on wall** by 8-17% (6.28-6.99 vs 7.62
  ms), though inline's host time is 1.8-2.3 ms lower: inline pays its
  3.6 ms planning serially.

**Step 2: dummy-thread pair** (`results/dummies.csv`,
`results/kind_gaps.csv`; inline runway, B 1,024, one run per arm).
Controls 4.22 and 4.29 ms host (|difference| 0.07 ms, so noise = 0.18
ms); the morning `inline` was 4.28 ms, so no drift over the day.

| arm | second thread | host ms | gap to controls | gap / G | wall ms |
|---|---|---|---|---|---|
| inline_ctl | none | 4.22 | -0.04 | - | 7.54 |
| inline_ctl2 | none | 4.29 | +0.04 | - | 7.63 |
| dummy_spin | pure Python, holds the GIL | 13.41 | 9.16 | 4.9 | 25.34 |
| dummy_copy | numpy copy, GIL released, ~8.4 GB/s | 5.81 | 1.55 | 0.83 | 10.26 |

(G = 1.87 ms, the planner thread's gap at 1-20 ms.)

- **A GIL-holding thread at the planner's duty costs 4.9 G**, in every
  kind alike (9.1-9.3 ms per kind). The real planner costs 1 G, so it
  holds the GIL for much less of its 4.4 ms than the spinner does.
- **A GIL-releasing copier costs 0.83 G** (1.6-2.0 ms per kind, the
  same per-kind spread as the planner's 1.8-2.3 ms), above the 0.75 G
  line. Its wall rises 2.7 ms, more than its host time, because inline
  planning (the wait) slows too.

**Step 3: the planner's GIL share, bytes, and two more dummies**
(`results/gil_mem.csv`, `results/plan_mem_kinds.csv`,
`results/dummies.csv`; steps 500+; one run per arm).

| measure | value | against |
|---|---|---|
| planner-only: GIL held share of wall (10,652 wakes) | 0.089 | |
| planner-only: wall per plan | 3.69 ms | |
| **t_p, the planner's GIL time per plan** | **0.33 ms = 0.18 G** | GIL rule: >= 1.4 ms; not-GIL rule: <= 0.47 ms |
| inline runway: GIL held per step (training + planning) | 0.119 x 7.70 = 0.92 ms | |
| threaded runway: GIL held per step (training + planner) | 0.224 x 6.30 = 1.41 ms | |
| bytes per plan: peak traced + bay + draft (medians) | 0.97 + 0.35 + 0.01 = 1.33 MB | |
| **the planner's byte floor at one plan per 6.3 ms** | **0.21 GB/s** | trickle 2.8 GB/s (13x) |
| dummy_sort gap (GIL-free, in-cache, duty 0.69) | 0.07 ms = 0.04 G | core-sharing rule: >= 1.4 ms |
| dummy_trickle gap (~2.8 GB/s) | 0.15 ms = 0.08 G | noise 0.18 ms |

- **The planner holds the GIL for about 9% of its planning time**, 0.33
  ms of each 3.7 ms plan. The rest of its time the GIL is free, so its
  numpy work mostly releases it, or its holds are shorter than the
  sampler's 0.05 ms resolution.
- **The training thread holds the GIL little too.** The inline runway's
  0.92 ms per step covers training and planning together, against 4.3
  ms of host time and 3.6 ms of planning. Torch's Python bindings
  release the GIL inside each op.
- **The planner's bytes are small and fit in cache.** The peak is 0.75-
  0.98 MB by kind (`plan_mem_kinds.csv`); the bay is 0.35 MB at every
  kind; drafts are 0.01-0.03 MB. That is ~0.2 GB/s at the threaded rate,
  even if each byte were moved several times.
- **A GIL-free thread costs nothing at the planner's duty unless it
  streams DRAM hard.** sort: 0.07 ms; trickle at 2.8 GB/s: 0.15 ms (both
  within noise); copy at ~8.4 GB/s (step 2): 1.55 ms.
- The sampler's own cost: inline_gil 4.33 ms host against the controls'
  4.22-4.29; si5_gil 6.15 against si5's 6.19. Within noise.

**Step 4: the process twin** (`results/dummies.csv`, `results/arms.csv`;
steps 500+ less probe windows, 4,400 steps; one run). Controls are the
mean of inline_ctl and inline_ctl2.

| measure | controls | twin_inline | change |
|---|---|---|---|
| **host ms per step** | 4.25 | 4.89 | **+0.64 = 0.34 G** |
| of which bwd_opt (host) | 2.29 | 2.72 | +0.42 |
| of which fwd_loss (host) | 1.28 | 1.39 | +0.11 |
| of which assemble | 0.28 | 0.36 | +0.08 |
| inline planning (wait) | 3.62 | 4.03 | +0.41 |
| GPU ms per step | 7.59 | 8.73 | +1.14 |
| wall ms | 7.58 | 8.73 | +1.14 |

- **A planner in another process costs the training thread 0.64 ms of
  host time per step, against 1.87 ms (G) as a thread**: it removes
  about two thirds of the gap. 0.64 ms lies between the two pre-
  registered lines (0.47 and 1.40 ms).
- Most of what is left is in backward and optimizer host time (+0.42 ms),
  where the training thread launches the most kernels.
- The GPU time per step rose 1.14 ms too, although the planner process
  launches no GPU work while planning (`take` copies nothing). It holds
  its own CUDA context and a 2.7 GiB resident set on the same GPU. Not
  explained here.
- The twin is harsher than a real process planner would be in two ways:
  it plans ~1.6x as often, and its main thread spins on
  take/release, so the process keeps two cores busy, not one.

## Conclusions

Draft verdicts, awaiting the human's review.

- **Problem: not met.** No interval brings the gap to <= 25% of
  gap(0.5) (best: 82%), and starved takes are 3.2-4.6% in every
  threaded arm (bar: <= 1%).
- **Hypothesis H (hand-off frequency): refuted as the main cause.** At
  5 and 20 ms the gap is 86% and 82% of gap(0.5), above the 75% rule.
  Hand-off does cost something: ~0.34 ms of host, 1 ms of planning and
  0.55 ms of wall, all recovered by any interval >= 1 ms.
- **By the pre-registered branch** ("H refuted"): the remaining ~1.9 ms
  is GIL serialization (the planner holding the GIL for its Python
  work) or shared hardware, not yet separated; the next step is the
  dummy-thread pair (inline runway plus a pure-Python spinner at the
  planner's duty cycle, vs a numpy copier that releases the GIL) before
  any process-planner work.
- **Not pre-registered, for the human's decision:** raising
  `PLANNER_SWITCH_INTERVAL_S` from 0.5 ms to any value >= 1 ms (Python's
  default, 5 ms, is within noise of the best) is a free -8% wall and
  -1.2 points starved. The 0.5 ms setting was chosen to help the planner
  keep up; this data says it does the opposite.
- **Secondary: met.** Slice 3c removed every sync the parent found; no
  kind syncs in a real run.
- **Step 2, by its pre-registered rules: "Hardware".** gap(copy) = 0.83
  G >= 0.75 G, so memory-bandwidth sharing alone *can* cost as much as
  the planner does. A planner process would not remove that part. Two
  limits on the claim:
  - The copier streams ~8.4 GB/s on average. The planner's own traffic
    is not measured and is likely far lower, so this shows the
    mechanism is big enough, not that the planner uses it.
  - The GIL is not ruled out. The spinner shows that holding it costs
    up to 4.9 G, and no rule here measures how long the planner
    holds it.
  Pre-registered next step: measure the planner's memory traffic
  (bytes written and read per plan, from the bay and draft sizes, or a
  copier swept down to that rate). A complementary probe: the
  fraction of each plan the planner holds the GIL.
- **Step 3, by its pre-registered rules: none of the three mechanisms.**
  - Not the GIL's hold time: t_p = 0.33 ms = 0.18 G <= 0.25 G.
  - Not core sharing: gap(sort) = 0.04 G.
  - Not bandwidth: the planner's byte floor (0.21 GB/s) is 13x below
    trickle's 2.8 GB/s, and gap(trickle) is within noise.
  So step 2's "Hardware" verdict was the mechanism's size, not the
  planner's: only a thread streaming ~8 GB/s pays it.
- **What is left (not pre-registered; for the human).** The gap is not
  the planner holding the GIL long, and not hardware. It fits the cost
  of passing the GIL back and forth. Both threads release and retake
  the GIL thousands of times a step: every torch op on the training
  side, and the planner's numpy calls. Each retake that finds the
  other thread holding it waits for the next release, and each hand-off
  costs a thread wake on Windows. This is the "convoy effect" of
  frequent releasers beside a busy thread (Beazley, "Understanding the
  Python GIL", PyCon 2010). It would also explain why the interval
  barely matters above 1 ms: the holds are short, so the interval
  rarely fires. Two cheap ways to separate it from the remaining
  alternatives (CUDA driver locks from the planner's event queries, the
  allocator):
  - a "flicker" dummy: tiny Python work between GIL-releasing calls, at
    the planner's duty, with no CUDA and few bytes;
  - a dummy that only polls CUDA events at the planner's rate.
  If flicker costs ~G, the fix is fewer GIL round trips: a planner
  process (no shared GIL), fewer and larger numpy calls per plan, or a
  free-threaded Python build later.
- **Step 4, by its pre-registered rules: between. A process recovers
  part of the gap, about 66% (0.64 ms left of 1.87).** The figure is
  likely an upper bound on what a real process planner would leave: the
  twin plans 1.6x as often, keeps a second core busy, and holds a second
  CUDA context and resident set. It does not separate the GIL hand-off
  account from the alternatives. It does show that most of the cost
  comes from sharing the interpreter.
- **Decision (the human's, per the step-back entry): record it as a
  top-level TODO and move on.** `src/training/TODO.md` gets a
  `ProcessRunway` behind the `Runway` protocol, with no CUDA context in
  the planner process. No architect session now: performance is not on
  the critical path.

## Open questions

- The remaining ~1.9 ms: step 3 rules out long GIL holds, core sharing
  and bandwidth. The leading candidate is the cost of GIL hand-offs
  between two frequent releasers (not measured: the sampler cannot see
  holds under 0.05 ms). The alternatives left are CUDA driver locks and
  the allocator. The flicker and event-polling dummies would separate
  them.
- The planner now starves 3-5% at B 1,024 because steps got faster:
  whichever fixes the contention must also make planning fit inside a
  ~6 ms step (threaded p90 5.5-7.4 ms).
