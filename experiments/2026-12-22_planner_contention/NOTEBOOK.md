# Planner contention: does the switch interval slow the training thread?

**Status:** proposed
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
3. `python experiments/2026-12-22_planner_contention/analysis/summarize.py`
4. Each run's recorded `run_config.yaml` is copied to `configs/<arm>.yaml`.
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

## Results

## Conclusions

## Open questions
