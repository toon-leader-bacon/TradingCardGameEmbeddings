# Throughput roadmap (memory note, not an architect plan)

Written 2026-12-24 after `experiments/2026-12-23_resident_v2_shakeout`, at
the user's request, to record the agreed order of the training-speed work.
Each step gets its own design (architect / design-recipe) or experiment when
it starts; this file only keeps the order and the starting numbers.

## Where we are

| code | ms/step at B 1,024 | note |
|---|---|---|
| prototype resident trainer (Nov) | ~3.4 | one pooled vector per card, head only |
| resident_v2 on main, before the chunk refactor | not measured | |
| chunk_refactor, 2026-12-21 profile | 8.8 | 37 dojos |
| shake-out, P 32k | 10.5 | GPU busy at start of 97% of steps |
| shake-out, P 24k (now the default) | 7.5 | host ~6.5 ms, GPU ~6.7 ms: near balance |

## Order

1. **Slot budget 24k. Done** (2026-12-24, `configs/resident_v2/scale_full.yaml`).
2. **Step syncs. Done 2026-12-24.** The six metric syncs were removed (commit
   "Metric dojos: no host sync ..."). Sparse 30 ms probes then showed no
   step waiting for the GPU; the host waits only at the task staging ring
   (3 slots, the designed backpressure). Speed was neutral, as expected: at
   24k the step is GPU-bound (~7 ms GPU span). Details are in the shake-out Log,
   2026-12-24 10:20. Original note follows.
   Each step should only queue work and never wait for the
   GPU. The main bay copy is already pinned and on a side stream. Known
   remaining sync: the metric reduction's boolean-mask indexing
   (`src/dojos/resident/metric/metric_reductions.py`, `embeddings[real]`),
   used by ~38% of steps. Others are unknown, so start with an audit:
   `torch.cuda.set_sync_debug_mode("warn")` in a short run. Then replace
   each sync with fixed-shape ops. On its own this is worth little at 24k
   (host and GPU are near balance). It matters as the precondition for
   step 4 (no sync may sit inside a captured graph) and once step 3 cuts
   host time.
3. **Planner processes: build `ProcessRunway` (pool-ready).** Changed
   2026-12-24 from "experiment" to "build": the comparison was already
   made in `experiments/2026-12-22_planner_contention`, step 4. A
   planner-only process beside inline training left 0.64 of the thread's
   1.87 ms host cost (about 2/3 recovered).
   That experiment ruled out long GIL holds, core sharing and bandwidth.
   The leading account is GIL hand-off between two frequent releasers.
   The shake-out still shows it: `loss_of` 3.3-3.7 ms threaded vs 2.0
   inline. Processes also allow several planners at once, which graph
   capture will need. The plan is in `plans/process_runway.md`, and a
   short benchmark (thread vs process x1/x2 at P 16k and 24k) is the
   acceptance check, not an experiment.
4. **Graph capture.** The big one; the lessons are in `plans/step_planner.md`,
   "Later: graph capture". Packed slots give fixed shapes. It needs
   steps 2 and 3 first.

**Update 2026-12-29.** Step 4 is built in another form: the step
program (`plans/archive/step_program.md`), one step shape for every
dojo, mixed steps (`reserved_shares`) and `step: mode: graph`, behind
`run: engine: program`. Its 5c benchmark on p0_smoke: mixed graph 33
ms/step, ~32k cards/s, ~19k examples graded/s, against the runway's
~12-14 ms, ~72k and ~48k. Step 3 needs a fresh look: the program engine
composes inline (19.3 ms a mixed step, overlapped with the replay), so
the open question is a planner thread or process for composing, not for
the runway. Next order (`src/training/TODO.md`, "Resident trainer"):
fewer head banks, cheaper composing, the shares' wasted room, then the
parity experiment.

Set aside: assembly time (~3 min a run; the user's call, a non-issue for long
runs). Rotation policy: `src/training/TODO.md`, for a later architect session.
