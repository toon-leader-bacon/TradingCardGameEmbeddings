# 2026-12-24 01:07 · run a4_inline done

**Run:** a4_inline (planner_runway 0: plans made on the training thread) · **Config:** `configs/a4_inline.yaml` · **Exit:** 0 · **Duration:** 4 min 18 s (00:35:54-00:40:12; assembly 182 s)

## Key numbers

- **9.5 ms/step**: faster than the threaded runway's 10.5 (a1) and 10.5 (a7). Starved on every step by definition (no plan is ever ready ahead).
- Profiler medians: whole step 8.9 ms, of which "wait" (the inline plan) 4.6 ms and loss_of 1.9 ms; GPU time 2.4 ms.
- Slots, cards and VRAM as a1 (29%, 100%, 3.81 GiB reserved).
- W4 share 70% below 1.0x; median 0.941x.

## Where the data is

`data/runs/2026-12-23_resident_v2_shakeout/a4_inline/`; `logs/a4_inline.log`, `logs/a4_inline.ram.csv`

## First observations

With the planner on the training thread, loss_of falls from 5.3 ms
(a1) to 1.9 ms and the profiler's GPU time from 10.1 to 2.4 ms. The
whole step is still slower than the 6.4 ms a2 reaches. One candidate
reading, not tested tonight: with a planner thread running, the
training thread's host work (the kernel launches in loss_of) is slowed
by contention for the interpreter, and the GPU waits on it. If that
holds, the runway costs more than it hides at this step length.

## Resources and timing

Min free RAM 4.94 GB.
