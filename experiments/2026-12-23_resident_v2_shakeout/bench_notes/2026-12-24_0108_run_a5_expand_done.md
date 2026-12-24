# 2026-12-24 01:08 · run a5_expand done

**Run:** a5_expand (an every-card `expand` mod at rate 0.5) · **Config:** `configs/a5_expand.yaml` · **Exit:** 0 · **Duration:** 4 min 18 s (00:40:14-00:44:32; assembly 180 s)

## Key numbers

- 10.5 ms/step (as a1). Planner starved on 7% of steps (a1 26%), 1.5 plans ready.
- Profiler medians: whole step 8.5 ms, GPU 9.2, loss_of 4.9.
- Slots: 29.5% of P (a1 29.1%): the expansion added ~1.5% more slots. No expansions refused.
- W4 share 68% below 1.0x; median 0.942x.

## Where the data is

`data/runs/2026-12-23_resident_v2_shakeout/a5_expand/`; `logs/a5_expand.log`, `logs/a5_expand.ram.csv`

## First observations

The expand mod ran (its chain is in the recorded config) and refused
nothing, but it barely changes the batch: under the tree chunker most
cards' chunks seem already at the depth expand would open. How many
cards it touched is not logged. No cost to the step.

## Resources and timing

Min free RAM 5.16 GB.
