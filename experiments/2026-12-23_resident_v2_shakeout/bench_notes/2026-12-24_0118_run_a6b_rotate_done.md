# 2026-12-24 01:18 · run a6b_rotate done: rotation works, but only deck dojos were trained

**Run:** a6b_rotate (vram_budget_mib 4700, exhaustion_rotation passes 1) · **Config:** `configs/a6b_rotate.yaml` · **Exit:** 0 · **Duration:** 4 min 9 s (01:09:29-01:13:38; assembly 185 s)

## Key numbers

- **The StageManager rotated:** 3 training windows (01:12:34, 01:12:50, 01:12:56) and 8 transfers, 2 of them staged ahead (0.32 GiB in 449 ms with no compute stall; one empty).
- **But each window trained only `decks.*` dojos: 7, then 6, then 5.** All 4,000 profiled steps are deck steps over 7 dojos; rounds.csv scores 5 dojos (a1: 152). The other ~145 dojos never got a window.
- 10.5 ms/step; **starved 41%** (a1 26%), 0.65 plans ready.
- VRAM: peak 2.58 GiB allocated, 3.42 GiB reserved; planned and resident 4.19 GiB of the 4.59 GiB budget.
- **One transfer is logged with a negative duration:** "boundary: 0.794 GiB in -436.4 ms, compute stalled 30.6 ms", right after the 449 ms ahead transfer.
- The 5 scored dojos: all below 1.0x, median 0.837x (not comparable with the 152-dojo arms).

## Where the data is

`data/runs/2026-12-23_resident_v2_shakeout/a6b_rotate/`; `logs/a6b_rotate.log`, `logs/a6b_rotate.ram.csv`

## First observations

Three W findings in one run:
1. The swap path works: windows change, ahead transfers overlap compute
   (0 ms stalled), and the budget holds (4.19 of 4.59 GiB).
2. **Exhaustion rotation with one pass is not usable on this corpus.** A
   window is held until its dojos have seen every example once, and
   the deck dojos of the large games (MTG 7.2M decks, Slay the Spire 2
   6.0M) take far longer than any run tonight. Everything else waits
   behind them. The window also shrank from 7 to 5 dojos as dojos left
   it, with no new dojo let in. That is either the policy's rule or a
   gap in it; not read tonight.
3. A transfer's timing can come out negative, which suggests its
   start and end are taken from different events or clocks.

## Resources and timing

Min free RAM in `results/runs.csv`. Queue empty at 01:13.
