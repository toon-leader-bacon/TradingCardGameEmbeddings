# 2026-11-29 18:05 · Q6 follow-up done: shuffled slot classes (3 seeds + scoring)

**Runs:** field_slots_shuffled at seeds 0, 1, 2; 100k steps · **Exit:** 0 for
all 3, scoring 0, summarise_q6 and q6_secondary 0 · **Queue:** 17:04-17:41
training, 17:41-18:01 scoring (one try each, no incidents)

## Key numbers

From `results/q6_arms.csv`, `results/q6_tests.csv` and `results/q6_secondary.csv`.
Pool = held-out-anchor deck AUC, macro over the 9 pool games other than
Dominion; U5 = deck AUC (all view) over the five U5 games; 0.5 = chance.
3-seed thresholds (field_meanpool's SD): pool 0.0058, U5 0.0059.

| arm (3 seeds) | pool | U5 deck | Gundam deck |
|---|---|---|---|
| field_meanpool | 0.8681 ± 0.0003 | 0.6236 ± 0.0036 | 0.630 ± 0.009 |
| field_slots_flat | 0.8775 ± 0.0022 | 0.6688 ± 0.0046 | 0.668 ± 0.008 |
| **field_slots_shuffled** | 0.8759 ± 0.0021 | 0.6222 ± 0.0024 | 0.608 ± 0.016 |
| frozen_mean (reference) | - | 0.6406 | 0.575 |

Pre-registered tests (3-seed means):
- field_slots_flat − field_slots_shuffled: pool +0.0017 (0.29 thresholds),
  **U5 +0.0466 (7.92 thresholds, passes)**;
- field_slots_shuffled − field_meanpool: **pool +0.0078 (1.34, passes)**, U5
  −0.0014 (−0.23).

Per U5 game, deck AUC all view (shuffled; flat; meanpool): Gundam 0.608; 0.668;
0.630 · Hearthstone 0.588; 0.624; 0.583 · Flesh and Blood 0.582; 0.597; 0.565
· One Piece 0.685; 0.826; 0.758 · Lorcana 0.647; 0.629; 0.582.

Field retention (full probe, mean over TEST games; shuffled; flat; meanpool;
frozen): cost 0.669; 0.680; 0.481; 0.572 · type 0.953; 0.920; 0.894; 0.964 ·
rarity 0.894; 0.632; 0.743; 0.969.

## Where the data is

Runs `data/runs/2026-11-27_card_granularity/field_slots_shuffled{,_s1,_s2}/`;
consoles `logs/<run>.log`; scoring `logs/scoring_shuffled.log`; the per-game
relabelling `results/slot_shuffle.csv`. Configs in `configs/` replaced by
each run's `resident_config.yaml`.

## Timing and memory

Train 706-724 s; peak VRAM allocated 1.98 GiB, working set 3.38 GiB;
scoring 364-405 s per head.

## First observations

- Shuffling the class labels per game leaves the pool gain over
  field_meanpool in place and removes the whole U5 gain. Shuffled U5 is
  level with field_meanpool and below the frozen mean.
- Gundam falls below field_meanpool (0.608 against 0.630), and One Piece
  falls the most (−0.14 against flat). Lorcana is the one U5 game where
  shuffled is above flat (0.647 against 0.629).
- The shuffled heads keep as much card information as flat, or more:
  rarity 0.89 against 0.63.
