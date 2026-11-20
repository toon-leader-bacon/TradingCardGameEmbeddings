# TODO (resident training)

Open work on `ResidentTrainer`. The plan's Later list
(`plans/resident_training.md`) moves here when v1 closes out.

## Throughput

- [ ] **Capture each source's step as a CUDA (HIP) graph.** Planned and
  prototyped in `plans/graphed_steps.md` (stages A1-A3 done 2026-11-19:
  everything captures, graphed and eager runs are bitwise identical).
  Graphs give 1.6x at B = 512 and 1.2x at B = 1,024, but nothing at
  B >= 2,048, where the eager step is already GPU-bound; a replayed graph
  on this ROCm build carries ~0.6-1.2 ms of GPU time of its own. The batch
  size is now chosen (below), so this can resume at B = 1,024.

- **Batch size: B = 1,024** (`groups_per_batch: 512`, k = 2), chosen
  2026-11-19. A 60 s fixed-time check (MTG and Lorcana, decks and teacher
  neighbours, each source alone, 2 seeds, square-root lr scaling from
  3e-4 at B = 512) found every score within ~0.01 from B = 512 to 4,096,
  about the seed spread, small sources included. The eager step costs the
  same ~2.5 ms at 1,024 as at 512, so 1,024 doubles throughput (~400k
  cards/s) for free; larger B bought nothing measured. MTG teacher
  neighbours peaked at ~15 s and then declined in every arm, so serious
  runs need scoring during training and best-checkpoint selection.

- Built 2026-11-19 (eager): fused AdamW, cached batch-layout masks
  (`_layout_masks`), and a lean `info_nce_on_device` (no -inf, no
  `where` guards). Not worth it, measured 2026-11-17: `randint` slots
  (uniform weights only) and a scaled-`rand` single-neighbour pick
  (k = 2 only) save 1-2% and would fork the code paths the variant-weight
  and larger-k experiments need; `searchsorted` on a cached CDF instead
  of `multinomial` saves only 0.5%.

## Self pairs and misfits

Built 2026-11-20 (README, "Self pairs and misfits"). Default for the
serious run: `self_pairs` at DATA:self_pairs 8:1, in place of `misfits`
(checks and open questions: `experiments/TODO.md`, "Self-pair weight").

- [ ] **Count cards whose V texts are all identical**, per self-pair
  source: their positive pair teaches nothing. Today only per-slot
  `VariantTally` counts exist.
- [ ] **Self pairs inside deck/star batches** (a toggle on those kinds),
  if self pairs as their own source help.
- [ ] **A `--check` warning for a self-pair split with exactly one
  card**: every batch is that card alone (no negatives; loss and
  baseline 0).
- [ ] **A small NamedTuple for assembly's deferred derived sources**, if
  that path grows.
- [ ] **One shared frozen-split-masks helper** for `CardRows`
  (`_frozen_masks`) and `GameCoverage.__post_init__`, which repeat the
  copy, freeze and wrap steps.
