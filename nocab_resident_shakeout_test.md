# Resident trainer shake-out test (2026-11-17)

Engineering shake-out of `ResidentTrainer` (`src/training/resident_training/`,
plan `plans/resident_training.md`): looking for bugs over a long, full-scale
run and measuring throughput, VRAM and the bottleneck. Not an experiment and
not tuned; quality numbers are only a sanity check.

Code at commit `0e15979` (branch `residency_training`).

## Runs

| | Smoke | Shake-out |
|---|---|---|
| Config | `configs/resident/smoke.yaml` | `configs/resident/shakeout.yaml` |
| Run directory | `data/runs/resident_smoke` | `data/runs/resident_shakeout` |
| Sources | MTG teacher neighbours + decks, FaB teacher neighbours (3) | all 15 teacher_vs_real_pairs games x {teacher neighbours, decks} (30) |
| Diet weights | 160 / 80 / 62 | main_T's per-game weights, same for both kinds |
| Variants (V) | 1 (canonical) | 4 (canonical, low, medium, high ladder) |
| Batch | G = 256, k = 2, B = 512 | same |
| Steps | 2 rounds x 2,000 | 10 rounds x 100,000 (1M) |
| Optimizer | AdamW head_lr 3e-4, wd 0.01, warmup then cosine to 0.1, no clipping | same (warmup 2,000) |
| Model / cache | main_T's ModernBERT-base + whitening + residual MLP head (D = 256); feature cache RAM + main_T's disk tier, no VRAM tier | same |
| Result | passed, exit 0 | passed, exit 0 |

Both ran on the RX 6800 (ROCm venv). Neither hit an error, a crash or a
clipped step.

## Throughput

Shake-out, 500 timing windows of 2,000 steps (the first, 4.85 ms/step,
holds warm-up and is excluded):

| per step | median | range |
|---|---|---|
| wall ms/step | **3.46** | 3.40 - 3.78 |
| cards/s | 148k | 135k - 151k |
| steps/min | ~17.3k | |
| 100k-step round | 347 s | 346 - 352 s |

- 10k steps take ~35 s, against the plan's target of <= 60 s and the
  object trainer's main_T at ~600 s: **about 17x faster**.
- The smoke run (3 sources, V = 1) ran at 3.33 ms/step, so 30 sources and
  V = 4 cost almost nothing: the slot draw and gather are the same work at
  any V, and choosing a source is a host-side index.
- Total wall time for 1M steps: 12:20:01 -> 13:19:38 (~60 min, including
  ~1.5 min of startup with a warm cache).

## Bottleneck: the host (CPU) side

| per step (median) | ms |
|---|---|
| host total | 3.31 |
| - draw (batch draw) | 0.39 |
| - forward (X gather, head, loss) | 1.05 |
| - backward (zero_grad, backward) | 1.48 |
| - optimizer (AdamW step) | 0.38 |
| GPU stream (start to end event per step) | 1.45 |
| backlog at each window's close | 0.86 ms total |

- Host time is ~96% of wall time, and the device's backlog when each
  window closes is under 1 ms: the GPU always keeps up with the host.
- Windows performance counters (sampled every ~13 s from outside the
  process) agree: GPU compute engine **~53% busy** (median; 15-53% range,
  the low reading during startup), and the process kept **~1.6 CPU
  cores** busy (one Python thread plus the sampler).
- The GPU is ~2.3x faster than the host can feed it at B = 512. The host
  cost is per kernel launch, not per card, so host ms/step should stay
  nearly flat as the batch grows while GPU ms/step grows roughly
  linearly.

How the numbers are taken (`src/training/resident_training/step_timing.py`):
host time is `perf_counter` around each part of the step; GPU stream time
comes from two CUDA events per step (a preallocated ring), read only when a
window closes; backlog is how long that close waited for the device. A CUDA
test runs the trainer's steps under `torch.cuda.set_sync_debug_mode("error")`,
so the probes are confirmed not to add a host-device sync per step.

## VRAM

| | GiB |
|---|---|
| allocated, peak (`samples.csv`) | **2.19** |
| reserved, peak | 2.24 |
| allocated at the first sample | 2.09 |
| dedicated, as Windows reports it | 2.61 (flat) |

Flat from the first round to the last: no growth over 1M steps. It holds
ModernBERT (frozen, unused while training), X for all 15 games at V = 4,
and all 30 positive structures, including MTG's 5.7M TRAIN decks
(the smoke run, V = 1 and 3 sources, peaked at 1.27 GiB). There is a lot of
room on the 16 GB card for larger batches.

## Startup costs

| | Cold | Warm |
|---|---|---|
| Positive structures, all 30 sources | ~45 s (mostly deck-snapshot counts) | similar |
| X, all 15 games, V = 4 | **~22 min** (230 - 525 texts/s) | **~65 s** (5,000 - 7,000 texts/s) |

- The cold build only happens for texts the feature cache has never seen
  (here: the three new variant slots for every card). They are written to
  the disk tier, so later runs with the same recipes are warm.
- 230 - 525 texts/s is slow for ModernBERT-base on this GPU and worth a
  look before adding new recipes or games. MTG alone took 486 s for 104k
  new texts.
- MTG X at V = 1 was also partly cold in the smoke's `--check` (1,395
  texts/s, 34,665 cards; the binder has grown since main_T warmed it), then
  warm (5,802 texts/s).

Structure sizes (TRAIN / TEST groups kept at k = 2) include MTG decks
5,719,236 / 714,543, Hearthstone decks 660,911 / 82,611 (797 / 78 dropped
as too small), Pokemon decks 355,396 / 44,579, Yu-Gi-Oh decks 150,178 /
18,810, MTG teacher anchors 25,518 / 3,245. No split was empty; drops
were negligible everywhere.

Every variant slot changed every card's text (0 texts equal to the
canonical in slots 1-3, 0 step failures) for all 15 games.

## Learning (sanity check only)

Normalized train loss (mean of loss / baseline per step, per round):
0.71, 0.64, 0.63, 0.62, 0.61, 0.60, 0.59, 0.59, 0.58, 0.58.

Final TEST loss / baseline (1.0 = learned nothing), round 9:

| game | teacher neighbours | decks |
|---|---|---|
| mtg | 0.60 | 0.65 |
| yugioh | 0.62 | 0.80 |
| pokemon | 0.75 | 0.91 |
| hearthstone | 0.64 | 0.81 |
| flesh_and_blood | 0.60 | 0.71 |
| digimon | 0.67 | 0.65 |
| one_piece | 0.76 | 0.67 |
| slay_the_spire_2 | 0.92 | 0.83 |
| star_wars_unlimited | 0.94 | 0.90 |
| dragon_ball_masters | 0.89 | 0.83 |
| gundam | 0.86 | 0.91 |
| dragon_ball_fusion_world | 0.86 | 0.75 |
| lorcana | 0.97 | 0.89 |
| battle_spirits_saga | 0.96 | 0.89 |
| dominion | 1.03 | 1.01 |

Smoke run (V = 1, 4,000 steps): MTG teacher neighbours 0.48, MTG decks
0.65, FaB teacher neighbours 0.58.

## Observations and open items

1. **Dominion never learns** (~1.0 on both kinds, train and TEST). The
   object trainer's main_T shows the same (1.01 decks, 1.09 teacher
   neighbours at round 7), so it is a property of the data, not the
   resident trainer. Likely cause: Dominion "decks" are near-random
   10-card kingdoms, so co-occurrence carries little signal.
2. **Small games plateau after round 0**, and Lorcana's teacher-neighbour
   TEST loss drifts slightly up (0.93 -> 0.97). Mild overfitting or
   interference at low diet weight; a diet / batch question, not a bug.
3. **Cold X build is slow** (230 - 525 texts/s); see "Startup costs".
4. **`encoder.pt` holds CUDA tensors** (saved from the GPU model's
   `state_dict()`). The project's loader passes `map_location="cpu"`, but a
   plain `torch.load` on a CPU-only machine would fail. Saving CPU copies
   would make the file portable.
5. **Checkpoints are 576 MB each**: `encoder.pt` includes the frozen
   ModernBERT weights, as on the object path. With `keep_round_encoders`
   that is ~5.8 GB per 10-round run. Saving only the trainable weights
   needs a loader change.
6. `latest/` loads standalone with `load_checkpoint_model` (checked on the
   smoke run: head weights match what was saved).

## Next: batch size (for discussion)

- At B = 512 the GPU does ~1.45 ms of work per 3.46 ms step. Since host
  cost per step barely depends on B, G of roughly 600 - 1024 (B ~ 1.2k -
  2k) should bring GPU and host time close to parity, with more cards per
  second for about the same wall time per step.
- `torch.compile` or CUDA graphs (plan's Later list, item 12) attack the
  host side directly; the two levers stack.
- Larger batches also change the training: more in-batch negatives per
  anchor, fewer optimizer steps per card seen. Learning rate, warmup and
  step counts likely need retuning, and quality has to be re-checked
  against the plan's equivalence target (deck AUC 0.869 +/- 0.005 at 80k
  steps for `E_t_replica`), which these runs did not measure.
- VRAM is not a constraint at these sizes (2.2 GiB of 16 GB).

## Files

- Configs: `configs/resident/smoke.yaml`, `configs/resident/shakeout.yaml`
- Shake-out outputs: `data/runs/resident_shakeout/` (`timing.csv`,
  `samples.csv`, `rounds.csv`, `round_totals.csv`, `run.log`, `latest/`)
- Smoke outputs: `data/runs/resident_smoke/`
