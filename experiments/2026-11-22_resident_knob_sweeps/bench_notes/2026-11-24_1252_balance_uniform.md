# 2026-11-24 12:52 · run balance_uniform done

**Run:** balance_uniform (batch 2, game balance = uniform, seed 0) · **Config:** `configs/batch2/balance_uniform.yaml` (now the recorded config) · **Exit:** 0 · **Duration:** 7.7 min (12:45:14-12:52:57; estimate 8)

## Key numbers

TEST, cold start (`deck_auc.heldout_anchor`), 0.5 = chance. Base (lr0.003_t0.0175,
3 seeds): ranking statistic 0.8708 ± 0.0035, Gundam 0.585 ± 0.022; no clear
difference within 2 × batch 0's seed SD (0.008 and 0.031).
Controls: frozen mean 0.659 (13 games) and 0.575 (Gundam); untrained head
0.619 and 0.562.

| round | ranking statistic (13 games) | `mean` (14 games) | Gundam `deck_auc.all` | Gundam effective rank |
|---:|---:|---:|---:|---:|
| 0 | 0.8263 | 0.8294 | 0.584 | 31.1 |
| 1 | 0.8440 | 0.8479 | 0.599 | 44.9 |
| 6 | 0.8773 | 0.8805 | 0.582 | 71.2 |
| 9 (final) | **0.8723** | 0.8760 | 0.568 | 74.6 |

- Final-round means: `deck_auc.all` 0.926, `train_tier` 0.937, `played`
  0.888, `effective_rank` 52.4, `mean_cosine` 0.774.
- `best/` = round 6. Head parameters 1,316,096. Train groups kept 10726210, dropped 5734; empty sources: none.
- Normalized train loss: 0.898 to 0.687 (0 clipped steps). Normalized
  TEST loss 0.6474.

## Where the data is

- Run directory: `data/runs/2026-11-22_resident_knob_sweeps/batch2/balance_uniform/`
- Console capture: `data/runs/2026-11-22_resident_knob_sweeps/logs/balance_uniform.log`
- Provenance: `data/runs/2026-11-22_resident_knob_sweeps/provenance/balance_uniform/`
  (commit cb4b0c5; clean tree)

## First observations

- Final ranking statistic 0.8723, 0.002 above the base's 0.8708: no clear difference (bar 0.008).
- Best round 6 (0.8773, 0.007 above the base's final); it then falls 0.005 by the final round.
- Game weights uniform (50 per kind per game). From `scores.csv`, final round `deck_auc.heldout_anchor`: the large games fall, MTG 0.859 (base seeds 0.873-0.887), Yu-Gi-Oh 0.774 (0.798-0.812), Pokemon 0.915 (0.932-0.938); the small games rise, e.g. Dominion 0.925 (0.872-0.880), Star Wars Unlimited 0.926 (0.868-0.896), Lorcana 0.867 (0.787-0.851).
- Gundam 0.568, within its bar of the base's 0.585 (peak 0.599 at round 1).
- Mean effective rank 52.4 and `mean_cosine` 0.774. Train loss 0.898 → 0.687, test loss 0.647 of its baseline.
- 2.83 ms/step, the same as the base; run 7.6 min (estimate 8). Peak VRAM 2.47 GiB.

## Resources and timing

- Training: 28.2-30.4 s per 10,000-step round; median 2.83 ms/step wall.
- Peak VRAM 2.47 GiB allocated, 2.58 GiB reserved.
- tdim32 launched 12:52. ETA: queue about 13:32 (4 more runs, by their estimates).
