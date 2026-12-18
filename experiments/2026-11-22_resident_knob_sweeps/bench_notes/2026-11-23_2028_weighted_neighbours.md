# 2026-11-23 20:28 · run weighted_neighbours done

**Run:** weighted_neighbours (batch 2, weighted_neighbours = on, seed 0) · **Config:** `configs/batch2/weighted_neighbours.yaml` (now the recorded config) · **Exit:** 0 · **Duration:** 7.7 min (20:21:00-20:28:44; estimate 8)

## Key numbers

TEST, cold start (`deck_auc.heldout_anchor`), 0.5 = chance. Base (lr0.003_t0.0175,
3 seeds): ranking statistic 0.8708 ± 0.0035, Gundam 0.585 ± 0.022; no clear
difference within 2 × batch 0's seed SD (0.008 and 0.031).
Controls: frozen mean 0.659 (13 games) and 0.575 (Gundam); untrained head
0.619 and 0.562.

| round | ranking statistic (13 games) | `mean` (14 games) | Gundam `deck_auc.all` | Gundam effective rank |
|---:|---:|---:|---:|---:|
| 0 | 0.8182 | 0.8136 | 0.597 | 32.7 |
| 2 | 0.8353 | 0.8341 | 0.619 | 57.2 |
| 9 (final) | **0.8585** | 0.8598 | 0.590 | 80.3 |

- Final-round means: `deck_auc.all` 0.921, `train_tier` 0.933, `played`
  0.892, `effective_rank` 53.6, `mean_cosine` 0.780.
- `best/` = round 9. Head parameters 1,316,096. Train groups kept 10726210, dropped 5734; empty sources: none.
- Normalized train loss: 0.892 to 0.609 (0 clipped steps). Normalized
  TEST loss 0.6522.

## Where the data is

- Run directory: `data/runs/2026-11-22_resident_knob_sweeps/batch2/weighted_neighbours/`
- Console capture: `data/runs/2026-11-22_resident_knob_sweeps/logs/weighted_neighbours.log`
- Provenance: `data/runs/2026-11-22_resident_knob_sweeps/provenance/weighted_neighbours/`
  (commit 38a02f0; clean tree)

## First observations

- Final ranking statistic 0.8585, 0.012 below the base mean (0.8708): past the 0.008 bar. The change from the base is `weighted_neighbours: true` on the teacher-neighbour sources.
- Still rising at the end: the final round is the best.
- Gundam 0.590, 0.005 above the base mean, within its 0.031 bar; its peak is 0.619 at round 2.
- `mean_cosine` 0.780 and mean effective rank 53.6, both at or next to the base's (0.782-0.789, 53.2-54.9).
- Step time 2.84 ms, the same as the base.

## Resources and timing

- Training: 28.4-30.6 s per 10,000-step round; median 2.84 ms/step wall.
- Peak VRAM 2.47 GiB allocated, 2.58 GiB reserved.
- The queue is now empty.
