# experiments

The project's experiment record. Each experiment has one directory and
one notebook (`NOTEBOOK.md`), organised around one aim: a hypothesis, a
problem, or both.

- **Rules:** `EXPERIMENT_PRINCIPLES.md`.
- **Workflow:** the `principal_investigator` and `lab_technician` skills.
- **Large artifacts:** checkpoints, full logs and the like live in the
  ignored `data/runs/<experiment>/` and are referenced from the
  notebooks.
- **Future work:** [`TODO.md`](TODO.md) lists runs, ablations and
  ideas not yet started.
- **Prototype code:** the experiments from `2026-11-22_resident_knob_sweeps`
  to `2026-11-27_card_granularity` ran on prototype code (the resident
  trainer, `device_scoring`, held-out tiers) that is being rebuilt, not
  merged. Their `analysis/` scripts and configs run only at the git tag
  `prototype/resident-2026-11-30`; check it out to re-run them.
- **Split names:** the splits were renamed to the literature's names on
  2026-11-30. Experiments up to and including 2026-11-27 use the OLD
  names: their TEST (the set scored every round to choose checkpoints and
  settings) is today's VALIDATION, and their VALIDATION (the set touched
  only by a final check) is today's TEST. The same holds for those runs'
  files: `test_loss` columns in `rounds.csv`, `per_dojo_test_loss` in
  checkpoint manifests, and `validation.json` final-pass results.

## Workflow

```mermaid
flowchart LR
    PI1[principal_investigator: frame aim + design] -->|experiment-critic, design mode| N[notebook: proposed]
    N --> LT[lab_technician: run queue]
    LT -->|bench notes| N2[notebook: awaiting review]
    LT -->|big issue| H[notebook: halted]
    H --> PI1
    N2 --> PI2[principal_investigator: interpret]
    PI2 -->|same aim, next step| LT
    PI2 -->|experiment-critic, conclusion mode| C[concluded: promote conclusions]
    PI2 -->|aim changed| PI1
```

Short runs (minutes) are run inline during a `principal_investigator`
session, without `lab_technician`.

## Index

| experiment | dates | aim (one line) | status | verdict | parent |
|---|---|---|---|---|---|
| [2026-09-30_first_train_shakeout](2026-09-30_first_train_shakeout/NOTEBOOK.md) | 09-30 | Problem: train and evaluate a single-card model end to end on GPU | concluded | met; deck-contrastive training alone collapses the embedding (effective rank 48 -> 10) and squeezes out rarity | - |
| [2026-10-09_model_by_diet](2026-10-09_model_by_diet/NOTEBOOK.md) | 10-09 - 10-10 | Problem: which model × diet trains the best embedding? | halted | not answered: only `multi_mixed` ran, and an unbounded shared embedding vector destabilized it | first_train_shakeout |
| [2026-10-10_lr_pilot](2026-10-10_lr_pilot/NOTEBOOK.md) | 10-10 | Problem + hypothesis: unstable metric losses; the output LayerNorm alone fixes them | concluded | problem met; hypothesis supported (one seed); `encoder_lr` 1e-4 adopted; contrastive still at chance | model_by_diet |
| [2026-10-10_pooling_probe](2026-10-10_pooling_probe/NOTEBOOK.md) | 10-10 | Problem: how much deck signal can cosine see in frozen features, and with which choices? | concluded | fixed-feature ceiling ~0.65 deck AUC via whitening (control 0.54); centering alone barely helps | lr_pilot |
| [2026-10-10_pooling_pilot](2026-10-10_pooling_pilot/NOTEBOOK.md) | 10-10 - 10-11 | Problem + hypothesis: contrastive at chance; the shared offset causes it; whitening and/or trainable pooling fixes it | halted | problem largely met by whitening (0.81-0.86); offset as the cause not established; trainable pooling adds little; 2 of 8 variants open | pooling_probe |
| [2026-10-11_model_by_diet_r2](2026-10-11_model_by_diet_r2/NOTEBOOK.md) | 10-11 - 10-14 | Problem + hypotheses: which model × diet trains the best embedding, now that it is stable (whitening, mean pooling, `encoder_lr` 1e-4)? | concluded | bar not met (every cell loses >0.03 linear-cls; contrastive gives +0.14-0.20 deck AUC); H1 model-dependent (refuted for single-card, narrowly not for multi-card), and metric-only collapses; H2 unresolved; one seed | model_by_diet |
| [2026-10-21_cache_shakeout](2026-10-21_cache_shakeout/NOTEBOOK.md) | 10-21 - 10-22 | Problem + hypotheses: where does a full-diet run spend its time with the frozen feature cache (mods, TEST, deep copies, cached vs uncached)? | awaiting review | - | model_by_diet_r2 |
| [2026-10-29_throughput_shakeout](2026-10-29_throughput_shakeout/NOTEBOOK.md) | 10-29 - | Problem: steady-state throughput, bottleneck and memory of a contrastive-only run over MTG, FaB and Dominion with snapshots and a baked key shuffle; projection for one pass over every TRAIN deck | awaiting review | - | scale_profile |
| [2026-11-11_teacher_vs_real_pairs](2026-11-11_teacher_vs_real_pairs/NOTEBOOK.md) | 11-11 - 11-12 | Hypothesis: teacher-neighbour pairs train a better and faster single-card contrastive encoder than real-deck pairs, at equal steps | concluded | speed: no clear difference (T +0.006-0.015 early, under the 0.02 bar); quality: refuted (deck AUC -0.003, linear-cls -0.108); probes: the yes/no top-32 target saturates at ~0.87, while KL similarity distillation with a 2048-wide head reaches 0.897 offline; one seed | model_by_diet_r2 |
| [2026-11-22_resident_knob_sweeps](2026-11-22_resident_knob_sweeps/NOTEBOOK.md) | 11-22 - 11-26 | Problem: what each resident-trainer knob does to quality, time and VRAM, swept one at a time around a base point; pick ~4 starting configurations | concluded | part 1 met (every knob bracketed, flat or flagged); part 2 not met: capacity lifts trained-game deck AUC 0.871 → 0.901 (width 1024 × depth 12) and holds on their VALIDATION decks, but every trained head is below the frozen mean on Gwent (0.578-0.600 vs 0.632) and loses label information; trained-game AUC does not predict transfer; mostly one seed | teacher_vs_real_pairs |
| [2026-11-26_transfer_metrics](2026-11-26_transfer_metrics/NOTEBOOK.md) | 11-26 - 11-27 | Problem + hypothesis: find measures at each tier (TRAIN, TEST) that predict a use-case panel at the tiers above, for unseen cards and unseen games; label recovery (ridge probes) predicts unseen-game transfer best | awaiting review | - | resident_knob_sweeps |
| [2026-11-27_transfer_levers](2026-11-27_transfer_levers/NOTEBOOK.md) | 11-27 - | Problem + hypotheses: heads lose to the frozen mean on unseen games; is it lost information (an anchor to frozen X fixes it) or game-specific skill (more training games fix it)? Plus frozen/head blends | awaiting review | - | transfer_metrics |
| [2026-11-27_card_granularity](2026-11-27_card_granularity/NOTEBOOK.md) | 11-27 - 11-28 | Spike (understanding): how dense are card fields, do same-meaning keys align across games, and do field / sentence / token inputs beat the whole-card mean, linearly and in trained heads, and do heads that keep fields apart past the pool do better? Which field-set encoder shape (self-attention, query pooling, both)? | awaiting review | - | transfer_levers |
| [2026-12-19_chunk_forest_shape](2026-12-19_chunk_forest_shape/NOTEBOOK.md) | 12-19 | Problem: size the chunk forest (X rows, `W_max`, `P_max`, depth cap) from every card's JSON tree | concluded | met: W_max 32 (depth 1) / 64 (all leaves), P_max 16,384 / 32,768 at B 1,024, X 0.52 GiB, no depth cap; 13 of 18 games flat below depth 1 (forest adds 15.5% rows) | - |
| [2026-12-21_step_path_profile](2026-12-21_step_path_profile/NOTEBOOK.md) | 12-21 - | Problem: where a planned resident step's time goes; back the pinned-task, planner, GIL and graph-capture decisions (D1-D4) with numbers | concluded | met: every step syncs (pageable task copy, metric mask indexing, pooled-units styles); pinned task copies -21% on sync-free kinds (D1 build); planner thread slows the training thread ~50% (D3, GIL suspected); planning 3.6 ms keeps up at B <= 1,024 (D2 not now); graph capture deferred (D4); one run per arm | - |
| [2026-12-22_planner_contention](2026-12-22_planner_contention/NOTEBOOK.md) | 12-22 - | Problem + hypothesis: the planner thread slows the training thread ~50%; is it GIL hand-off at the 0.5 ms switch interval, and does a longer interval fix it without starving the planner? | awaiting review | draft: problem not met; hand-off frequency refuted as main cause (gap 82-86% of 0.5 ms value at 5-20 ms; >= 1 ms recovers ~0.34 ms host, -8% wall); planner starved 3-5%; all kinds sync-free after 3c; default now 5 ms; step 2 dummy threads: a GIL-released copier costs 0.83 of the gap (bandwidth can explain it), a GIL-holding spinner 4.9x; step 3: planner holds the GIL 0.33 ms/plan (0.18 of the gap), moves ~0.2 GB/s, sort/trickle dummies cost ~0: not long GIL holds, core or bandwidth; GIL hand-off cost suspected, untested; step 4: a planner process leaves 0.64 ms (0.34 of the gap), so it recovers ~2/3: ProcessRunway TODO | [step_path_profile](2026-12-21_step_path_profile/NOTEBOOK.md) |
| [2026-12-23_resident_v2_shakeout](2026-12-23_resident_v2_shakeout/NOTEBOOK.md) | 12-23 - 12-24 | Problem (engineering): does the full-scale resident v2 config (15 games, every dojo kind) train end to end after the chunk refactor, and where does the wall time go? | awaiting review | (not concluded) | [step_path_profile](2026-12-21_step_path_profile/NOTEBOOK.md), [planner_contention](2026-12-22_planner_contention/NOTEBOOK.md) |
| [2026-12-29_step_program_parity](2026-12-29_step_program_parity/NOTEBOOK.md) | 12-29 - 12-30 | Problem + hypothesis: is the step program (mixed graph steps) comparable to the runway in loss vs wall time or any throughput unit (keep bar), and do mixed steps learn more per step? | concluded | keep bar met via loss vs wall time (0.686 at 98.5 s vs runway 0.773 at 108.9 s); throughput 0.25x; H supported (0.643 vs 0.893 at 6k steps); confirmed at seed 1; mixed graph step near GPU-bound (graph ~23.6 of 26.6 ms), compose ahead on hold | [resident_v2_shakeout](2026-12-23_resident_v2_shakeout/NOTEBOOK.md) |
| [2026-12-31_large_run_config_sweep](2026-12-31_large_run_config_sweep/NOTEBOOK.md) | 12-31 - 12-31 | Problem: which B (1,024 / 2,048 / 3,072) and pad_head_banks setting should the first large mixed-graph run use, at matched training wall time, on more than one seed? | concluded | B 2,048, merging on (B 3,072 worse at equal wall, also at 1.5x LR; merging also adds ~21% metric lessons) | [step_program_parity](2026-12-29_step_program_parity/NOTEBOOK.md) |

### Migrated experiments

The five experiments above predate this layout. Each notebook opens
with a migration note saying what was reconstructed and what is
missing under today's rules.

Their raw data is in the ignored `data/runs/`, and the notebooks give the
paths:
- runs under `data/runs/Oct_*`;
- console logs and diagnostics, which first lived in `logs/`, in a
  `legacy_logs/` folder: inside the experiment's `data/runs/Oct_*`
  folder, or under `data/runs/<experiment>/` for an experiment without
  one.

Their configs are the ones each run recorded. Configs that never ran
are still launch configs, whose comments give the old
`configs/training/...` paths.

## Typical environment

These are approximate figures for planning and for `lab_technician`'s
checks. They change with the model, data and code. Update them from
measured run times.

- **Machine:**
  - AMD Ryzen 7 3700X (8 cores, 16 threads);
  - 32 GB RAM, about 22 GB free at idle with the usual desktop apps;
  - AMD RX 6800 with 16 GB VRAM;
  - training uses the ROCm venv `G:\Projects\venvs\tcg-rocm` (torch
    2.10, ROCm 7.13).
- **Disk:** the project and `data/` are on G:, which had about 1.1 TB
  free on 2026-10-11.
- **Memory protection:** Claude Code stops a background job when system
  memory runs low, and this stays on. An experiment that keeps tripping
  it needs a design change.
- **Time per run** (multi-card model, frozen ModernBERT):
  - **reduced mixed diet** (45 trained dojos), measured 2026-10-10:
    about 24 min per 1,000 steps including TEST, so about 71 min for
    3 × 1,000. The transformer pooling variant took about 84 min. Allow
    about 2 min between queued runs.
  - **full mixed diet** (149 trained dojos), measured 2026-10-10: about
    37 min per round, of which about 14 min is TEST. Startup
    (calibration and preflight) takes about 28 min.
  - **full mixed diet with the feature cache** (162 dojos, `max_batch_cost`
    512, `prefetch_depth` 4), measured 2026-10-24 (scale_profile):
    startup about 16 min (build_dojos 10, warm-up 5); about 8.6 min per
    5,500-step round with augmentation off, and 11.3 min at
    `probability 0.1, variants 4`; TEST about 22 s per pass.
  - **`contrastive.mtg` alone**, same settings, measured 2026-10-24:
    startup about 4 min, then 4.0-4.7 min per 1,000 steps.

  At the reduced-diet figure, the ~24 h gate allows about 20 runs.
- **Time per run** (single-card model, frozen ModernBERT, contrastive
  only, 15 games, batch 512; measured 2026-11-11 in
  `2026-11-11_teacher_vs_real_pairs`):
  - 8 rounds × 10k steps: about 115-120 min;
  - round 0, including the feature-cache warm-up: 24-30 min with the
    default masking augmentation, about 7 min without it;
  - later rounds: about 10-15 min, falling as the masked variants fill
    the cache;
  - offline evaluation: about 35 min once for the frozen features, then
    about 5 min per encoder;
  - peak VRAM 4.6-4.9 GiB allocated, 7.7-9.9 GiB reserved.
- **Offline distillation on cached features** (that experiment's
  `analysis/distill_probes.py`): 10k steps in 25-70 s.
- **Resident trainer** (single-card head over GPU-resident X, contrastive
  only, 14 games, 100k steps, B 1,024; measured 2026-11-22 to 11-26 in
  `2026-11-22_resident_knob_sweeps`):
  - width 512 × depth 3 (1.3M head parameters): about 8 min a run
    (1.7 ms per GPU step); depth 12: about 10-14 min (3.0-3.6 ms);
  - width 1,024 × depth 12 (13.7M): about 26 min (11.7 ms); width
    2,048 × depth 12 (52.5M): about 63 min (35 ms); width 4,096 ×
    depth 3 (54.6M): about 57 min (32 ms);
  - V = 8 adds about 30 min of X build; a new teacher dimension about
    40 min of teacher builds (cached afterwards);
  - peak VRAM 2.0-4.7 GiB;
  - set heads over frozen unit vectors (V = 1, no self pairs; measured
    2026-11-27 in `2026-11-27_card_granularity`): card mean about 7 min;
    fields, mean pooling about 8 min; fields or value+key, attention
    about 12 min; sentences about 13 min (all under 2.2 GiB VRAM, plus
    ~80 s of unit building); long-field tokens (ragged) about 58 min,
    10.2 GiB; whole-card tokens (8 games) about 72 min, 9.5 GiB; that
    experiment's scorer 5-8 min per set head; Q6 heads (2026-11-28): 4 or
    8 attention queries about 9.5-11.5 min, key-class slots about 12 min,
    a 2-block field transformer about 36 min (all under 2.5 GiB); Q7
    heads (2026-11-30): 1 self-attention block at width 768 over the
    fields about 80-90 min, 8 views then 1 block about 52 min (under
    3 GiB); 2 blocks at 768 projected 2.6 h;
  - `scripts/score_encoders.py`: about 6.5 GB of RAM for a run of 3-4
    encoders, about 3 min; more encoders per run tripped the memory
    check (`src/evaluation/TODO.md`).
- **Disk per run:** about 2.4 GB. Checkpoints include the frozen
  ModernBERT.
- **Pre-flight thresholds (provisional, to be replaced by measured
  peaks):**
  - at least 12 GB free RAM;
  - at least 14 GB free VRAM;
  - at least 100 GB free on G:.

  The full-mixed run used about 7.5 GiB RAM and about 4.4 GiB VRAM.
