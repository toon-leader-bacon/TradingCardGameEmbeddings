# Archived plans (2026-10-02)

Implemented or superseded. Kept for history; the current state lives in
the container READMEs and `src/data_refinement/CURRENT_STATUS.md`, and
the live work list is `plans/pre_training_data.md`.

- `card_binder_versioning.md`: binder/deck-box version stamps and dojo
  checks. Implemented 09-24.
- `card_content_conversion.md`: lean `raw_content` per ingestion stage.
  Done for all 6 games of the time; Hearthstone came later (E3).
- `dojo_config.md`: the `DojoConfig` parameter object. Implemented.
- `evaluation.md`: intrinsic and extrinsic evaluation, steps 1-6 built
  (`src/evaluation/`). Was force-added to git on `evaluation_workspace`.
- `deck_box_masked_card.md`: the B3 held-out deck card design.
  Implemented (`metrics/generic/`, `metrics/final_decks/`).
- `first_train_shakeout.md` (moved 2026-10-11 to `experiments/2026-09-30_first_train_shakeout/NOTEBOOK.md`): the first GPU train and evaluate run
  (09-30) with its findings and fixes.
- `use_all_data.md`: the 09-30 session log (new deck boxes, the Unknown
  sentinel fix, staple measurements).
- `seventeenlands_metrics_run.md`: the partial 17lands metrics run (C2),
  with throughput numbers and the binder gaps.
- `oct_1_plan.md`, `oct_1_logs/`, `oct_1_pr_description.md`: round 2
  (tracks T1-T6), merged as PRs #4 and #5.
- `oct_2_pr_description.md`: PR #5 (D1-D3 mods).
- `oct_2_chunk_scan_pr_description.md`: chunk scan slice 1 PR text.
- `training_snapshots.md` (archived 2026-11-03): stage 1 built (Arrow
  card and deck snapshots, PR #19); its "stage 2" (index-native batches)
  was folded into Stage C of `plans/teacher_student_training.md`.
- `resident_training_prototype.md` (archived 2026-11-30): the plan behind the
  prototype resident trainer (git tag `prototype/resident-2026-11-30`).
  Superseded by `plans/resident_training.md` (v2, rebuilt from main).
- `per_field_x_brief.md` (archived 2026-11-30): the card_granularity
  brief for per-field X. Superseded by the card chunks rebuild (built:
  `src/training/chunk_inputs/README.md`).
- Archived 2026-12-18 (plans review; live plans are resident dojos, chunk
  refactor, batch planning, StageManager and GPU work):
  - `oct_2_pre_training_pr_description.md`: PR text, merged.
  - `holdout_and_scoring.md`: plan 3 of 3 of the resident rebuild, built
    (final check: `final_check*.py`, `scripts/score_encoders.py`). Its
    leftovers moved to `plans/resident_v2_todo.md`.
  - `teacher_student_training.md`: teacher and student built, smoke test
    done 2026-11-05. The teacher-leakage question is in
    `experiments/TODO.md`; the other "after the smoke test" ideas were
    never scheduled.
  - `teacher_full_test_readiness.md`: items 1.1-2.5 done 2026-11-11.
    2.6 (measure the MTG format mix) and 2.7 (re-measure MTG mask
    weights) were left open when the work moved to resident v2.
  - `hearthstone_deck_sources.md`, `mtg_deck_sources.md`,
    `pokemon_deck_sources.md`: source surveys; the chosen sources are
    built (`src/data_retrieval/README.md`, open items in its `TODO.md`).
- Archived 2026-12-18, open items folded into the owning `TODO.md` files:
  - `pre_training_data.md`: phases 1-3 done. StS2 per-floor scan, FaB
    pitch curve and isotropic resignation -> `src/data_refinement/metrics/TODO.md`;
    dojo gaps and mods 5.1-5.2 -> `src/dojos/TODO.md`; the final gate ->
    `src/training/TODO.md`; MTG `legalities` -> `card_binder/TODO.md`.
    Its "parked" list was stale (Yu-Gi-Oh and Hearthstone decks are built).
  - `seventeenlands_chunk_scan.md`: parity run, type narrowing, empty
    schema -> `src/data_refinement/metrics/TODO.md`.
  - `seventeenlands_metric_slices.md`: the rerun in the new layout is done
    (2026-10-08/09 regen). Slice dojos and set-level holdout ->
    `src/dojos/TODO.md`.
  - `tcgjson_card_catalogs.md`: two follow-ups -> `card_binder/TODO.md`.
  - `multi_card_contrastive_dojos.md`: style ideas -> `src/dojos/TODO.md`.
- Archived 2026-12-18 (second pass):
  - `graphed_steps.md`: CUDA graph capture, prototype era; spikes A1-A3
    done, nothing built. Its lessons are in `plans/step_planner.md`,
    "Later: graph capture".
  - `frozen_feature_cache.md`: v1-v1.3 built and still used by v2 to
    persist frozen-stage outputs; the v1.4 ideas are out of date while X
    is resident, and are noted in `src/encoder_model/TODO.md` for when X
    outgrows VRAM.
- Archived 2026-12-29: `step_program.md`, the step program (StepInput,
  feeds, graders and head banks, StepProgram, mixed steps, graph mode),
  built in steps 1-5 on `chunk_refactor`; the 5c benchmark is in its
  build order. Source docstrings cite its component numbers. Follow-ups
  -> `src/training/TODO.md` ("Resident trainer", "Later: dense
  contrastive lessons").
