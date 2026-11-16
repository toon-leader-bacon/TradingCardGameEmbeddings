# training

Trains the card-embedding encoder (`../encoder_model/`). Two trainers
share one set of building blocks:

- [object_training/](object_training/README.md): the object trainer.
  It trains the encoder against a suite of dojos (`../dojos/`), one
  batch of card objects per step. Status: implemented and tested; runs
  are launched by `scripts/run_training.py`. Start there for how a run
  works (phases, rounds, diets, saturation, checkpoints).
- [resident_training/](resident_training/README.md): a second trainer
  for the embedding head on tensors already on the device. Status: in
  progress; everything one training step uses is built, the trainer's
  outer loop, config and script are not.
- [common/](common/): what both trainers use, below.

**Rule:** `common/` never imports `object_training/` or
`resident_training/`.

## common/

- [model_spec.py](common/model_spec.py): `ModelSpec` and the pooling,
  enrichment, feature-cache and group-attention specs inside it, the
  frozen form of a config's `model:` section.
- [model_building.py](common/model_building.py): `build_model(spec,
  seed, compute_precision)` and `build_card_pipeline`, the encoder a
  `ModelSpec` describes; `require_whitening_fits_run` refuses token
  whitening stats fitted on another checkpoint or other card tiers. A run
  with token whitening copies its stats into the run directory
  (`copy_whitening_stats`, given the original spec) and records that copy
  (`with_run_whitening_stats`, as `whitening_stats.pt`), so a run
  directory is self-contained.
- [config_parsing/](common/config_parsing/):
  - `config_document.py`: `read_config_document` (the YAML file as a raw
    `ConfigDocument`) and `apply_overrides` (`--set key.path=value`).
  - `config_section.py`: `ConfigSection`, the typed, key-checked reader
    of one mapping (every getter records its key, so unread keys raise).
  - `model_parsing.py`: `parse_model` (`model:` -> `ModelSpec`) and its
    inverse `model_block(spec, relative_to)`, every field written out;
    `with_model_block` replaces a document's `model:` section.
  - `holdout_parsing.py`: `parse_holdout`, `parse_ratios`, `parse_game`,
    and `require_visible_views` (no teacher view keeps cards its split
    cannot see).
  - `device_parsing.py`: `parse_device` and `require_device` (a CUDA
    device on a CPU-only torch fails before anything loads).
  - `teacher_parsing.py`: the `teacher:` section -> `TeacherViews`.
- [run_directory.py](common/run_directory.py):
  `require_new_run_directory`; both scripts skip it under `--check`.
- [recording/](common/recording/):
  - `encoder_files.py`: a checkpoint's encoder files, `encoder.pt`,
    `model_spec.yaml` (the architecture as a `model:` block, its
    `stats_path` relative to the run directory, so a moved run directory
    still loads) and `holdout.json`. `write_encoder_files` writes them
    into a directory it is given (refusing a spec whose stats are outside
    the run directory); `staged_directory` replaces a directory
    atomically; each trainer writes its own `manifest.json` beside them.
    `load_checkpoint_model(directory, device, precision)` rebuilds and
    loads a checkpoint, dropping its feature cache unless asked; a
    checkpoint older than `model_spec.yaml` falls back to its run's
    `run_config.yaml`. `load_encoder_weights` and
    `load_checkpoint_holdout` read the parts.
  - `rounds_csv.py`: the rounds CSV (`RoundRow`, `DojoStatus`,
    `append_round_rows`, `read_rounds_csv`; files from before
    `normalized_test_loss` read with it `None`).
  - `run_sampler.py`: `RunSampler`, which writes `samples.csv` (VRAM and
    feature cache totals) every 10 s while training. See
    [TODO.md](common/recording/TODO.md).
  - `csv_table.py`: `CsvTable` (a crash-safe CSV written row by row) and
    `append_csv_rows` (append under a matching header).
- [feature_cache_assembly.py](common/feature_cache_assembly.py): a
  `FeatureCacheSpec` -> the `FrozenFeatureCache` it describes.
- [card_shelf.py](common/card_shelf.py): `CardShelf`, which loads each
  game's binder, deck box, snapshots and split index once per run.
- [binder_mods.py](common/binder_mods.py) and
  [binder_mods_spec.py](common/binder_mods_spec.py): the optional
  `binder_mods:` pipeline, applied once to every card before training.
- [teacher_assembly.py](common/teacher_assembly.py): `teacher_for` and
  `teachers_for`, the composition root for `../teacher/`.
- [learning_rate_schedule.py](common/learning_rate_schedule.py):
  `LearningRateSchedule`, warmup and decay.
- [gradient_clip_tally.py](common/gradient_clip_tally.py):
  `GradientClipTally`, how many steps each round clipped.

The teacher consistency checks both trainers make
(`require_teacher_matches`, `require_split_teachers`) are in
`../teacher/teacher_checks.py`.

## Notes

- [TODO.md](TODO.md): open work on the trainer, its data and its run
  config.
- [Notes.md](Notes.md): the dated findings behind it (hardware, GPU
  measurements, serialization analysis).
- [ENV_SIZING.md](ENV_SIZING.md): this machine's VRAM, RAM and feature
  cache numbers, the suggested cache budgets, and step time by batch
  size.
