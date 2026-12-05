# recording

What a run leaves behind: values describing each round, files on disk, and
hooks for observers.

## Files

- [reports.py](reports.py): `RoundReport` (each dojo's VALIDATION
  `SplitLoss`: raw loss, baseline and `.normalized`), `CheckpointRecord`,
  `TrainingResult`, `DojoStatus`, and `mean_normalized_validation_loss_over`,
  the score used to pick a phase's best checkpoint.
- [checkpointer.py](checkpointer.py): `Checkpointer` Protocol and
  `DirectoryCheckpointer`, which writes a weights snapshot (`state.pt`), an
  encoder-only file (`encoder.pt`, the seam for Hugging Face export), the
  run's `HoldoutSpec` (`holdout.json`, lossless JSON) and a manifest (the
  report, with each dojo's loss, baseline and normalized loss). The
  same module reads a checkpoint back: `load_encoder_weights` (strict load
  of `encoder.pt` into a caller-built model) and `load_checkpoint_holdout`
  (`FileNotFoundError` for checkpoints written before `holdout.json`).
- [checkpoint_directories.py](checkpoint_directories.py): what both
  trainers' checkpointers share. `round_directory(run_directory, report)`
  is `<phase>_round<NNNN>/` (the phase name made filename-safe);
  `replace_directory(directory, write)` has `write` fill a staging
  directory beside it, then swaps it in, so a crash mid-write never
  leaves a half-written checkpoint under the final name (a failed write
  keeps the old directory); `PhaseBests.replace(phase, directory)` keeps
  one best per phase on disk, deleting the previous one once the new one
  is complete.
- [run_summary.py](run_summary.py): `log_run_summary(result, rounds_csv,
  run_log)`, the closing log lines of either trainer's run: why it
  stopped, each dojo's final VALIDATION loss and its multiple of the
  baseline, the best checkpoint, the CSV and the log.
- [run_listener.py](run_listener.py): `RunListener` Observer Protocol,
  `LoggingRunListener` (one line per round, each dojo's raw loss and its
  multiple of the baseline), and `CsvRunListener` (appends per-round,
  per-dojo losses and checkpoint records to two CSV files, for tailing or
  loading with pandas during an overnight run). `RoundRow` is the single
  definition of the rounds-CSV format: the header is its field names
  (`validation_loss` raw, `normalized_validation_loss`), and
  `read_rounds_csv` parses a file back into `RoundRow`s. It also reads
  legacy files: those written before the 2026-11-30 split rename, whose
  header names the same columns `test_loss` / `normalized_test_loss`
  (read under today's names), and those written before the normalized
  column existed, with that field `None`. The listener
  creates directories on first write (constructing one touches nothing),
  and refuses (`ValueError`) to append to a CSV whose header differs, e.g.
  one written before a column was added.

- [run_sampler.py](run_sampler.py): `RunSampler`, a daemon thread that
  writes `samples.csv` into the run directory every 10 s while training:
  torch's allocated, reserved and peak VRAM, the feature cache's running
  totals and each tier's hits, rows, pins and evictions. Reading the
  cache totals across rows gives a hit rate over time. A failing row is
  logged and skipped; sampling never stops a run. See [TODO.md](TODO.md).
- [csv_table.py](csv_table.py): `CsvTable`, a fixed-header CSV written
  under a lock and flushed every row, so a crashed run keeps its rows.

## How it works

After each round `Trainer` builds a `RoundReport`, notifies every listener,
and, if the report is the phase's best, asks the checkpointer to save.
