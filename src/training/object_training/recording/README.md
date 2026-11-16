# recording

What an object-trainer run leaves behind: values describing each round,
files on disk, and hooks for observers. The formats both trainers share
(the rounds CSV, a checkpoint's encoder files, `samples.csv`) are in
[`../../common/recording/`](../../README.md).

## Files

- [reports.py](reports.py): `RoundReport` (each dojo's TEST
  `SplitLoss`: raw loss, baseline and `.normalized`), `CheckpointRecord`,
  `TrainingResult`, and `mean_normalized_test_loss_over`,
  the score used to pick a phase's best checkpoint.
- [checkpointer.py](checkpointer.py): `Checkpointer` Protocol and
  `DirectoryCheckpointer(run_directory, spec)`, which writes a weights
  snapshot (`state.pt`), the encoder files (`encoder.pt`, the seam for
  Hugging Face export; `model_spec.yaml`, the architecture; the run's
  `HoldoutSpec` as `holdout.json`) and a manifest (the report, with each
  dojo's loss, baseline and normalized loss), all inside a
  `staged_directory`. The encoder files are written and read back by
  `../../common/recording/encoder_files.py`.
- [run_listener.py](run_listener.py): `RunListener` Observer Protocol,
  `LoggingRunListener` (one line per round, each dojo's raw loss and its
  multiple of the baseline), and `CsvRunListener` (appends per-round,
  per-dojo losses and checkpoint records to two CSV files, for tailing or
  loading with pandas during an overnight run). It turns each
  `RoundReport` into `RoundRow`s; the rounds-CSV format itself
  (`RoundRow`, `append_round_rows`, `read_rounds_csv`) is
  `../../common/recording/rounds_csv.py`'s. The listener creates
  directories on first write (constructing one touches nothing), and
  refuses (`ValueError`) to append to a CSV whose header differs, e.g.
  one written before a column was added.

## How it works

After each round `Trainer` builds a `RoundReport`, notifies every listener,
and, if the report is the phase's best, asks the checkpointer to save.
