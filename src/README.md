# src

A generic card embedding model: one shared embedding space for cards
from any trading card game, trained through many small pluggable tasks
("dojos") rather than one. The embedding model is the product; the
dojos are its coaches. Everything produced or consumed on disk lives
under the project's `data/` directory (not in git).

## How the pieces fit together

```mermaid
flowchart LR
    R[data_retrieval] -->|data/raw| CB[card_binder]
    R --> DB[deck_box]
    R --> M[metrics]
    CB -->|data/final/cards| DB
    CB --> M
    DB -->|data/final/decks| M
    CB --> S[snapshots]
    DB --> S
    S -->|data/derived| D
    S --> TE[teacher]
    TE -->|data/teachers| T
    TE --> D
    M -->|data/metrics/*.parquet| D[dojos]
    CB --> D
    DB --> D
    D --> T[training]
    E[encoder_model] --> T
    T -->|checkpoints + Trainer| V[evaluation]
    V -->|device scoring| T
    E --> V
    D --> V
    CB --> V
    M -->|label parquets| V
```

Two flows hand data between containers as files on disk:

1. **Card ingestion**: raw dump -> a `CardIngestionStage` -> the
   `CardBinder` (`data/final/cards/<game>.jsonl`), which gives every card
   its stable `nocab_uuid`. Everything downstream depends on it. Decks
   follow the same shape into the `DeckBox` (`data/final/decks/<game>.db`).
2. **Metric -> dojo**: raw dump -> a metric -> a parquet of (input, label)
   rows under `data/metrics/` -> a dojo, which looks each row's cards up
   in the binder. [`../docs/metric_dojo_inventory.csv`](../docs/metric_dojo_inventory.csv)
   lists every metric and the dojo that reads it.

## Containers

| Container | Status | What it is |
|---|---|---|
| [`schema/`](schema/) | stable | Shared types every container uses: `GameId`, `GenericCard`, `GenericDeck`, `Provenance`, `DataSource`, `HoldoutSpec`, splits, input/output shape hints, and `GenericCardFactory` (non-mutating card edits by path copying). Plain data, no README. |
| [`utils/`](utils/README.md) | stable | General-purpose helpers ported from the author's other libraries, treated as a vendored external library (imports nothing else from `src/`): `DropTable`, a nestable, filterable weighted random choice. |
| [`data_retrieval/`](data_retrieval/README.md) | stable | One downloader per external source, writing untouched raw dumps to `data/raw/`. |
| [`data_refinement/`](data_refinement/README.md) | in progress | Raw data -> the card binder, the deck box, and metric parquets. |
| [`encoder_model/`](encoder_model/README.md) | in progress | The embedding model (PyTorch only): text encoder + embedding head, single- and multi-card. |
| [`dojos/`](dojos/README.md) | in progress | Training tasks: each yields batches within the trainer's budget and scores embeddings with its own small decoder head and loss. |
| [`teacher/`](teacher/README.md) | in progress (provisional placement) | Per-game teacher vectors from deck co-occurrence (PPMI + SVD, no text), and each card's teacher neighbours, cached per holdout under `data/teachers/`. The student (the encoder) trains on them through the `teacher_contrastive.<game>` dojos. |
| [`training/`](training/README.md) | in progress | Two trainers over shared building blocks (`common/`): the object trainer (`object_training/`: phases, rounds and steps over a diet of dojos, with saturation-based stopping, fault isolation and checkpointing; runs from a YAML config via `scripts/run_training.py`, on CPU or GPU) and the resident trainer (`resident_training/`: the embedding head on device-resident tensors; runs from a YAML config via `scripts/run_resident_training.py`; GPU acceptance runs pending). |
| [`evaluation/`](evaluation/README.md) | in progress | Post-training evaluation of encoder checkpoints (intrinsic: embedding-table analyses against card labels; extrinsic: fresh-dojo-head curves on a frozen encoder via `Trainer`). Also `device_scoring/`: embeddings scored on the device from index tensors, the one definition of each statistic, which the resident trainer calls each round on TEST. |

## Logging

[`run_logging.py`](run_logging.py) is the one logging setup every script
in `scripts/` calls at the start of `main()`. `src/` modules log through
`logging.getLogger(__name__)` and never configure logging themselves.

- **Console:** `HH:MM:SS LEVEL logger: message`, at `--log-level`
  (default INFO). Lines are written through tqdm, so they don't break
  progress bars.
- **Log file:** full ISO timestamps plus `file.py:line`. It gets DEBUG
  and above from `src.*` and `scripts.*`, INFO and above from other
  libraries, plus Python warnings, uncaught tracebacks and a header line
  naming the command, commit, host and versions.
- **Where the file goes:**
  - training: `logs/run_training/<YYYY-MM-DD_HHMMSS>.log` from the first
    line. Once the run directory exists, the log is copied into
    `<run_directory>/run.log` and both files are written from then on. A
    `--check` run, or one that fails before its run directory exists, only
    gets the `logs/` file;
  - evaluation: `data/evaluations/<name>/run.log`;
  - other pipeline scripts: `logs/<script>/<YYYY-MM-DD_HHMMSS>.log`;
  - report scripts, whose printed output is the product: no file.

  `--log-file` overrides the default file, and `--log-level` sets the
  console level.

```python
_logger = script_logger(__file__)

def main() -> None:
    parser = argparse.ArgumentParser()
    add_logging_arguments(parser)
    args = parser.parse_args()
    configure_logging(logging_settings_from(args, script_log_path(__file__)))
    _logger.info("starting")
```

## A naming note: `Dojo` vs. `Gym`

A **`Dojo`** is a non-episodic task: example in, label, loss out, the
supervised/multi-task shape every task here uses. **`Gym`** is reserved,
unused, for a reinforcement-learning-shaped task (episodic
`reset()`/`step()`, rewards), so that if one is ever added its name says
which kind of loop it needs.
