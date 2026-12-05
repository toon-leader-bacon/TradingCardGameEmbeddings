# resident

The resident trainer's parts: training the chunked card model
(`../../encoder_model/chunked/`) with every card's chunk vectors resident
on the device. So far: the model's settings, how they build a model, its
checkpoint files, and the trainer's parts below the step loop (order
composition, head optimizers, the StageManager). The trainer loop, run
config and dojo catalog are not built yet. The dojo contract they serve
is `../../dojos/resident/`.

## Files

- `chunked_model_spec.py`: the settings, as frozen specs.
  - `FrozenEncoderSpec(text_encoder, whitening_stats, compute_precision)`:
    the frozen stages in a form that rebuilds them: a pretrained text
    encoder (a checkpoint name, loaded frozen), optional token whitening,
    and mean pooling (the only pooling a frozen stage can have).
  - `KeyNormalizationSpec(statistics, unseen_keys=global_fallback)`.
  - `ReaderSpec = MeanReaderSpec | QueryReaderSpec(num_queries)`.
  - `EmbeddingHeadSpec = LinearHeadSpec(size) |
    ResidualMlpHeadSpec(size, hidden_dim=512, num_blocks=3)`.
  - `ChunkedModelSpec(chunker, chunker_version, frozen, key_normalization,
    reader, head, context)`: the model's identity. The feature cache is
    not part of it (a runtime setting, passed beside it), nor the
    `KeyRegistry` (derived from the run's chunk snapshots).
  - `build_frozen_chunk_encoder(spec, device, feature_cache=None)`: the
    `FrozenChunkEncoder`, its fingerprint (fp16 storage, pooled cut) and
    optional cache; it refuses a cache that is not pooled fp16.
  - `build_chunked_model(spec, encoder, registry, statistics, device)`:
    the `ChunkedCardModel`, its trained stages initialized from torch's
    global RNG (the caller seeds it). It refuses a `chunker_version`
    other than the code's, statistics given exactly when the spec has no
    key normalization (or missing when it has), and statistics fitted
    under another chunker or other frozen stages than the encoder's. The
    run's full statistics check (holdout, snapshots) is
    `KeyStatisticsStamp.require_fits`, at assembly.
- `chunked_checkpoint.py`: a checkpoint directory that rebuilds the model
  from its files alone. `save_chunked_model(directory, model, spec,
  holdout)` writes `encoder.pt` (the model's state), `model_spec.yaml`
  (the spec, its stats paths naming the copies), `frozen_stages.json`
  (the encoder's fingerprint, text encoder revision included),
  `key_registry.json`, `holdout.json` (readable by the object path's
  `load_checkpoint_holdout`) and copies of the whitening and key
  statistics files. The caller stages and renames the directory.
  `load_chunked_checkpoint(directory, device, feature_cache=None)`
  rebuilds the model in eval mode and refuses frozen stages that now
  build differently (e.g. a text encoder the Hub serves at another
  revision), another chunker version, and normalization buffers that
  differ from the copied statistics file (which is authoritative).

- `order_composition.py`: `OrderComposer(assembler)` turns a step's
  orders (`DojoOrder(dojo, order)`) into one model input,
  `ComposedBatch(batch, groups, layout)`. Each segment is assembled
  under its chain, widened to the run-wide `chunk_width` (the largest
  `C_max` over the run's games plus the assembler's `extra_slots`;
  empty slots are zero vectors, weight 0, `NO_KEY`) and concatenated, so
  every step has one shape as long as every order fills the budget. Group
  ids run consecutively across segments (built on the host, one copy),
  copies default to 1, and the layout gives each order's dojo and
  `[start, stop)` rows (`OrderSlice`).
- `head_optimizers.py`: `HeadOptimizers`, one fused AdamW per dojo head
  by dojo name (fused, so a non-finite step can be skipped on the device
  through the optimizer's `found_inf`). `register(dojo, head | None)` at
  assembly, `optimizer_of`, `renew(dojo, head)` after a head reset (the
  moments do not carry over), `set_learning_rate` (every head, and heads
  registered later), `move_state_with_head(dojo)` (the optimizer state
  onto its parameters' devices after a move), `state_multiplier()` (2)
  and `state_dict()` (headed dojos only).
- `stage_manager.py`: `StageManager(budget_bytes, fixed_bytes, dojos,
  heads)` keeps the device within a VRAM budget. Always resident and not
  units: X, the model, the encoder optimizer and an activation reserve
  (`fixed_bytes`; refused at construction if over budget). Units
  (`StageUnit(dojo, DojoPart)`): each dojo's TRAIN tables, scoring tables
  and head (parameters x 4 bytes x (parameter, gradient and optimizer
  state); headless dojos have none), sized from `footprint()`.
  `windows(phase, held_out)` plans a phase's windows (`StageWindow(
  trained, scored)`: the diet dojos with every part, the held-out dojos
  with scoring tables and head); this version plans exactly one and
  refuses a phase that does not fit. `enter(window)` benches every unit
  leaving the device, across all dojos, before loading any, moving a
  head's optimizer state with it; `tiers()` says where each unit is.
  Several windows, staging on a side stream and deck tables as units
  come later behind the same interface.

The `model:` section's shape is read and written in one place,
`../config_parsing/chunked_model_parsing.py`: `parse_chunked_model`
reads a run config's section or a checkpoint's `model_spec.yaml` (the
strict `ConfigSection` rules: unknown or unread keys raise), and
`model_config_of(spec)` writes the same shape back.

```yaml
model:
  chunker: field                       # a ChunkerKind
  chunker_version: 1                   # optional: the code's when absent
  frozen:
    text_encoder: answerdotai/ModernBERT-base
    whitening_stats: data/whitening/modernbert_tokens.pt   # optional
    compute_precision: fp16
  key_normalization:                   # optional: none when absent
    statistics: data/key_statistics/run.pt
    unseen_keys: global_fallback       # optional (the default)
  reader: {kind: query, num_queries: 8}                    # or {kind: mean}
  head: {kind: residual_mlp, size: 256, hidden_dim: 512, num_blocks: 3}
                                       # or {kind: linear_projection, size: 256}
  context: {kind: none}
```

`context: {kind: group_attention, ...}` is refused at parse time until
the `GroupAttention` stage is built (its fields are checked first).

## How to run

```python
from src.training.resident.chunked_checkpoint import load_chunked_checkpoint, save_chunked_model
from src.training.resident.chunked_model_spec import build_chunked_model, build_frozen_chunk_encoder

encoder = build_frozen_chunk_encoder(spec.frozen, device)
torch.manual_seed(seed)
model = build_chunked_model(spec, encoder, tables.registry, statistics, device)
save_chunked_model(run_dir / "latest", model, spec, holdout)
model = load_chunked_checkpoint(run_dir / "latest", device)
```
