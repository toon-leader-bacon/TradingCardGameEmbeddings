# resident

The resident trainer's parts: training the chunked card model
(`../../encoder_model/chunked/`) with every card's chunk vectors resident
on the device. So far: the model's settings, how they build a model, and
its checkpoint files. The trainer itself is not built yet.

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
