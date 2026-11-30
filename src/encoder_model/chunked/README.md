# chunked

The chunked single-card model: a card read as a weighted set of frozen
chunk vectors (one per field, or the whole card as one chunk; see
`src/data_refinement/card_chunking/`) instead of one vector for its
whole text. The model never sees training's X, uuids or mods: its whole
input is a `ChunkBatch`, which training's card assembler builds from X,
or which `embed(cards)` builds from any card JSON.

## Files

- `chunk_batch.py`: `ChunkBatch(vectors, weights, key_ids)`: B cards x C
  chunk slots, float32 vectors `[B, C, d]`, float32 weights `[B, C]` in
  [0, 1] (0 absent or dropped, 1 full, between dimmed) and int32 key ids
  `[B, C]`. It checks shapes, dtypes and devices once, from metadata
  (no device read). The chunk axis is a set.
- `key_registry.py`: `KeyRegistry(names)`: a run's one key-id space;
  id i + 1 is `names[i]`, a `KeyName` `(GameId, key)`; id 0 is `NO_KEY`
  (whole-card chunks, padding, unknown names). `names()` is what a
  checkpoint records, so ids are run-local.
- `frozen_chunk_encoder.py`: `FrozenChunkEncoder(text_encoder,
  enrichment, pooling, fingerprint, cache)`: chunk texts -> fp16 pooled
  vectors, `encode(texts, device, cacheable=None, durable=None)`. A plain
  class, not an `nn.Module`: its frozen stages are never trained or saved.
  It refuses parts that disagree with the fingerprint (pooled cut, fp16
  or fp32 storage, encoder source, enrichment present exactly when named,
  width, the cache's fingerprint).
- `key_statistics.py`: `KeyStatistics` (per key name a mean and an
  optional per-dimension scale; the global mean and scale), its
  `KeyStatisticsStamp` (holdout, frozen stages, chunker and version, the
  fitted games' chunk snapshot stamps) and `UnseenKeyPolicy`
  (`global_fallback`, `raw`).
- `key_normalization.py`: `KeyNormalization`, `(vector - centre[key]) /
  scale[key]` from fixed buffers `[K, d]` indexed by registry id, built by
  `from_statistics(statistics, registry, policy)`. Buffers, not
  parameters: never trained, saved with the model's state.
- `chunk_readers.py`: the `ChunkReader` Strategy, a `ChunkBatch` -> one
  vector per card: `MeanChunkReader` (the weight-normalized mean) and
  `QueryChunkReader(input_dim, num_queries)` (PMA-K: K learned queries
  over the chunks with `log(weight)` added to the scores, outputs
  concatenated; `../pooling/query_pooling.py`).
- `chunked_card_model.py`: `ChunkedCardModel(chunker, encoder, registry,
  normalization, reader, head)`: `forward(batch)` and `embed(cards)`. Its
  state is the normalization's buffers, the reader and the head; the
  chunker, encoder and registry are plain attributes.

## How it works

Two ways in, one way out:

```mermaid
flowchart LR
    Cards[cards] --> Chunker[chunker.chunks_of] --> Encoder[FrozenChunkEncoder.encode]
    Encoder --> Padded[padded ChunkBatch, key ids from KeyRegistry]
    Assembler[training's card assembler: X + mods] --> Batch[ChunkBatch]
    Padded --> Forward
    Batch --> Forward[forward]
    Forward --> Norm[KeyNormalization, optional] --> Reader[ChunkReader] --> Head[EmbeddingHead]
```

- **Same text, same vector, through the cache.** X's build and
  `embed(cards)` both encode through `FrozenChunkEncoder`, at exactly the
  fingerprint's compute precision (`autocast_on`, even inside an outer
  autocast) and rounded through its storage dtype. A padded text encoder's
  output still depends slightly on its batch (ModernBERT at fp16: about
  0.2% relative, from the padding length), so the two agree bit for bit
  only when they share a cache, which keeps each text's first encode; X's
  build should put its encodes on the disk tier (`durable=True`).
- **One rule for keys without statistics.** Every registry id without
  fitted statistics, `NO_KEY` included, gets the `UnseenKeyPolicy`:
  `global_fallback` centres by the global mean and scales by the global
  scale; `raw` leaves it alone. Held-out games' keys (a registry id with
  no statistics) and keys unknown to a checkpoint (`NO_KEY`) are treated
  alike, so the resident and live paths agree.
- **Weights.** Every reader ignores chunk order, excludes weight-0
  chunks and gives zeros for a card with no weight (the query reader
  gives such a card finite log weights first, so its gradient is finite
  too).
- **Do-not-cache cards.** `embed` passes `GenericCard.cacheable` per
  chunk text, so a stamped card's texts are encoded but never stored.

## How to run

```python
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.encoder_model.chunked.chunk_readers import QueryChunkReader
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.encoder_model.chunked.frozen_chunk_encoder import FrozenChunkEncoder
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.embedding_head import ResidualMlpEmbeddingHead

encoder = FrozenChunkEncoder(text_encoder, whitening, MeanPooling(768), fingerprint, cache)
model = ChunkedCardModel(
    chunker_of(ChunkerKind.FIELD), encoder, KeyRegistry(names), None,
    QueryChunkReader(768, num_queries=8), head)
model.embed([card])          # float32 [1, D], any card JSON
model(batch)                 # a ChunkBatch from training's assembler
```
