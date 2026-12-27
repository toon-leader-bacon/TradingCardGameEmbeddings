# chunked

The chunked card model: a card read as a weighted set of frozen chunk
vectors (one per field, or the whole card as one chunk; see
`src/data_refinement/card_chunking/`) instead of one vector for its
whole text, then optionally contextualized by the other cards of its
group. The model never sees training's X, uuids or mods: its whole
input is a `ChunkBatch` and its `CardGroups`, which training builds from
X, or which `embed(cards)` builds from any card JSON.

## Files

- `chunk_batch.py`: `ChunkBatch(vectors, weights, key_ids,
  card_offsets)`: B cards over P packed slots, card-major. Float32
  vectors `[P, d]`, float32 weights `[P]` in [0, 1] (0 absent, dropped or
  padding, 1 full, between dimmed), int32 key ids `[P]` and int32
  `card_offsets` `[B + 1]`: card i owns slots `[card_offsets[i],
  card_offsets[i + 1])`, a card may own none, and slots past
  `card_offsets[B]` are padding that belongs to no card. The constructor
  checks shapes, dtypes and devices from metadata (no device read; the
  offsets' values are checked where they are written) and derives
  `slot_cards` `[P]` (each slot's card, B for padding) and
  `segment_offsets` (the cards, then the padding cut into pieces of at
  most `PADDING_PIECE` = 64 slots: `segment_reduce` works through each
  segment serially, and one long padding segment cost 3.6 ms a step at
  P 24,576), so no batch contradicts its offsets; an
  edit copies it with `dataclasses.replace`. `summed_by_card(values)`
  (`[P, ...] -> [B, ...]`) and `reduced_by_segment(values, "sum" |
  "max")` (`[B + 1, ...]`, the padding last) reduce per card at fixed
  shape with `torch.segment_reduce`, which repeats bit for bit on the GPU
  (`index_add`'s atomic adds do not). A card's slots are a set.
- `card_groups.py`: `CardGroups(group_ids, copies)`: int32 group ids
  `[B]` (rows with equal ids attend to each other, no other rows do) and
  float32 copy counts `[B]` (one row with copies n stands for n
  identical cards; `>= 1` is the producer's contract, unchecked).
  Grouping is explicit data, never inferred from nesting. It checks
  shapes, dtypes and devices from metadata. `singletons(count, device)`
  puts every card in a group of its own, copies 1 (the isolated view).
- `key_registry.py`: `KeyRegistry(names)`: a run's one key-id space;
  id i + 1 is `names[i]`, a `KeyName` `(GameId, key)`; id 0 is `NO_KEY`
  (whole-card chunks, padding, unknown names). `names()` is what a
  checkpoint records, so ids are run-local. `key_name_pairs(names)` /
  `key_names_of(pairs, where)` are the plain `[[game, key], ...]` form
  files record names in (a checkpoint's registry, a key statistics
  file).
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
  (`global_fallback`, `raw`). `save(path)` / `load(path)`: one `.pt` file
  of plain values and tensors (loadable with `weights_only=True`), tagged
  `key_statistics/1`: the names, one stacked `[K, d]` tensor per field,
  and the stamp (holdout and frozen stages as their JSON, each snapshot
  stamp as its schema metadata).
- `key_normalization.py`: `KeyNormalization`, `(vector - centre[key]) /
  scale[key]` from fixed buffers `[K, d]` indexed by registry id, built by
  `from_statistics(statistics, registry, policy)`. Buffers, not
  parameters: never trained, saved with the model's state.
- `chunk_readers.py`: the `ChunkReader` Strategy, a `ChunkBatch` -> one
  vector per card (`[B, output_dim]`), reduced per card over the packed
  slots at fixed shape with no device read: `MeanChunkReader` (the
  weight-normalized mean) and `QueryChunkReader(input_dim, num_queries)`
  (PMA-K: K learned queries over each card's slots with `log(weight)`
  added to the scores, a softmax per card, outputs concatenated; the
  scoring is `../pooling/query_pooling.py`'s `query_scores`). A card
  with no weight, or no slot, reads as zeros with finite gradients.
- `context_stages.py`: the `ContextStage` Strategy, the step after the
  head that lets a card depend on its group: `forward(embeddings,
  groups)`, `[B, D] -> [B, D]` (input and output width equal), where a
  row may mix only with rows of its own group. `NoContext(width)` is the
  identity (the single-card model). `GroupAttention(width, spec)` runs
  the shared attention stack (`../group_attention_encoder.py`, the same
  submodules as `MultiCardModel.self_attention`) over the whole batch as
  one sequence `[1, B, D]`, with one additive bias `[B, B]` from
  `group_attention_bias(groups, dtype)`: `log(copies[j])` where rows i
  and j share a group, `-inf` elsewhere. It calls the stack with
  `is_causal=False` (otherwise torch inspects the mask on the device)
  and with torch's fused attention fast path off for the call, since
  that path (eval mode without gradients) reads a float mask as a
  boolean one and drops the `log(copies)` terms. `ContextStageSpec` is
  the union of every stage's settings (`NoContextSpec`,
  `GroupAttentionSpec`); `context_stage_of(spec, width)` builds the
  stage (`ValueError` when the heads do not divide the width).
- `chunked_card_model.py`: `ChunkedCardModel(chunker, encoder, registry,
  normalization, reader, head, context, *, canonical_depth=FIELD_DEPTH)`:
  `forward(batch, groups)` and `embed(cards)`, which reads each card at
  the canonical depth (`Chunker.frontier_chunks_of`; depth 0 is refused
  for a chunker without roots). Its state is the normalization's buffers, the reader,
  the head and the context stage; the chunker, encoder and registry are
  plain attributes (read-only properties). The constructor checks that every width chains, the
  context stage's included; `forward` refuses groups whose card count or
  device differs from the batch's (from metadata, no device read).

## How it works

Two ways in, one way out:

```mermaid
flowchart LR
    Cards[cards] --> Chunker[chunker.frontier_chunks_of at the canonical depth] --> Encoder[FrozenChunkEncoder.encode]
    Encoder --> Live[packed ChunkBatch, key ids from KeyRegistry]
    Assembler[training's card assembler: X + mods] --> Batch[ChunkBatch + CardGroups]
    Live --> Forward
    Batch --> Forward[forward]
    Forward --> Norm[KeyNormalization, optional] --> Reader[ChunkReader] --> Head[EmbeddingHead] --> Context[ContextStage]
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
- **The live path is the isolated view.** `embed(cards)` puts every card
  in a group of its own (`CardGroups.singletons`), so a card's embedding
  never depends on the other cards passed with it, whatever the context
  stage.
- **Groups stay apart.** The only operation that mixes rows is the
  masked attention; every other stage works per row. For finite inputs,
  changing one group's rows leaves every other group's outputs
  unchanged (eval mode, or train mode under one generator state). A
  non-finite row poisons the whole batch (`0 * NaN` is NaN), which the
  trainer treats as a step fault.
- **Copies.** One row with copies n attends and is attended to exactly
  as n identical rows with copies 1 (eval mode, the same mods on every
  copy), so a weighted deck and its multiset differ only outside the
  model: per-copy mods and dropout, how a dojo's loss weights rows, and
  budget use.
- **Absent rows.** Padding rows are groups of their own and attend only
  to themselves; an Unknown placeholder row inside a group reads as
  zeros, so its group mates see a fixed "unknown card" token.
- **Do-not-cache cards.** `embed` passes `GenericCard.cacheable` per
  chunk text, so a stamped card's texts are encoded but never stored.

## How to run

```python
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.encoder_model.chunked.chunk_readers import QueryChunkReader
from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.encoder_model.chunked.context_stages import NoContextSpec, context_stage_of
from src.encoder_model.chunked.frozen_chunk_encoder import FrozenChunkEncoder
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.embedding_head import ResidualMlpEmbeddingHead

encoder = FrozenChunkEncoder(text_encoder, whitening, MeanPooling(768), fingerprint, cache)
model = ChunkedCardModel(
    chunker_of(ChunkerKind.FIELD), encoder, KeyRegistry(names), None,
    QueryChunkReader(768, num_queries=8), head,
    context_stage_of(NoContextSpec(), head.output_dim))
model.embed([card])          # float32 [1, D], any card JSON, isolated
model(batch, groups)         # a ChunkBatch and its CardGroups from training
model(batch, CardGroups.singletons(batch.card_count, device))  # every card alone
```
