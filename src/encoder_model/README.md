# encoder_model

The card embedding model itself: PyTorch code only, with no data loading
and no training. A card goes through a `CardEmbeddingPipeline` of four
injected stages:

```
text encoder -> [token enrichment] -> token pooling -> embedding head
texts           token states          one vector       one embedding
                (optional)            per card         per card
```

The multi-card model adds self-attention across the cards of one group,
so each card's embedding is contextualized by the rest of its group.

The chunked model (`chunked/`) reads a card as a weighted set of frozen
chunk vectors instead (one per field, or the whole card as one chunk):

```
card chunks -> frozen stages -> [key normalization] -> chunk reader -> embedding head -> context stage
(card_chunking)  one vector       (optional)              one vector     one embedding     one embedding,
                 per chunk                                per card       per card          seeing its group
```

## Files

- `text_encoder.py` - `TextEncoder` Strategy, texts -> `TokenEncoding`
  (token states plus attention mask), with `output_dim` (the token
  width). `PretrainedTextEncoder` wraps a Hugging Face model
  (ModernBERT-base by default, `max_length=384`, optionally frozen) and
  batches texts by length to limit padding. `LayeredTextEncoder` is a
  TextEncoder that can run in two parts, split after any layer
  (`layer_count`, `encode_through(texts, layer)`, `encode_from(encoding,
  layer)`, `is_frozen_through(layer)`, `keep_frozen_layers_in_eval()`): what a
  token cut inside the encoder needs; its frozen layers stay in eval
  mode, so a cache never stores train-mode states. `StaticEmbeddingTextEncoder` is a small from-scratch
  alternative.
- `modernbert_text_encoder.py` - `ModernBertTextEncoder(checkpoint,
  trainable_top_layers=0)`, the `LayeredTextEncoder` for ModernBERT
  checkpoints: frozen except its top `trainable_top_layers` layers and
  final norm (the frozen layers stay in eval mode). Its `encode` runs
  split at that boundary, so every use takes one forward path.
  `load_text_encoder(checkpoint, trainable_top_layers)` picks it for a
  ModernBERT checkpoint and a frozen `PretrainedTextEncoder` otherwise.
- `modernbert_layer_stack.py` - `ModernBertLayerStack(model)`, an Adapter
  that replays `ModernBertModel.forward` in two halves (`run_through`,
  `run_from`), with the same masks, rotary tables and positions; the
  halves reproduce the whole model exactly. Supports the `sdpa` and
  `eager` attention implementations.
- `enrichment/` - `TokenEnrichment` Strategy, `TokenEncoding` ->
  `TokenEncoding` (same mask, width may change), the pipeline's optional
  slot. `TokenWhitening(stats)`: `(x - mean) @ projection` on every token,
  in float32 with autocast off (the projection's large scales would
  otherwise run through an fp16 matmul, amplifying its rounding); mean
  and projection are non-trainable buffers, so they are saved in
  `encoder.pt`. `TokenWhitening.from_stats_file(path, checkpoint)` loads
  a stats file and refuses one fitted on another text encoder.
- `whitening/` - fitting a token whitening, in three reusable parts:
  `sample_calibration_cards(card_lookup, CalibrationSampleOptions)` picks
  up to `cards_per_game` TRAIN-tier cards per game under a `HoldoutSpec`
  (held-out games are never TRAIN; each game's unknown-card placeholder
  is skipped) and returns a `CalibrationSample` (the cards plus the
  holdout that picked them); `CovarianceAccumulator` streams a float64
  mean and covariance of any vectors; `fit_token_whitening(text_encoder,
  sample, WhiteningFitOptions)` encodes the sample exactly as the
  pipeline serializes cards and returns `WhiteningStats` - the PCA
  whitening of every real token (top `components`, default all; each
  eigenvalue regularized by adding `relative_eps` times the largest), with the
  checkpoint and holdout it came from. `WhiteningStats.save`/`load` use a
  `.pt` file; `require_fitted_on(checkpoint)` refuses another encoder.
  Command line: `scripts/fit_whitening.py --holdout-from <run config>
  --out <path>`.
- `fixed_width_stage.py` - `FixedWidthStage`, the shared base of the
  enrichment, pooling and head interfaces: validated, read-only
  `input_dim` / `output_dim`.
- `pooling/` - `TokenPooling` Strategy, `TokenEncoding` -> one vector per
  card, ignoring padding whatever it holds (`zero_padding` selects rather
  than multiplies, so NaN at padding cannot leak): `MeanPooling` (no
  parameters),
  `AttentionPooling(num_queries)` (learned queries, each a softmax-weighted
  average of the tokens; outputs concatenated, so `output_dim` is
  `num_queries * input_dim`; its math is `query_pooling.pool_by_queries`,
  shared with `chunked/`'s query reader), and `TransformerPooling(inner)` (trainable
  pre-norm transformer layers over the tokens, then a mean or attention
  pooling).
- `embedding_head.py` - `EmbeddingHead` Strategy, one pooled vector per
  card -> one embedding: `LinearEmbeddingHead`, `ResidualMlpEmbeddingHead`.
  Every head's output ends in a LayerNorm with no gain or bias (mean 0,
  variance 1 across the coordinates, L2 norm sqrt(`output_dim`)), so the
  embedding scale cannot drift; the multi-card model's self-attention
  stack ends in the same norm.
- `group_attention_spec.py` - `GroupAttentionSpec(num_layers=2,
  num_heads=4, ffn_dim=1024, dropout=0.1, norm_first=True)`: the settings
  of a self-attention stack over a group's cards, the one source of its
  defaults (read by training's `ModelSpec.group_attention` for
  `MultiCardModel`, and by the chunked model's context stages). It does
  not know the width: `require_fits_width(width)` is the one check that
  the heads divide one (`ValueError`), called by every spec that pairs
  the two and by the builder below.
- `group_attention_encoder.py` - `build_group_attention_encoder(width,
  spec)`: the self-attention stack both multi-card models run after the
  head (`MultiCardModel.self_attention` and the chunked
  `GroupAttention`): ReLU layers, batch first, no positional encoding,
  closed by a LayerNorm without gain or bias. One builder, so one
  model's `state_dict` loads into the other.
- `chunked/` - the chunked card model: `ChunkBatch` (its whole
  input: cards over packed chunk slots, with vectors, weights in [0, 1],
  key ids and card offsets), `CardGroups` (which
  cards attend to each other), `KeyRegistry`,
  `FrozenChunkEncoder` (chunk texts -> frozen pooled vectors, through the
  feature cache), `KeyStatistics` and `KeyNormalization`, the
  `ChunkReader`s, the `ContextStage`s and `ChunkedCardModel`
  (`forward(batch, groups)`, and `embed(cards)` for any card). See its
  README.
- `card_embedding_pipeline.py` - `CardEmbeddingPipeline(text_encoder,
  enrichment, pooling, embedding_head, feature_cache=None)`: the one
  place the stages are chained. `embed(cards)` serializes, encodes,
  enriches (when an enrichment is given), pools and projects; every card
  is independent. With a `feature_cache` (see `feature_cache/`), the
  stages before the cache's cut run only on texts the cache has not
  seen, and `warm(cards, precision)` fills it ahead of time. The
  constructor refuses a cache when a stage before its cut is trainable.
  Every
  stage reports `input_dim`/`output_dim` (the text encoder only
  `output_dim`), and the constructor raises `ValueError` if adjacent
  widths differ. Its `output_dim` is the one source of a model's
  embedding width.
- `pipeline_cut.py` - `PipelineCut` Strategy, the pipeline split in two
  where a cache stands in: `encode_before_cut(texts)` (what the cache
  stores) and `pool_after_cut(features)` (the rest, up to the pooled
  vector). `PooledCut` (everything before the head; also the no-cache
  path), `EncoderOutputCut` (any text encoder's whole token output) and
  `LayerCut(k)` (a `LayeredTextEncoder`'s states after layer k; its
  layers above k, the enrichment and the pooling run live and may
  train).
  `build_pipeline_cut(cut_point, ...)` builds the one the cache's
  `CutPoint` names.
- `feature_cache/` - `FrozenFeatureCache`, what the stages before a cut
  make of each card text (a pooled vector, or ragged token states), kept
  in a chain of tiers. The VRAM and pinned-RAM tiers are
  slabs under a swappable `SlotPolicy` (LRU by default). The disk tier
  is SQLite, one row set per frozen-stage fingerprint, so runs share
  encodes. The cache is keyed by the serialized text, so modded cards
  get their own entries, and it is never part of `state_dict()`.
- `card_encoder_model.py` - `CardEncoderModel(card_pipeline)`, the
  Template Method base of both models; it owns the `card_pipeline` and
  exposes `warm(cards, precision)` and `feature_cache_stats()`.
  `forward` runs one batched path for every input shape: flatten the
  batch's cards, one `card_pipeline.embed` call, scatter into a padded
  `(sequences, max_cards, d)` tensor, the subclass's
  `contextualize(cards, mask)`, then zero the padding. A subclass
  supplies only `contextualize`, in which a card may depend only on the
  real cards of its own sequence. Also `embedding_dim` and
  `isolated_embeddings(cards, precision)`: every card embedded on its
  own, as a float32 `(N, embedding_dim)` CPU tensor, deterministically
  (eval mode) - the context-free view evaluation stores and analyses.
- `single_card_model.py` - `SingleCardModel(card_pipeline)`: every card
  embedded on its own by the pipeline; `contextualize` is the identity.
- `multi_card_model.py` - `MultiCardModel(card_pipeline, num_heads,
  num_layers, ...)`: the pipeline, then the shared attention stack
  (`group_attention_encoder.py`) at the pipeline's `output_dim`. `contextualize` is one self-attention call
  over every padded sequence, with a key padding mask; an empty sequence
  gets one unmasked dummy slot (a fully masked row would give NaN), which
  `forward` zeroes.
- `precision.py` - `Precision` (`"fp32"`/`"fp16"`/`"bf16"`) and
  `precision_of(value)` (text from a file or config -> `Precision`, or
  `ValueError`),
  `autocast_for(model, precision)`, `autocast_on(device, precision)`
  (exactly that precision even inside an outer autocast: fp32 turns
  autocast off), and `inference_context(model,
  precision)` (eval mode + no_grad + autocast, prior mode restored). Shared
  by `training/` and `isolated_embeddings`.
- `reference_card_pipelines.py` - preset pipelines as factory functions
  (`build_linear_projection_pipeline`, `build_residual_mlp_pipeline`,
  `build_attention_pooling_pipeline`, `build_from_scratch_pipeline`),
  shared by both models' presets.
- `reference_singlecard_models.py` / `reference_multicard_models.py` -
  preset models around those pipelines, e.g. `LinearProjectionCardModel`
  (frozen ModernBERT, mean pooling, linear head: the floor baseline).
  Presets are for convenience; an experiment builds its own pipeline
  (`scripts/run_training.py`, `build_card_pipeline`).
- `TODO.md` - next steps: alternative text encoders, head architectures,
  whitening after pooling, a card encoder over raw tokens, and a
  thawed-encoder model.

## Input shapes

`model(x)` (`forward`) always reads `x` as a batch, which is what
`Trainer` and the dojos pass, and returns `ModelEmbeddings`
(`src/schema/padded_embeddings.py`):

| input | each example is | returned |
|---|---|---|
| list of cards | one card, its own length-one sequence | `PaddedEmbeddings`, `SINGLE_CARD`, `max_cards == 1` |
| list of card lists | one sequence, contextualized on its own | `PaddedEmbeddings`, `MULTI_CARD` |
| list of lists of card lists | one sequence per group | nested lists, one tensor per card (`[]` for an empty group) |

So in `MultiCardModel` a batch of single cards never sees each other.
`PaddedEmbeddings` holds `cards (examples, max_cards, d)`, a device
`mask`, its `shape` and host `lengths`. Cards are left-aligned in input
order, padding slots are exactly zero, and `max_cards` is this batch's
longest example. An example may be empty, except the first: the shape
is read from it. A bare `GenericCard` is not a batch and raises
`TypeError`; code that holds one example wraps it in a one-example
batch.

## How to run

```python
from src.encoder_model.reference_singlecard_models import LinearProjectionCardModel

model = LinearProjectionCardModel(card_embedding_size=256)
embeddings = model([card_a, card_b])  # PaddedEmbeddings; .cards is (2, 1, 256)
decks = model([[a, b, c], [d]])       # PaddedEmbeddings; .cards is (2, 3, 256), lengths (3, 1)
table = model.isolated_embeddings(cards, "fp16")  # (len(cards), 256) float32, no context
```
