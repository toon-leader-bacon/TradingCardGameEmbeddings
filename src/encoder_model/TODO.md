# TODO (encoder_model): beyond the frozen linear baseline

Started 2026-09-29. Every run so far uses a frozen pretrained text
encoder (`answerdotai/ModernBERT-base`), token whitening, mean pooling
and a small head. Mean pooling a masked-LM's token states blurs exactly
the details cards turn on (a 7 vs an 8, which keyword attaches to which
clause, negation), and no depth after the pool can recover them. The
2026-10-10 pooling pilot compared the trainable poolings in `pooling/`
(multi-query attention, transformer layers over the tokens): they added
little over whitened mean pooling for deck signal, though unwhitened
4-query attention kept numeric fields best. Two arms are still open; see
`experiments/TODO.md`, "Pooling and whitening".

- [ ] **Consider alternative text encoders.** ModernBERT-base was chosen
  in `src/training/Notes.md` (license, 8k context, code-heavy
  pretraining). Worth comparing, on the same dojos and the evaluation
  suite (`plans/archive/evaluation.md`): embedding-tuned models
  (`nomic-ai/modernbert-embed-base`, which needs its prefixes;
  `jinaai/jina-embeddings-v2-base-code`, which needs
  `trust_remote_code`), ModernBERT-large if VRAM allows, and a small
  decoder model's hidden states. Re-run `scripts/report_card_content.py`
  for token counts under any new tokenizer.
- [ ] **Measure the token cut in training.** `feature_cache: {cut:
  tokens}` exists (with `cut_layer` and `trainable_text_layers` for
  ModernBERT). Not yet measured in a real run: step time with attention
  pooling, VRAM/RAM tier sizing (fp16 token states: gwent ~175 MB, MTG
  ~9 GB), hit rates under the mixed diet. Random noise mods (key
  shuffle, random key mask) give a new text on nearly every draw, so
  they gain nothing from any cache.
- [ ] **Bucket the live upper half by length.** After a token-cut
  lookup, `RaggedTokenStates.to_encoding` pads the whole batch to its
  longest card before the encoder's layers above the cut run; sorting
  into length buckets first (as `PretrainedTextEncoder` does) would cut
  wasted attention, which matters once layers above the cut train.
- [ ] **A disk tier for encoders without a pinned source.** The disk tier
  refuses a fingerprint whose text encoder has no checkpoint revision,
  so an encoder trained here (or a local path) only gets the memory
  tiers. A weights digest as the source would let it use the disk.
- [ ] **Split other architectures.** Only ModernBERT is a
  `LayeredTextEncoder` (`ModernBertLayerStack`). Another Hugging Face
  architecture needs its own small adapter; any `TextEncoder` can
  already be cached at its whole output (`cut: tokens`, no
  `cut_layer`).
- [ ] **Whitening after pooling.** `TokenWhitening` whitens
  tokens before pooling only. Offline, whitening the mean-pooled card
  vector instead scored best (`experiments/2026-10-10_pooling_probe/NOTEBOOK.md`). After a
  fixed pooling it is fit once (`CovarianceAccumulator` on pooled
  vectors); after a trainable pooling its statistics drift as the
  pooling trains, so it needs a recalibration policy: every N steps or
  rounds, at phase boundaries, or a running estimate (BatchNorm-style).
  Decide the cadence, and whether a trainable head right after it makes
  it redundant.
- [ ] **Shrink the disk tier's rows.** `SqliteFeatureStore`'s file runs
  about 3x its row payload: every `features` row repeats the 64-character
  fingerprint digest as `TEXT`, and the default 4 KiB page holds only
  about two 1.5 KB pooled rows. A row should hold little more than a
  small integer row-set id (a foreign key into `row_sets`, which keeps
  the digest once), the 16-byte text key and the vector, plus a larger
  `page_size`. Optionally add the card's `nocab_uuid` as a plain column,
  so a row's text can be recovered from the card binder later. It cannot
  replace the text key: a mod keeps the uuid and changes the text, so one
  uuid has many rows. Storing it means threading uuids through
  `FrozenFeatureCache.features` and `FeatureStore.put_many`, which take
  texts and keys only today.
- [ ] **Avoid the round trip on a disk hit with a RAM tier.** A disk hit is
  decoded on the CPU, moved to the caller's device, and then promotion
  copies it back to the pinned RAM slab: CPU -> GPU -> CPU per hit.
  Cheap at pooled widths (1.5 KB a row), but it grows with v1.3's
  token-level cuts (~400 KB a card). `TieredFeatureStore` could promote
  host-side rows to host tiers before the copy to `device`.
- [ ] **A card encoder that reads the token sequence directly.** Shelved
  2026-10-10 when the model was split into text
  encoder -> optional token enrichment -> token pooling -> embedding
  head. The alternative skips pooling: the card encoder (or the
  multi-card attention stack) consumes every card's token states, so no
  detail is averaged away before cards meet each other. Much more
  compute per group (cards x tokens instead of cards). Revisit once the
  pooling arms are measured.
- [ ] **Train a model with a thawed text encoder.** `PretrainedTextEncoder`
  already takes `trainable`, and `Phase.encoder_trainable` / `encoder_lr`
  exist, but no reference model or run config sets them. Build one (likely
  a frozen head-only phase first, then a thawed phase at a small
  `encoder_lr`) and practice: VRAM at 256/384 tokens (measurements in
  `src/training/Notes.md`: bs 16 at 256 tokens ~5.6 GiB, bs 32
  ~9.2 GiB; 512 tokens needs gradient checkpointing past bs 16), gradient
  checkpointing, the fp16 GradScaler on the real LM, and watching for
  Windows silently spilling VRAM into system RAM.

- [ ] **Tiered feature serving returns if X outgrows VRAM.** Resident v2
  keeps all of X on the device and uses `feature_cache/` only to persist
  frozen-stage outputs while X and the chunk tables are built. The
  VRAM/RAM/disk tiers, prefetch and slot policies matter again once the
  corpus no longer fits; ideas for then, from the archived
  `plans/archive/frozen_feature_cache.md` (v1.4): train-from-cache parity
  against an uncached run, a fixed pool of K augmentations per card, and
  locality-aware sampling (N decks or one game's cards per episode, sized
  to the cache; prior art GNS, ClusterGCN).

## Chunk reader with self-attention (from `plans/archive/resident_training.md`, 2026-12-20)

- [ ] **Let a card's chunks see each other before pooling** (SAB/ISAB
  before PMA). Today's PMA never lets chunks attend to one another, so
  any test of finer chunks (the chunk forest, `src/data_refinement/card_chunking/README.md`)
  is biased against them: text that BERT embeds together (an attack's
  cost, damage and text) must be re-linked by the model. This needs its
  own plan (`architect`), and is an arm of the chunk depth experiment
  (`experiments/TODO.md`, "Card inputs and variants").
