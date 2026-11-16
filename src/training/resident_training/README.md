# resident_training

Status: in progress. Built: the row space, the inputs X, the positive
structures, sampling, losses and batch sources (everything one step
uses). Not built yet: the config, assembly, the trainer's outer loop and
`scripts/run_resident_training.py`; the design is in
`plans/resident_training.md`.

`ResidentTrainer` trains the single-card embedding head on tensors that
already sit on the device. Before step 1, each game's cards are turned
into V text variants and encoded once into X `[n, V, d]` (pooled frozen
features). The positive structures (real decks and/or teacher neighbours)
and, for the KL loss, the teacher target vectors are stored as index and
value tensors. A step is then integer sampling, one gather, the head's
forward pass, a loss and an optimizer step: no per-card Python objects,
no text and no feature-cache lookups. Its output is an encoder
checkpoint in the object trainer's format, plus `model_spec.yaml`.

## Files

- [card_rows.py](card_rows.py): `CardRows`, one game's row space: its
  `CardSnapshot` row order, the snapshot stamp, the run's holdout, the
  sentinel row and one read-only visibility mask per split (the row's
  card tier is visible in that split's view; never the sentinel).
  `card_rows_of(snapshot, holdout)` builds it; every per-game structure
  carries the `CardRows` it was built against, and
  `require_same_rows(other, what)` is the one check where two meet.
- [card_inputs.py](card_inputs.py): `CardInputs`, one game's X
  (`features [n, V, d]` fp16 on the model's device, zeros at the
  sentinel) and `variant_weights [V]` (each slot's TRAIN draw
  probability), with the `VariantTally` of how its texts were made.
  `build_card_inputs(rows, lookup, spec, model, precision)` builds it.
- [variants/](variants/README.md): the variant factory, which turns one
  card into its V texts from the config's `inputs:` recipes.
- [teacher_placement.py](teacher_placement.py): `teacher_placement_of
  (teacher, rows)` -> `TeacherPlacement`: each teacher row's card row,
  and which card rows the teacher covers (a non-zero vector).
- [positive_groups.py](positive_groups.py): `CsrRows` (CSR over card
  rows, its group count and sizes read once as plain ints), `DeckGroups`
  and `NeighbourLists` (one split each, with `dropped` and
  `min_cards_per_group`), and their builders `build_deck_groups` and
  `build_neighbour_lists`. Builds run on the CPU; `moved_to(device)`
  copies once.
- [target_table.py](target_table.py): `TargetTable`, one split's teacher
  vectors in card rows (unit where covered, zero elsewhere), for the KL
  loss; `build_target_table`.
- [game_tensors.py](game_tensors.py): `SplitPositives` (a source's TRAIN
  and TEST structures, neither empty) and `GameTensors` (the game's X
  plus those), each checking once that its parts share a row space and
  a device.
- [sampling.py](sampling.py): `SamplerSpec` (G, k; B = G × k),
  `TrainingBatch`, and the two samplers, `DeckSampler` and
  `NeighbourSampler`, which share one `draw`.
- [losses.py](losses.py): `LossValue` (loss and baseline, device
  scalars), the `BatchLoss` protocol, `InfoNceLoss` and `TeacherKlLoss`.
- [batch_source.py](batch_source.py): `BatchSource`, all the trainer
  sees of a source, and `GroupSource[P]`, which pairs one game's tensors
  with a sampler and a loss and refuses a pairing that does not fit (too
  groups smaller than k, a loss bound to another game's rows or device).

## How X is built

`build_card_inputs` makes a `VariantFactory` for the game (the
`VariantSpec` and the game's `deck_defining_fields`), fetches every
card in row order, and asks the factory for each card's V texts. It
encodes them in blocks of 4,096 cards with
`CardEmbeddingPipeline.pooled_features` (everything before the head,
without autograd, in eval mode, through the model's own feature cache
when it has one, misses kept on its disk tier), and writes each block
into an X allocated once. Every factory text is deterministic, so the
first build of a recipe set encodes about n × V new texts (minus the
canonical slot, usually cached already) and later runs read them from
the cache. X has a row for every snapshot row, whatever its tier:
visibility is the positive structures' job.

```python
from src.training.resident_training.card_inputs import build_card_inputs
from src.training.resident_training.card_rows import card_rows_of

rows = card_rows_of(shelf.card_snapshot(GameId.MTG), holdout)
inputs = build_card_inputs(rows, shelf.card_lookup([GameId.MTG]), variant_spec, model, "fp16")
inputs.features.shape            # torch.Size([n, V, 768])
inputs.slots_mostly_canonical()  # slots where most texts equal the canonical text
```

## Positive structures

Both are CSR over card rows: `offsets [groups + 1]`, `members [m]`. A
**group** is a set of cards that are positives for each other. Groups
smaller than the sampler's k are dropped when the structure is built
(counted in `dropped`), so a step never checks a group's size.

- **Decks (`DeckGroups`) are cliques.** One group per deck; its members
  are the deck's distinct cards visible in the split. Every pair of a
  group's cards is positive.
- **Teacher neighbours (`NeighbourLists`) are stars.** One group per
  anchor card (`anchors[g]`); its members are that anchor's teacher
  neighbours. Only anchor–neighbour pairs are positive, in both
  directions. Neighbour–neighbour pairs in the same group are neither
  positive nor negative: two neighbours of one anchor can be far from
  each other. Anchors are the teacher's confident rows of the split's own
  tier (`anchor_tier(split)`, shared with the object path's neighbour
  dealer); neighbours are limited to cards the split can see, and for a
  KL source to covered cards. Weights are the teacher cosines, floored
  at `NEIGHBOUR_WEIGHT_FLOOR` so weighted draws stay defined.

A run may use both kinds. Each (game, positive kind) pair is a
**source** (`mtg.decks`, `mtg.teacher_neighbours`) with its own diet
weight, sampler and loss; a game's sources share its one X. Each step
draws one source, so a batch holds one game and one kind.

## One training step

1. **Pick groups.** Draw G groups uniformly: decks (`DeckGroups`) or
   anchor cards (`NeighbourLists`).
2. **Pick members.** From each group take k cards: k distinct members of
   a deck, or the anchor plus k − 1 distinct neighbours. The batch is
   exactly B = G × k rows; groups too small for k were dropped when the
   structures were built.
3. **Gather.** Each row draws a variant slot (TRAIN: from
   `variant_weights`; TEST: slot 0), and the rows are gathered as
   `X.features[rows, slots]` → `[B, d]`.
4. **Forward once.** The student head runs once → S `[B, D]`,
   L2-normalised; the logits are `S Sᵀ / τ`, `[B, B]`.
5. **Masks, not extraction.** Each group's k cards sit in a known block
   of the batch, so two boolean `[B, B]` masks say which pairs are
   positive and which are negative; nothing is re-extracted. Positives
   follow the group's shape: a deck is a **clique** (every pair of its
   cards is positive), a teacher neighbour group is a **star** (only
   anchor–neighbour pairs are positive; neighbour–neighbour pairs are
   neither positive nor negative). Self-pairs and two rows of the same
   card are neither.
6. **Loss.** InfoNCE scores each (row, positive) pair against that row's
   negatives and averages; the KL loss instead compares each row's
   student softmax over the batch with the teacher's. Every row is an
   anchor, and every row is a negative for the other groups, so one
   forward pass of B rows yields B anchors with about B negatives each.

Steps 1, 2, 3 (the slot draw) and 5 are `BatchSource.draw`; step 6 is
`BatchSource.loss`. Groups are drawn uniformly with replacement (O(G),
so any structure serves any G; a group drawn twice is two slots whose
cross pairs are negatives, as a card in another group is); members with
one top-k over random keys padded to the largest
group (log-cosine plus Gumbel noise for weighted neighbours). Both run
on the structures' device from the caller's generator, and neither reads
a device value. InfoNCE's math is `info_nce_on_device` in
`src/dojos/contrastive/contrastive_loss.py`, the object path's own core;
each `LossValue.baseline` is the loss of a constant-logit student
(InfoNCE) or a uniform one (KL).

```python
source = GroupSource("mtg.decks", 80.0, tensors, DeckSampler(SamplerSpec(256, 2)), InfoNceLoss(0.07))
batch = source.draw(Split.TRAIN, generator)          # rows, variants, positives, negatives
x = tensors.inputs.features[batch.rows, batch.variants]
value = source.loss(model.card_pipeline.embedding_head(x), batch)
value.loss.backward()
```
