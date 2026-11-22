# resident_training

Status: built, awaiting its GPU acceptance runs (equivalence with the
offline prototype and the throughput target, in
`plans/resident_training.md`).

`ResidentTrainer` trains the single-card embedding head on tensors that
already sit on the device. Before step 1, each game's cards are turned
into V text variants and encoded once into X `[n, V, d]` (pooled frozen
features). The positive structures (real decks and/or teacher neighbours)
and, for the KL loss, the teacher target vectors are stored as index and
value tensors. A step is then integer sampling, one gather, the head's
forward pass, a loss and an optimizer step: no per-card Python objects,
no text and no feature-cache lookups. Its output is an encoder
checkpoint in the object trainer's format, plus `model_spec.yaml`.

```bash
PYTHONPATH=. python scripts/run_resident_training.py configs/resident/x.yaml
PYTHONPATH=. python scripts/run_resident_training.py configs/resident/x.yaml --check
```

## Files

- [resident_config.py](resident_config.py): the YAML -> `ResidentRunConfig`
  (`parse_resident_config`), every bad combination refused before
  anything loads; `log_train_teacher_deck_splits`, the warning for a
  TRAIN teacher that counts TEST decks. See "The config" below.
- [assembly.py](assembly.py): a config -> the trainer's `BatchSource`s,
  in stages that fail cheaply first (see "A run" below), matching only on
  a kind's stage, never on a kind; `structure_counts` is `--check`'s
  report.
- [positive_kinds/](positive_kinds/): one module per positive kind (see
  "Positive kinds" below): [positive_kind.py](positive_kinds/positive_kind.py)
  is the contract (`DataKind`, `DerivedKind`, `SourceSpec`, the parse and
  build contexts, `SourceStructures`, `GameCoverage`/`coverage_of`,
  `group_source_on`); [registry.py](positive_kinds/registry.py) maps a
  config name to its parser (`KIND_PARSERS`, `kind_parser_of`);
  [decks.py](positive_kinds/decks.py),
  [teacher_neighbours.py](positive_kinds/teacher_neighbours.py) and
  [self_pairs.py](positive_kinds/self_pairs.py) (`self_pairs` and
  `misfits`) are the kinds.
- [resident_trainer.py](resident_trainer.py): `ResidentTrainer`, the
  outer loop over the sources (diet, AdamW, schedule, TEST scoring);
  `diet_choices`, a round's per-step source draws.
- [round_records.py](round_records.py): `SourceLoss`, `RoundRecord`, and
  `RoundRecorder`, which writes the CSVs and checkpoints (`scores.csv`
  and `best/` for a scored run).
- [scoring_spec.py](scoring_spec.py): `ScoringSpec` and
  `parse_scoring_spec`, the optional `evaluation:` block (see "Per-round
  scoring" below).
- [game_scoring.py](game_scoring.py): one game -> what
  `evaluation/device_scoring` scores it on (`scoring_set_of`,
  `row_space_key_of`, `label_column_of`, `LabelSource`) and its
  embeddings (`canonical_embeddings`); shared with the offline driver.
- [round_scorer.py](round_scorer.py): `RoundScorer` and `RoundScores`,
  every trained game scored after a round.
- [step_timing.py](step_timing.py): `StepTimer` and `TimingWindow`,
  where a step's time goes (see "Timing" below); `timing.csv`.
- [card_rows.py](card_rows.py): `CardRows`, one game's row space: its
  `CardSnapshot` row order, the snapshot stamp, the run's holdout, the
  sentinel row and two read-only masks per split: `visible` (the row's
  card tier is visible in that split's view) and `anchored` (the row's
  tier is the split's own, `anchor_tier(split)`, which a split's groups
  start from); never the sentinel.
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
- [positive_groups.py](positive_groups.py): the `PositiveStructures`
  protocol (one split's groups, as everything downstream reads them; no
  group holds a card twice) and `SizedGroups` (plus
  `min_cards_per_group`); `CsrRows` (CSR over card rows, its group count
  and sizes read once as plain ints), `DeckGroups` and `NeighbourLists`
  (one split each, with `dropped` and `min_cards_per_group`),
  `SingleCardGroups` (one card per group, for the self-pair kinds), and
  their builders `build_deck_groups`, `build_neighbour_lists` and
  `build_single_card_groups`. Builds run on
  the CPU; `moved_to(device)` copies once.
- [target_table.py](target_table.py): `TargetTable`, one split's teacher
  vectors in card rows (unit where covered, zero elsewhere), for the KL
  loss; `build_target_table`.
- [game_tensors.py](game_tensors.py): `SplitPositives` (a source's TRAIN
  and TEST structures, neither empty) and `GameTensors` (the game's X
  plus those), each checking once that its parts share a row space and
  a device.
- [sampling.py](sampling.py): `SamplerSpec` (G, k; B = G × k),
  `TrainingBatch`, the `Sampler` protocol (`draw`, `require_fits`), and
  the three samplers, `DeckSampler`, `NeighbourSampler` and
  `SelfPairSampler`, which share one `draw` (a Template Method: group
  rows, variant slots and positive pairs are its steps); decks and stars
  share one fit check (`require_groups_hold_k`), self pairs check the
  variant slots (`require_self_pair_slots`).
- [losses.py](losses.py): `LossValue` (loss and baseline, device
  scalars), the `BatchLoss` protocol, `InfoNceLoss` and `TeacherKlLoss`.
- [batch_source.py](batch_source.py): `BatchSource`, all the trainer
  sees of a source, and `GroupSource[P]`, which pairs one game's tensors
  with a sampler and a loss and refuses a pairing that does not fit (the
  sampler's `require_fits`, a loss bound to another game's rows or
  device).

## The config

`scripts/run_resident_training.py` reads one YAML (with `--set
dotted.key=value` overrides). The `model:`, `holdout:` and `teacher:`
blocks use the object trainer's parsers; the schedule uses
`LearningRateSchedule`'s names.

```yaml
run_directory: data/runs/<experiment>/<run>   # must not exist yet
device: cuda
seed: 0
precision: fp16                # how X is encoded and cached; the step runs fp32
holdout: {...}                 # held_out_games: [gwent] or {test: [gundam], validation: [gwent]}
model: {...}                   # mean pooling, no group attention, no trainable text layers
teacher: {...}                 # only with a teacher_neighbours source
games: {mtg: {deck_box_path: data/final/decks/mtg.db}}   # optional; also a scored held-out game's
sources:                       # the diet; each named <game>.<kind>
  - {game: mtg, positives: teacher_neighbours, weight: 80}
  - {game: mtg, positives: decks, weight: 80}
  - {game: dominion, positives: decks, weight: 4}
  - {game: dominion, positives: misfits, weight: 1}   # or self_pairs; need V >= k
positives:                     # optional per-kind settings, shared by the kind's sources
  teacher_neighbours: {loss: info_nce, weighted_neighbours: false}   # or loss: teacher_kl
  misfits: {}                  # self_pairs and misfits have no settings
inputs: {recipes: [...]}       # optional; see variants/README.md; absent = V 1, canonical
sampler: {groups_per_batch: 256, cards_per_group: 2}
loss: {temperature: 0.07}
optimizer: {head_lr: 3.0e-4, weight_decay: 0.01, max_grad_norm: null}
schedule: {steps_per_round: 10000, max_rounds: 8, warmup_steps: 2000,
           decay: cosine, min_lr_fraction: 0.1}
test: {batches_per_source: 8}
recording: {log_every: 500, keep_round_encoders: true}
```

`positives:` keys and `sources:` kinds are names in the kind registry.
Each written `positives:` kind is parsed first, by its own parser; then
each source's game and kind are read, every kind a source names but
nobody wrote is parsed from its defaults, and each source is built with
its kind.

Besides malformed values and unknown keys, the parser refuses: a
negative seed; an empty diet, an unknown kind, a duplicate (game, kind),
a negative or all-zero weight, a held-out game; a self-pair kind when
`inputs:` has fewer than k slots with weight > 0; a `games:` or
`positives:` entry no source uses, or a `teacher:` block no source's
kind reads; a teacher-neighbour source without a teacher, or for a game
the teacher lacks; a held-out teacher game;
teacher views keeping cards their split cannot see; and a model the
head-only trainer cannot train. A TRAIN teacher view whose
`deck_splits` include TEST or VALIDATION is allowed, with a loud
warning (also under `--check`): those decks' co-occurrence then shapes
TRAIN targets.

## A run

The script follows this order, so the cheap failures come first:

1. Parse the config; check the device, that the run directory is new
   (not under `--check`), and that the whitening stats fit the run.
2. Build the model (`build_model(spec, seed)`) and move it to the
   device whole; the frozen stages stay there, unused while training.
3. `assemble_structures`: each game's `CardRows`, then each source's
   TRAIN and TEST structures on the CPU at the sampler's k, built by its
   kind: every `DataKind` source in config order, then every
   `DerivedKind` source with its game's coverage. A teacher source loads
   its teachers and checks them first; a `teacher_kl` source builds
   covered-only lists and target tables, and `NeighbourStructures`
   refuses any other pairing. The result keeps config order.
4. Log `structure_counts`: kept, dropped and largest group per source
   and split. Nothing has been encoded yet, so a sweep over k is cheap.
5. With an `evaluation:` block, `assemble_scoring_sets`: each trained
   game's TEST scoring set on the CPU, logged (decks, members, labelled
   rows).
6. `assemble_inputs`: refuse an empty split (named by source), then
   build X once per game (logging its `VariantTally`); `sources_on`: one
   `GroupSource` per source on X's device, built by its structures
   (`batch_source_on`). A game's sources share one `CardInputs`
   (`assemble_sources` is the two together). `round_scorer_of` moves the
   scoring sets beside X and builds the `RoundScorer` (None without an
   `evaluation:` block).
7. Construct `ResidentTrainer`, which only validates (a scorer must be
   built for the config's `evaluation:` block, and only then). `--check`
   stops here, having written nothing.
8. Create the run directory: the whitening stats copy and
   `resident_config.yaml` (the config as run, its `model:` block
   pointing at the copy), then `train()`.

**The outer loop.** Only the embedding head trains: fused AdamW over its
parameters at `head_lr` times the schedule's multiplier, whose horizon
is `steps_per_round × max_rounds`. Each round draws every step's source
up front on the CPU (`diet_choices`, seeded per round), so choosing a
source reads nothing from the device. A step is three calls on the
source (`draw`, `features_of`, `loss`) around the head's forward pass,
then backward, an optional `max_grad_norm` clip and the optimizer step.
The step runs in fp32: X is fp16 and is cast up at the head's input, so
no loss scaler (whose `step()` would read the device every step) is
needed. Per-source loss and baseline sums stay on the device and are
read only every `log_every` steps and at the round's end.

After each round the trainer scores every source on
`test.batches_per_source` TEST batches, drawn from the same seed every
round, and `RoundRecorder` writes:

```
<run_directory>/
    resident_config.yaml  the config as run
    whitening_stats.pt    the stats copy (token whitening only)
    rounds.csv            one row per (round, source): phase "resident",
                          dojo "resident.<source>", the TEST loss and
                          loss / baseline (the object trainer's format)
    round_totals.csv      one row per round: steps, seconds, learning rate,
                          normalized train loss, clipped steps
    samples.csv           VRAM and feature cache every 10 s
    timing.csv            one row per log window: cards/s, steps/min; wall,
                          host (per phase) and GPU stream ms per step;
                          device backlog (see "Timing")
    latest/               the last round's encoder.pt, model_spec.yaml,
                          holdout.json and manifest.json (the RoundRecord,
                          train and TEST loss per source)
    round<NNNN>/          the same per round, with keep_round_encoders
    scores.csv            scored runs: one row per (round, game, scalar);
                          game "mean" for the macro means over games
    best/                 scored runs: the checkpoint of the round with the
                          highest selection value so far, its manifest.json
                          holding that round's scores
    run.log
```

`load_checkpoint_model(run_directory / "latest", device, precision)`
rebuilds the trained model from a checkpoint alone (`best/` too).

## Per-round scoring

An optional `evaluation:` block scores every trained game, and every
TEST-tier held-out game, after each round, on TEST only (VALIDATION and
VALIDATION-tier games never enter the trainer;
`scripts/score_encoders.py --final` scores them offline), and keeps the
best round's checkpoint in `best/`:

```yaml
evaluation:
  decks_per_game: 512        # TEST decks per game, seeded (min_cards 4)
  seed: 0
  labels:                    # optional: metric parquets of a scored game
    - {game: hearthstone, grouping: class, parquets: [...]}
  selection: mean.deck_auc.heldout_anchor
```

Per trained game, `scoring_set_of(rows, shelf, Split.TEST, ...)` builds
an `evaluation/device_scoring` `GameScoringSet`:

- decks: up to `decks_per_game` TEST decks (`sample_scoring_decks`, in
  `deck_ordering_key` order), each keeping its TEST-visible members;
- negatives: every TEST-visible row; `train_tier`: TRAIN-tier rows;
  `played`: rows in some TRAIN deck (`deck_member_mask`);
- population (labels, effective rank, mean cosine): TEST-tier cards,
  which no training example holds (cold start);
- labels: each `labels:` source's parquets coded over the rows.

The deck snapshot and split index are checked against the rows first
(`require_deck_snapshot_of`, the check `build_deck_groups` makes). After
the round's TEST losses, `RoundScorer.score(head)` embeds each game's
TEST-slot text (`canonical_embeddings`: X's slot 0 through the head, in
eval mode, restored after), scores it (`score_game`; one host read per
game) and takes the macro means. The scalars are `evaluation/
device_scoring`'s (`deck_auc.<all | heldout_anchor | train_tier |
played>`, `label.<grouping>.<nearest_centroid | majority>`,
`effective_rank`, `mean_cosine`). `selection` is `mean.<scalar>` or
`<game>.<scalar>`, refused at parse time unless the scalar is selectable
(higher is better and depends on the embeddings: deck AUC, nearest
centroid, effective rank); `best/` is replaced only when a round beats
every earlier one (the recorder holds the best value; runs never
resume).

**TEST-tier held-out games.** With `held_out_games: {test: [gundam]}`
every Gundam card is TEST-tier and every Gundam deck a TEST deck, so no
source, teacher or whitening fit may use it, and the scoring scores it
every round. `ScoringSpec.scored_held_out_deck_boxes` lists those games
with their deck boxes (a `games:` entry's, else the default; such an
entry is refused without an `evaluation:` block), derived from the
holdout at parse time; `ResidentRunConfig` refuses a scoring spec whose
games differ from the holdout's TEST tier. Assembly keeps their rows
apart (`AssembledStructures.scored_held_out_rows`: no kind or coverage
sees them), builds their X with the run's `inputs:` recipes and their
TEST scoring sets beside the trained games'. Their scalars appear in
`scores.csv` under their game and stay out of `mean.*` (the macro means
are over the trained games). Every card is cold start, so
`deck_auc.heldout_anchor` equals `deck_auc.all`; `train_tier` and
`played` are always empty, so `<game>.deck_auc.train_tier` and
`<game>.deck_auc.played` are refused as its selection.

## Timing

Every `log_every` steps and at each round's end, the trainer closes a
timing window, logs it and writes a `timing.csv` row; each round also
logs a summary of its windows. Nothing reads the device inside a step
(a CUDA test runs the trainer's steps under
`torch.cuda.set_sync_debug_mode("error")`):

- **wall ms/step**, cards/s, steps/min: a window runs from its first
  step's start until the device has finished its last step, so queued
  work is charged to the window that issued it, and TEST scoring,
  checkpoints and logging between windows are charged to none.
- **host ms/step**, per phase (draw; X gather, head and loss; backward;
  optimizer): `perf_counter` around the step's calls. Mostly launch and
  Python overhead, but it also absorbs blocking inside those calls (a
  full launch queue, allocator growth). The trainer's bookkeeping
  between steps is not in any phase.
- **GPU stream ms/step**: two CUDA events per step (start, end) from a
  ring allocated once, read when the window closes. An upper bound on
  device busy time: a device waiting on the host inside a step counts.
- **backlog ms**: how long the window's close waited for the device.
  Near 0 means the device kept up and the loop is host-bound (fewer,
  larger kernels would help: `torch.compile`, CUDA graphs); a few
  steps' worth or more means the device is behind (device-bound).

The first window holds one-off warm-up. Assembly also logs each
source's structure build time and each game's X build (cards x
variants, texts per second).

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

Decks and teacher neighbours are CSR over card rows: `offsets [groups +
1]`, `members [m]` (the self-pair kinds' single-card groups are a plain
list of cards; see "Self pairs and misfits"). A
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

A run may mix kinds (the self-pair kinds below too). Each (game,
positive kind) pair is a
**source** (`mtg.decks`, `mtg.teacher_neighbours`) with its own diet
weight, sampler and loss; a game's sources share its one X. Each step
draws one source, so a batch holds one game and one kind.

No group holds a card twice (a star's anchor counted). A deck is a
multiset, but its group is the deck's distinct cards: the deck snapshot
stores one entry per card with its count, the counts are dropped, and
`build_deck_groups` refuses a snapshot listing a card twice in a deck.
`NeighbourLists` refuses an anchor among its own neighbours, or a
neighbour listed twice, when constructed.

## Positive kinds

A **kind** is one module under `positive_kinds/`. Its parsed settings
object is also its plug-in: it parses its own `positives:` section,
builds its structures (`structures_for`), and its structures build the
trainer's source (`batch_source_on`, through the shared
`group_source_on`) with the kind's sampler and loss. Config and
assembly loop over kinds through the registry and match only on the two
stages:

- **`DataKind`** (decks, teacher neighbours) builds from external data.
  Its structures say which rows they can put in a batch
  (`covered_rows`).
- **`DerivedKind`** (self pairs, misfits) is built after every
  `DataKind` source, given its game's `GameCoverage`: per split, the
  union of that game's DATA structures' covered rows. Derived structures
  never count toward coverage.

Each kind also says which teacher it reads (`teacher`, None except for
teacher neighbours) and refuses a game it cannot train
(`require_game`). Adding a kind is one module plus one `KIND_PARSERS`
line, with a new structure and sampler only when its group shape is
new.

### Self pairs and misfits

`self_pairs.py` registers one kind, `SelfPairPositives(selection)`, under
two names:

- **`self_pairs`**: every card of the split's own tier
  (`rows.anchored[split]`: TRAIN-tier cards for TRAIN, TEST-tier for
  TEST; VALIDATION cards never) is a group of one card.
- **`misfits`**: the same, less the game's coverage: the tier's cards
  that none of the run's DATA sources for the game can put in a batch.
  Those are the cards that otherwise never train and clump.

The sampler (`SelfPairSampler`) repeats each drawn card k times under k
distinct variant slots of X, drawn without replacement in proportion to
the slot weights (Gumbel top-k; zero-weight slots never). On TEST the
first copy is on `TEST_SLOT` and the others on other slots. The copies
are each other's positives (a clique of copies); every other card in the
batch is a negative, deck-mates and teacher neighbours included: instance
discrimination, so a card with no play data sits where its text puts it.
Batches of a self-pair source hold only its cards. Both kinds use
InfoNCE, have no settings, need no teacher, and are refused at parse
time unless `inputs:` has at least k slots with weight > 0. A split with
no selected card is refused by `SplitPositives`, named by the source.

```python
from src.training.resident_training.positive_kinds.registry import kind_parser_of

kind = kind_parser_of("decks", "config.positives")(section, parse_context)
item = kind.structures_for(source, rows, build_context)   # DataKind
source = item.batch_source_on(inputs, build_context)      # a GroupSource
```

## One training step

1. **Pick groups.** Draw G groups uniformly: decks (`DeckGroups`) or
   anchor cards (`NeighbourLists`).
2. **Pick members.** From each group take k cards: k distinct members of
   a deck, or the anchor plus k − 1 distinct neighbours. The batch is
   exactly B = G × k rows; groups too small for k were dropped when the
   structures were built.
3. **Gather.** Each row draws a variant slot (decks and stars: TRAIN
   from `variant_weights`, TEST slot 0; self pairs: distinct within a
   group, see above), and the rows are gathered as
   `X.features[rows, slots]` → `[B, d]`.
4. **Forward once.** The student head runs once → S `[B, D]`,
   L2-normalised; the logits are `S Sᵀ / τ`, `[B, B]`.
5. **Masks, not extraction.** Each group's k cards sit in a known block
   of the batch, so two boolean `[B, B]` masks say which pairs are
   positive and which are negative; nothing is re-extracted. Positives
   follow the group's shape: a deck is a **clique** (every pair of its
   cards is positive), a teacher neighbour group is a **star** (only
   anchor–neighbour pairs are positive; neighbour–neighbour pairs are
   neither positive nor negative). Diagonal pairs are neither, and two
   rows of the same card in different groups are neither. The layout
   part of both masks depends only on the shape, B, k and the device, so
   it is built once (diagonal already off the positives) and reused; a
   draw copies the positive layout and removes the same-card pairs from
   the negative one.
6. **Loss.** InfoNCE scores each (row, positive) pair against that row's
   negatives and averages; the KL loss instead compares each row's
   student softmax over the batch with the teacher's. Every row is an
   anchor, and every row is a negative for the other groups, so one
   forward pass of B rows yields B anchors with about B negatives each.

Steps 1, 2, 3's slot draw and 5 are `BatchSource.draw`; 3's gather is
`BatchSource.features_of`; step 6 is `BatchSource.loss`. Groups are drawn uniformly with replacement (O(G),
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
x = source.features_of(batch).float()                # [B, d], cast up for the fp32 head
value = source.loss(model.card_pipeline.embedding_head(x), batch)
value.loss.backward()
```
