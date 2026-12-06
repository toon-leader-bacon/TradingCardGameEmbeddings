# contrastive

The resident contrastive dojos: cards are pulled toward their positives
and pushed from the rest of their own order. No head and no labels from
a metric file. Each is a `ContrastiveDojo`, a `ResidentDojo` (`../`)
composing a positive source (what belongs together on each split) with
a style (how a draw is laid out and scored). Four kinds exist, all in
the single card style: `decks.single_card` (cards that share a main-box
deck), `self_pairs.single_card` (a card and itself under variant mods),
`teacher_neighbours.single_card` (a card and its teacher neighbours,
under InfoNCE or teacher-KL) and `misfits.single_card` (self pairs over
the cards no other dojo covers). The decks source can thin staples
(`staple_threshold`). The group styles come later
(`plans/resident_contrastive_dojos.md`).

## Files

- `positive_source.py`: `PositiveSource` (Strategy), `BlockDraw` and
  `PositiveLayout`. Every source draws the same shape, a `[G, k]` block
  of one game's card rows on the device, each block row one group and
  one example (`BlockDraw.examples` is G, from the shape), optionally
  with per-row positive `weights` `[G, k]` and teacher `targets`
  `[G, k, D]`. k is fixed when the source is built. Its `layout` says
  which pairs of a block row are positive: `CLIQUE` (every pair) or
  `STAR` (column 0 is the anchor; only anchor-neighbour pairs). A
  source also reports its examples per split, the card rows it covers,
  the shared deck tables it reads, and its own tables' footprint and
  moves.
- `split_tensors.py`: `SplitTensors`, a source's own per-split tables
  (one NamedTuple of tensors per split), pinned on the host for life
  and moved by `DojoPart` (`DojoPart.splits`); `SplitIds`, one int64
  table per split (usable deck ids, anchor card rows) with a uniform
  draw; `drawn_positions`, the uniform with-replacement draw every
  source's examples come from.
- `distinct_draws.py`: the k-distinct draws per block row, on the
  device. `distinct_positions` is uniform over k-subsets (Floyd's
  algorithm, vectorized). `padded_spans` lays CSR spans out as a padded
  `[G, L]` matrix, and `weighted_distinct_columns` draws k distinct real
  columns of it without replacement, in proportion to weights
  (exponential keys `weight / Exp(1)`, top k). Teacher neighbours and
  staple-thinned decks use the latter two.
- `host_spans.py`: the host-side counterparts over CSR spans:
  `span_positions` (every position of a set of spans, flattened) and
  `entry_capped_blocks` (runs of spans of about 16M positions each, so
  per-position temporaries stay bounded). Deck coverage, staple
  frequencies and neighbour lists are built with them.
- `deck_positives.py`: `DeckPositives`, the game's main-box `DeckTable`
  (`../../tensor_tables/`). On split S a deck is usable when it is in
  the table's `split_decks[S]` and shows at least k visible entries; a
  block row is k distinct visible entries of one usable deck. The
  example is the deck, so a VALIDATION deck's TRAIN-tier cards are drawn
  too; a card of a higher tier than S is never visible on S. Its
  coverage is the rows in its usable decks' visible prefixes. The k
  entries are uniform, or, given `keep_weights` (staple subsampling),
  drawn without replacement in proportion to each entry's card's keep
  weight, over the visible prefixes padded to the split's longest
  (`[G, longest]` per step; 292 entries at most in the current deck
  snapshots, MTG).
- `staple_frequencies.py`: `StapleFrequencies` (a `StoredTable`, one
  `.npz` file): each card row's share of the deck table's TRAIN decks
  holding it, counted by `staple_frequencies_of(table, card_snapshot)`
  and stamped by `staple_stamp_of(table, holdout)`. `keep_weights(t)`
  gives `min(1, sqrt(t / share))`, word2vec's frequent-word rule (as the
  object path's `staple_subsampling.py` and the held-out-card metric's
  candidate sampler). The object path rolls each occurrence
  independently, which would make a deck's size a device value. Here
  k stays on the host: staples are drawn less often, but a deck of
  staples alone still yields a block row. One table per deck source
  (TableStore entry `staples.<game>.<box>`). The threshold is applied
  when the source is built, so changing it never recounts.
- `self_pair_positives.py`: `SelfPairPositives`, the cards of each
  split's own tier (`holdout.own_tier`: VALIDATION anchors are cards
  never trained on), less any `excluded` rows (misfits leave out the
  rows other dojos cover); a block row is one anchor k times. It covers
  no rows, so it never empties a misfit dojo.
- `neighbour_tables.py`: `NeighbourTables` (a `StoredTable`, one `.npz`
  file read whole) and `neighbour_tables_of(teachers, card_snapshot,
  holdout, min_neighbours, covered_only)`. On split S the anchors are
  the confident rows of S's own teacher view whose card tier is S's own,
  and an anchor's neighbours are its teacher neighbours of a tier S can
  see, kept in the teacher's order; anchors left with fewer than k - 1
  are dropped. Weights are the teacher cosines, floored at 1e-6. With
  `covered_only` (teacher-KL) anchors and neighbours must have a
  non-zero teacher vector and `targets` holds each card row's vector. A
  split without a view (TEST is optional in `TeacherViews`) has no
  anchor. The teacher's rows become card rows through `CardRowIndex`;
  a teacher of another game or card snapshot, or one naming a card the
  snapshot lacks, is refused. `neighbour_stamp_of` stamps the tables
  with each view's teacher stamp and neighbour rule, the card snapshot's
  stamp, the holdout and the build settings.
- `teacher_neighbour_positives.py`: `TeacherNeighbourPositives`, a
  `STAR` source. A block row is an anchor and k - 1 distinct neighbours
  of it; with `weighted_draw` neighbours are drawn in proportion to the
  cosines, with `weighted_positives` the anchor-neighbour pairs weigh
  the neighbour's cosine, and with teacher-KL tables each row carries
  its teacher vector. It covers anchors and neighbours.
- `contrastive_style.py`: `ContrastiveStyle` (Strategy): `groups_for
  (budget, k)`, `order_of(draw, budget, chain)` and `loss(embeddings,
  order, temperature)`, one object so a style's loss reads exactly what
  its layout built.
- `single_card_style.py`: `SingleCardStyle(chunks, layout, objective)`,
  every card its own unit. For rows i != j: a positive pair of one block
  row under the layout is positive, weighted by the product of the two
  rows' draw weights; the other pairs of a block row (a star's
  neighbour-neighbour pairs) and same-card pairs are ignored; the rest
  are negative. The diagonal and every pair with a padding row are
  ignored. A deck drawn twice gives negative cross pairs except
  same-card ones; a self-pair block row's copies are positives.
- `pair_objectives.py`: `PairObjective` (Strategy), what the style
  scores a laid-out order with. `InfoNceObjective`: task data
  `PairMasks(positives, ignored)`, the InfoNCE core
  (`../../loss/info_nce.py`) with its constant-logit baseline.
  `TeacherKlObjective`: task data `KlTask(targets, compared)`, each row
  compared with every other present row of another card, scored by the
  teacher-KL core (`../../loss/teacher_kl.py`) against a uniform
  student's baseline.
- `contrastive_dojo.py`: `ContrastiveDojo(name, holdout, source, style,
  chains, temperature)`. A TRAIN order holds G = `budget // k` block
  rows, padded with absent rows to the budget; a dojo with no TRAIN
  example refuses to train. Scoring uses the same sampling (with
  replacement) from the trainer's fixed draws: full orders until
  `max_examples` examples, the last one shorter; every argument is
  checked before the first order. The style must lay out the source's
  game.
- `contrastive_specs.py`: `ContrastiveDojoSpec(name, game, augmentation,
  head_reset, positives, temperature=0.07, per_group=2)`, built against
  `DojoBuildContext`; it is derived when its positives are. It refuses k < 2 (a group of one card has no
  positive pair), a temperature that is not positive and finite, and any
  head reset but `never`. `positives` is a `PositiveSourceSpec`:
  `DeckPositivesSpec(staple_threshold)` (no task chain; asks the
  context's `DeckTables` for the game's main box and, with a threshold,
  the `TableStore` for its staple frequencies),
  `SelfPairPositivesSpec(variants)` (the named `chunk_mods` chain is
  the task chain, on every split; refused when no mod in it draws
  randomly, since identical copies teach nothing),
  `TeacherNeighbourPositivesSpec(teacher, loss, weighted_draw,
  weighted_positives)` (no task chain; asks the context's
  `TeacherShelf` for the named teacher's views and keeps its tables in
  the `TableStore` entry `neighbours.<teacher>.<game>.k<k>[.covered]`;
  `loss` is `NeighbourLoss.INFO_NCE` or `KL`, and `weighted_positives`
  with `KL` is refused) or `MisfitPositivesSpec(variants)` (derived:
  self pairs over the own-tier rows outside the context's
  `covered_rows`; the same variants rule as self pairs).

The config entries (`../../../training/config_parsing/contrastive_dojo_parsing.py`,
registered in `../../../training/resident/dojo_catalog.py`):

```yaml
dojos:
  - name: decks.mtg
    kind: decks.single_card
    game: mtg
    temperature: 0.0175     # optional, default 0.07
    per_group: 2            # optional, default 2 (k)
    staple_threshold: 0.001 # optional: staple subsampling's t (none: uniform)
  - name: self_pairs.mtg
    kind: self_pairs.single_card
    game: mtg
    variants: jittered      # a chunk_mods chain
  - name: teacher.mtg
    kind: teacher_neighbours.single_card
    game: mtg
    teacher: ppmi           # a teachers: entry that builds mtg
    loss: info_nce          # optional: info_nce (default) | kl
    weighted_draw: false    # optional
    weighted_positives: false   # optional; info_nce only
  - name: misfits.mtg
    kind: misfits.single_card
    game: mtg
    variants: jittered
```

## How it works

Sizes are host decisions: G and k are host ints, padding is `budget -
G k`, and example counts come from host arrays. Which rows fill the
positions is drawn on the device from `StepDraws.device`: G decks (or
anchors) uniformly with replacement, then, for decks, k distinct
positions in each deck's visible prefix by Floyd's algorithm run for
every deck at once (k steps, one uniform draw per deck each: at step i,
with j = count - k + i, draw t in [0, j] and take j if t is already
chosen). A step reads no device value on the host.

The masks' layout depends only on (G, k, budget): each row's block row
and slot (-1 for padding) are cached per shape as `[n]` vectors, and the
`[n, n]` masks are built from them and the draw at each order.

A teacher neighbour draw picks G anchors uniformly with replacement,
then each anchor's k - 1 neighbours without replacement by exponential
keys: over the anchor's list padded to the split's longest list (a host
int fixed at build), the k - 1 largest `weight / E`, E ~ Exp(1) (weight
1 for a uniform draw), padding below every real key.

Misfits are derived dojos: assembly builds them after the others, with
`covered_rows` the union of what the others' task data covers (decks:
their usable decks' visible entries; teacher neighbours: anchors and
neighbours; self pairs and misfits: nothing).
