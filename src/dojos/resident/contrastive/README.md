# contrastive

The resident contrastive dojos: cards are pulled toward their positives
and pushed from the rest of their own order. No head and no labels from
a metric file. Each is a `ContrastiveDojo`, a `ResidentDojo` (`../`)
composing a positive source (what belongs together on each split) with
a style (how a draw is laid out and scored). Kinds are
`<source>.<style>`. In the single card style: `decks.single_card`
(cards that share a main-box deck), `self_pairs.single_card` (a card
and itself under variant mods), `teacher_neighbours.single_card` (a
card and its teacher neighbours, under InfoNCE or teacher-KL) and
`misfits.single_card` (self pairs over the cards no other dojo
covers). The group styles take decks only, with slices of a deck
attending together: `decks.missing_card`, `decks.odd_one_out`,
`decks.cross_slice`, `decks.slice_match` and `decks.card_in_contexts`.
The decks source can thin staples (`staple_threshold`).

| Style | Groups (attend together) | Compared unit | Loss | per_group k |
|---|---|---|---|---|
| single card | each card alone | each card | InfoNCE or teacher-KL | >= 2 |
| missing card | a slice of k - 1; the missing card alone | slice mean vs lone card | InfoNCE, both directions | >= 2 |
| odd one out | k cards + an intruder | each card's fit to the rest | cross-entropy of the intruder | >= 2 |
| cross-slice | two disjoint slices of k / 2 | each card | InfoNCE, the other slice positive | even |
| slice match | as cross-slice | slice mean | InfoNCE, the other slice positive | even |
| card in contexts | one anchor + (k - 1) / 2 others, twice | the anchor's output | InfoNCE, its other output positive | odd, >= 3 |

With `NoContext` a group is a set of single cards and a slice mean a
mean of single-card embeddings; with `GroupAttention` the group styles
are the contextual tasks they were designed as. Card in contexts leans
toward evaluation: attention that ignores context wins it outright.

## Files

- `positive_source.py`: `PositiveSource` (Strategy), `HostBlock` and
  `PositiveLayout`. A source's examples are block rows of one game's
  card rows, k per row (k fixed when the source is built), each block row
  one group and one example. Its `layout` says which pairs of a block row
  are positive: `CLIQUE` (every pair) or `STAR` (column 0 is the anchor;
  only anchor-neighbour pairs). A source reports its examples per split,
  the card rows it covers, the shared deck tables it reads, and its own
  tables' footprint and moves. `host_positives()` gives its
  `HostPositives` (game, layout, k, `block_of(split, example_ids,
  generator)` -> `HostBlock(rows [n, k], weights, membership_ids)`, numpy
  only and picklable: one block row per example id asked, in the source's
  own numbering; `host_targets(split)`, the teacher vectors per card row
  on the host, or None), `resident_ids(split)` the resident slice's example ids
  (None when whole) and `device_targets(split)` the teacher vectors per
  card row on the device (None without), gathered there by card row.
  `ExampleMembership` is an optional capability: a source whose
  `host_membership()` answers `HostMembership.holds(membership_ids,
  rows)` (does example g hold card row r in any entry). `DeckPositives`
  is one (its membership ids are deck ids), which odd one out needs.
- `../split_tensors.py` (shared with the metric dojos): `SplitTensors`
  and `SplitIds`, the sources' per-split tables. Each
  source's tables slice by split (`move_to(..., slices)`): decks slice
  their usable deck ids (positions in that list; the shared `DeckTable`
  stays whole; the per-card keep weights never leave the host, where the
  draw reads them), self pairs and misfits
  their anchor rows, teacher neighbours a set of anchors with their
  lists (`NeighbourSlicer`: offsets rebuilt, per-card targets whole).
- `host_draws.py`: the host draws per block row, from a numpy Generator:
  `distinct_positions` (uniform over k-subsets, Floyd's algorithm,
  vectorized), `row_shuffles` (a uniformly random permutation of every
  row's columns; `shuffled_rows` applies one: the group styles'
  shuffles), `padded_spans` (CSR spans laid out as a padded `[n, L]`
  matrix) and `weighted_distinct_columns` (k distinct real columns
  without replacement, in proportion to weights: exponential keys
  `weight / Exp(1)`, the k largest by `argpartition`, so a row's columns
  come in no particular order). Teacher neighbours and staple-thinned
  decks use the latter two.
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
  weight, over the visible prefixes padded to the split's longest (292
  entries at most in the current deck snapshots, MTG).
  `HostDeckPositives` is its host half over the deck
  table's host arrays (an example id is a position in the split's usable
  decks; `membership_ids` are the deck ids). `HostDeckMembership` tests
  membership on the host by a vectorized binary search of each deck's
  card rows, sorted once (one sort, on the first `host_membership()`
  request), so its cost never grows with the longest deck.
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
  no rows, so it never empties a misfit dojo. `HostSelfPairs`, its host
  half, repeats each named anchor k times.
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
  `HostTeacherNeighbours`, its host half over views of the lists' pinned
  copies, draws the stars (a uniform draw by Floyd over each list, a
  weighted one by exponential keys over the lists padded to the
  split's longest).
- `contrastive_style.py`: `ContrastiveStyle` (Strategy), one object so
  a style's loss reads exactly what its layout built: `host_layout(k)`
  gives a `HostLayout` (numpy, picklable: `rows_per_example` R, per
  example `group_sizes`, and `laid_out(block, example_ids, generator)`
  -> `ContrastivePassPart`; group styles shuffle slots and draw intruders
  with the generator), and `device_task(order, max_cards, targets, copier)` /
  `task_loss(embeddings, task, temperature)` score it on the device.
  `ContrastivePassPart(example_ids, rows [n, R], weights, intruders)` is
  the host task data, example after example as the bay holds it (the
  name predates the step planner); `intruders` is odd one out's
  `IntruderPlaces(places, valid)`. Its lesson half, `lesson_plan(k,
  targets)` (targets: the source's host half), gives a `LessonPlan`
  (`head_shape()`, `unit_reads`: one example's units as
  `UnitRead(deck, place)`, a card by its row among the R or a deck by
  its group; `answers_of(draft)` -> `LessonAnswers(answers, weights)`).
  The single card style asks its objective; the pooled styles their
  `UnitLayout.lesson_plan(k, game)`.
- `contrastive_graders.py`: the step program's contrastive graders
  over a headless `HeadBank` (each dojo's `temperature`, from
  `ContrastiveDojo.bank_constants()`; `HeadBank.of_constants`).
  `pair_units` flattens a block's reads into `PairUnits` (vectors, lesson,
  column, presence, card id, head, scope, each read's answer); a
  `PairRule` gives the style's positives, ignored pairs and read weights
  (`CardPairs(layout)` for single card, `PartPairs(part_width, keyed)`
  for cross slice, slice match and card in contexts, `MissingCardPairs`).
  `InfoNceGrader(rule)` builds one masked matrix (units compared only
  within one scope id; padding and unused reads in none), takes each
  anchor's `info_nce_terms` at its dojo's temperature and the
  constant-logit term of the same masks, and averages per dojo over its
  anchors. `TeacherKlGrader` compares each card with every other card of
  its scope (`teacher_kl_terms`); `OddOneOutGrader` grades each lesson's
  used reads alone (baseline the log of their count, weighted by
  validity). Equal to the styles' `task_loss` (value, baseline,
  gradient) on one-dojo steps of every kind
  (`tests/training/resident/test_contrastive_graders.py`).
- `contrastive_lessons.py`: the step program's lessons
  (`ContrastiveLessonWriter(plan, layout, scope_id)`, a `LessonWriter`):
  one lesson per kept example, its units' reads (example g's cards at
  the add's first card + g R, its groups as decks from the add's first
  deck + g G), the plan's answers and weights, and the dojo's scope id
  where the head shape is scoped (`ScopeNumbering`'s id of its
  `ScopeKey`, `../lesson_scopes.py`; `STEP_SCOPE` = 0). The plans, all
  headless (no parameters; k is in the answer shape, so dojos of other
  k are other shapes; temperature is not in the shape):
  - `SingleCardLessons` (InfoNCE): k card reads; each read's positive
    weight (the draw's, 1 without), the reduction `SingleCardStyle` and
    the positives layout (clique, star) as a setting.
  - `TeacherKlLessons`: k card reads; each read's teacher vector
    `[k, D_t]` (refused for a source without them).
  - `PooledLessons` (missing card: the slice's deck and the missing
    card; cross slice: the k cards; card in contexts: the anchor in each
    context): ones as read weights (the pooled styles ignore draw
    weights).
  - `SliceMatchLessons`: the two slices' decks; each slice's
    `multiset_keys` (an order-free 64-bit sum of mixed card codes,
    `game_index_of` << 32 | row, so the same cards share a key).
  - `OddOneOutLessons`: the k + 1 cards in group order; the intruder's
    place, weight 1 for a clean intruder, else 0; unscoped.
  A grader derives the rest from the step: the positive pairs inside a
  lesson (from the reduction and settings), card identity from the
  batch's `card_ids` (-1 is no one card), a missing card's key from its
  card read, a pair's weight as the product of its reads' weights.
- `single_card_style.py`: `SingleCardStyle(chunks, layout, objective)`,
  every card its own unit. For rows i != j: a positive pair of one block
  row under the layout is positive, weighted by the product of the two
  rows' draw weights; the other pairs of a block row (a star's
  neighbour-neighbour pairs) and same-card pairs are ignored; the rest
  are negative. The diagonal and every pair with a padding row are
  ignored. A deck drawn twice gives negative cross pairs except
  same-card ones; a self-pair block row's copies are positives.
  `PlainHostLayout(k)` keeps the block rows as drawn (R = k, each card
  its own group); `device_task` gathers teacher targets by card row and
  builds the masks over the bay (their layout cached per shape).
- `pooled_units_style.py`: `PooledUnitsStyle(chunks, layout)`, the
  four pooled group styles. A `UnitLayout` (Strategy) arranges each
  example's k shuffled entries as its R rows, group after group, and
  builds a `UnitTask(members, weights, masks)` over them: each
  unit a weighted sum of some rows' contextual embeddings
  (`pooled_units`), with `PairMasks` over the units. The loss is the
  InfoNCE core over the units, and its baseline is the constant-logit
  loss of the same masks. Padding rows are in no unit. A layout gives
  `example_columns(k)` (which shuffled column fills each of an
  example's R places; the anchor's twice), `example_groups(k)` and
  `units_of(arranged)` over the `[n, R]` arranged rows (on the device);
  the host layout (`PooledHostLayout`) shuffles, then arranges.
- `group_layouts.py`: the layouts. Every one shuffles each block row
  first (the draw's slot order is not a uniform permutation).
  Every layout is example-major: an example's groups, then the next
  example's. `MissingCardLayout`: per deck, one card out and the other
  k - 1 as a slice, then the lone card. Units are the G slice means and
  the G lone cards; a context's
  positives are the cards its deck misses (any deck missing the same
  card included). Context-context and card-card pairs are ignored.
  `CrossSliceCardLayout`: two disjoint slices of k / 2, every card a
  unit, the other slice's cards positive, its own slice's and the same
  card elsewhere ignored. `SliceMatchLayout`: the same slices, the slice
  means the units, the deck's other slice positive, a slice of exactly
  the same cards elsewhere ignored. `CardInContextsLayout`: an anchor
  fronting two disjoint slices of (k - 1) / 2 others, the anchor's two
  outputs the units, the same anchor card elsewhere ignored. A unit's
  place in its group (the anchor first, the lone card alone) leaks
  nothing: encoders are permutation-equivariant within a group.
- `odd_one_out_style.py`: `OddOneOutStyle(chunks, membership)`. Per
  deck, its k entries plus one intruder at a random place, as one group.
  Each card's fit is the cosine of its normalized output with the mean
  of the group's other normalized outputs. The logits are -fit /
  temperature, the loss is the cross-entropy of the intruder's place,
  and the baseline is ln(k + 1). The intruder is the first of 4
  candidates (another block row's random entry, at a random nonzero
  offset) that the host deck does not hold in any entry (the source's
  `ExampleMembership`). A block row without a clean candidate stays in
  the step with zero loss weight, as does a lone block row.
  `OddOneOutHostLayout` draws them on the host, candidates from the
  other examples of its draw block, through `host_membership()`.
- `pair_objectives.py`: `PairObjective` (Strategy), what the style
  scores a laid-out order with. `InfoNceObjective`: task data
  `PairMasks(positives, ignored)`, the InfoNCE core
  (`../../loss/info_nce.py`) with its constant-logit baseline.
  `TeacherKlObjective`: task data `KlTask(targets, compared)`, each row
  compared with every other present row of another card, scored by the
  teacher-KL core (`../../loss/teacher_kl.py`) against a uniform
  student's baseline. `lesson_plan(k, positives, targets)` is the single
  card style's lesson half under the objective.
- `contrastive_dojo.py`: `ContrastiveDojo(name, holdout, source, style,
  chains, temperature)`, a `ResidentDojo`: `drafter(chains, seed)` (a
  `ContrastiveDrafter` over the source's `host_positives()` and the
  style's `host_layout(k)`), `drafter_view()`, `device_task(draft,
  copier)` (the
  source's `device_targets(split)`, teacher targets or None) and
  `task_loss` at the dojo's temperature; `head_shape()` and
  `lesson_writer(scopes)` (the style's lesson plan at the source's k,
  over its host half, its scope key numbered in the run's
  `ScopeNumbering` when the head shape is scoped) for the step program;
  `scope_key` (a keyword, the whole step by default) is the spec's. The style must lay out the
  source's game; a dojo with no TRAIN example refuses a training cursor.
- `contrastive_drafting.py`: `ContrastiveDrafter`, the host half. An
  example is one block row laid out as R card rows, so its bounds are
  (1, None) and the planner keeps `B_max // R` examples. A TRAIN pass is about as many draws, uniformly with
  replacement, as resident examples, rounded up to whole blocks of
  `TRAINING_BLOCK_EXAMPLES` (4096); block b of pass p in window w draws
  its ids, block rows and layout from `place_generator(seed, dojo, w, p,
  b)`. A scoring pass is the caller's generator's permutation of the
  resident examples cut at `pass_examples` (each scored once), drawn
  whole when the cursor is built. A peek is one candidate segment of
  the game, example after example in the layout's groups, no row absent;
  `write_task` keeps the prefix as a `ContrastiveDraft(split, order,
  max_cards)`.
- `contrastive_specs.py`: `ContrastiveDojoSpec(name, game, augmentation,
  head_reset, positives, temperature=0.07, per_group=2,
  style=single_card, ..., scope=None)`, built against
  `DojoBuildContext`; it is derived when its positives are. It refuses
  k < 2 (a group of one card has no positive pair), a temperature that
  is not positive and finite, any head reset but `never`, a group style
  over a source other than decks, a k the style cannot lay out, and a
  `scope` (`LessonScope`, the config's `scope: step | game | dojo`) on
  a teacher-KL dojo (forced to its teacher's: `forced_scope(game)` on
  every `PositiveSourceSpec`, None but there) or an odd-one-out dojo
  (unscoped). `scope_key()` is the forced key, else the setting's
  (the step when unset). `style` is a `ContrastiveStyleKind`. `positives` is a `PositiveSourceSpec`:
  `DeckPositivesSpec(staple_threshold)` (no task chain; asks the
  context's `DeckTables` for the game's main box and, with a threshold,
  the `TableStore` for its staple frequencies),
  `SelfPairPositivesSpec(variants)` (the named `chunk_mods` chain is
  the task chain, on every split; refused when no mod in it draws
  randomly, since identical copies teach nothing; on TRAIN it composes
  stage by stage with the augmentations, so a variant's dim runs after
  a game suite's masks, `../dojo_chains.py`),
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
  - name: missing_card.mtg
    kind: decks.missing_card  # or odd_one_out, cross_slice, slice_match,
    game: mtg                 # card_in_contexts: the decks keys above
    per_group: 9              # as the style needs (table above)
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

Every draw is the host's: the drafter draws a block's example ids
(uniformly with replacement) and the source draws their block rows
(`block_of`): for decks, k distinct positions in each deck's visible
prefix by Floyd's algorithm run for every deck at once (k steps, one
uniform draw per deck each: at step i, with j = count - k + i, draw t in
[0, j] and take j if t is already chosen); for teacher neighbours, each
anchor's k - 1 neighbours without replacement by exponential keys over
its list padded to the split's longest (a host int fixed at build), the
k - 1 largest `weight / E`, E ~ Exp(1) (weight 1 for a uniform draw),
padding below every real key. The style's host layout then lays each
row out. The device only builds the task from the kept rows; a step
reads no device value on the host.

The masks' layout depends only on (n, k, `B_max`): each row's block row
and slot (-1 for padding) are cached per shape as `[B_max]` vectors, and
the `[B_max, B_max]` masks are built from them and the step's rows.

Misfits are derived dojos: assembly builds them after the others, with
`covered_rows` the union of what the others' task data covers (decks:
their usable decks' visible entries; teacher neighbours: anchors and
neighbours; self pairs and misfits: nothing).
