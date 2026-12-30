# metric

The resident metric dojos: each predicts a metric's label about a card,
a deck, a pair of groups or a choice among options, through a thin head
trained beside the encoder. Each is a `MetricDojo`, a `ResidentDojo`
(`../`) built from a `MetricRecipe`: a `MetricDeclaration` (its metric
file's columns, `../../tensor_tables/`) and the example shape it is read
through. The run config picks a recipe by name and sets its knobs, never
its columns.

| Shape | Units per example (roles) | Reduction | Readouts |
|---|---|---|---|
| single card | the card (0) | the card's row | every example readout |
| deck | the deck or list (0) | pooled | every example readout |
| group pair | first (0), second (1) | each pooled, joined in order | every example readout |
| options | each option (0), the context (1) | each option against the context | option choice |

| Label | Readout | Loss | Baseline |
|---|---|---|---|
| `FloatLabel` | regression | MSE or Huber (the run's `regression_loss`) on z-scored labels | TRAIN's best constant |
| `ClassLabel`, `BucketedClassLabel` | class | cross-entropy | TRAIN's class prior |
| `DistributionLabel` | distribution | soft cross-entropy | TRAIN's mean distribution |
| `MultiHotLabel` | multi-label | binary cross-entropy per value | TRAIN's per-value rates |
| `MaskedVectorLabel` | masked vector | MSE over observed dims, z-scored per dim | TRAIN's per-dim means |
| `PickIndexLabel` | option choice | cross-entropy over options (+ skip) | uniform over the choices |

A binary label is a two-value `ClassLabel`. Baselines are input-ignoring
predictors on the same examples, fit on TRAIN's labels when the dojo is
built (never cached).

## Files

- `metric_recipes.py`: `MetricRecipe(declaration, shape, masked=None)`
  (the shape must fit the declaration; `task_specs()` is the masked
  fields' chain, empty without) and `MetricKnobs(head=None, pooling=MEAN,
  game_balanced=True)` (`head`: the dojo's own task head capacity; None
  takes the run's).
- `head_capacity.py`: a task head's capacity (Strategy, a sum type):
  `LinearCapacity()` (one `Linear(in, out)`) or `MlpCapacity(hidden=256,
  depth=1)` (`Linear(in, hidden) -> GELU`, `depth - 1` more
  `Linear(hidden, hidden) -> GELU`, then `Linear(hidden, out)`);
  `task_head(in_size, out_size)` builds the `nn.Sequential`, Linears at
  indices 0, 2, 4, ... `MlpCapacity()` is the default and builds the
  same layers in the same order as the earlier fixed task MLP, so
  parameter names, shapes and seeded values, and so checkpoints, are
  unchanged. `MetricHeadCapacities(default, by_family)` is the run's
  choice per `ReadoutFamily` (`regression`, `class`, `distribution`,
  `multi_label`, `masked_vector`, `options`); `DEFAULT_METRIC_HEADS` is
  today's heads everywhere. Capacities differ in parameter names or
  shapes, so dojos of different capacity get separate head banks.
- `metric_specs.py`: `MetricDojoSpec(name, recipe, games, augmentation,
  head_reset, knobs)`, a `ResidentDojoSpec`; `recipes_by_name` keys
  recipes by declaration name. `built` fetches the
  declaration's `SplitTables` through the context's `TableStore`
  (entry `metric.<declaration name>`, stamped by the tensorizer),
  restricts them to its games (`SplitTables.of_games`, statistics refit),
  takes the deck tables they name from the shared `DeckTables`, and
  builds the head over `DojoBuildContext.embedding_dim` at its knobs'
  `head`, else the run's `DojoBuildContext.metric_heads` capacity for its
  label's readout family (`readout_family_of`). Its task chain
  is the recipe's (`DojoBuildContext.built_chain`); the augmentation
  chain is the config's. A spec whose recipe masks fields refuses a game
  they do not cover.
- `masked_fields.py`: `MaskedFields(keys)` (`FixedKeys`, or `of_paths`
  from a translator's `masked_paths()`): the card fields a label is read
  from, masked on every split. Its task chain gives a card lacking a key
  the key's masked chunk (`AbsentKeysSpec`, stage 1), then masks each
  key's chunks (`FixedKeysSpec` + `MaskEdit`, stage 2), so a field's
  absence does not hint at the label. Composed stage by stage with a
  borrowing augmentation, the mask also masks a same-game borrowed chunk
  of the key (a second masked chunk on the card). A nested path masks
  its own wildcard key (`FixedKeys.of_paths`: Pokemon's `("attacks", i,
  "cost")` masks `attacks[*].cost`, every attack's cost as one masked
  chunk) where a card is expanded that far, and the nearest ancestor the
  card holds whole where it is not; every present card shows exactly one
  masked chunk of it, expanded or not. A field run keeps nested values in
  one chunk, so there a nested path masks its whole top-level field
  (`attacks`). A field the run cannot mask (a renamed top-level key, a
  whole-card run) refuses the dojo with its name.
- `metric_dojo.py`: `MetricDojo` and `GameParts(chunks, deck_tables)`.
  `option_novelty(split, novel_rows)` gives an options pick's novelty
  baseline (None for another shape). It is a `ResidentDojo`
  (`../resident_dojo.py`): `drafter(chains, seed)` (a `MetricDrafter`
  whose game views hold only each game's Unknown row and deck tables),
  `drafter_view()`, `device_task(draft, copier)` (label rows from the
  residency now, copied with the task) and `task_loss(embeddings, task)`.
- `metric_drafting.py`: `MetricDrafter`, the metric dojo's host half;
  its cursors are `PassCursor`s (`../pass_cursor.py`, alias
  `MetricCursor`) over `MetricPassPart` passes (an example order; the name
  predates the step planner), one block per pass. A TRAIN
  pass is drawn from `place_generator(run seed, dojo name, window, pass)`: game-balanced (the default), as
  many draws with replacement as resident ids, a game uniformly then
  one of its examples; otherwise a permutation; a swapping pair shape
  draws each example's swap with it. A scoring pass is the caller's
  generator's permutation of the resident ids cut at `pass_examples`
  (`DrafterView.scoring_ids`), never swapped. Peeks cross passes
  (the cursor's rules). A peek lays its examples out
  by the shape, one candidate segment per game holding some of them, in
  table order (example i owns rows only in its game's segment; the
  Unknown row absent; a deck or pair unit one group); `write_task`
  numbers the kept examples segment by segment and pads the units to
  `B_max` with -1 (`MetricDraft`). Its min and max rows per example are
  the row bounds' over every split.
- `option_novelty.py`: the option choice novelty baseline. On VALIDATION
  and TEST a pick anchored on its answer always answers with a
  never-trained card while most decoys are TRAIN cards, so picking the
  unfamiliar option alone scores. `option_novelty_of(table, options,
  novel_rows) -> OptionNovelty(covered_count, share, loss, accuracy)`:
  a predictor uniform over an example's novel options (VALIDATION or
  TEST tier, never the Unknown row), over the examples whose answer is
  novel (`share` of the split; 1 for a pick split by its answer, where
  it matches the dojo's swept loss in expectation, exactly when the
  sweep scores the whole split), loss mean log(k) and accuracy mean
  1/k; None when no answer is novel.
- `example_inputs.py`: an input as card lists on the host.
  `card_lists(column, table, view)`: a card is a list of one, a list is
  itself, a deck its entries on the split (`Placeholder`: every entry,
  those past the visible prefix as the Unknown row; `DropCard` and
  `DropExample`: the visible prefix), without its excluded card, with
  copy counts unless `distinct`, then its always-included cards.
  `row_bounds` sizes an input per example without expanding decks (the
  excluded card counted). `joined_lists` concatenates lists per example.
- `example_shapes.py`: `ExampleShape` (Strategy): `SingleCardShape`,
  `DeckShape`, `GroupPairShape` (with a `LabelFlip`: `COMPLEMENT`,
  `NEGATE` or `SWAP_CLASSES`) and `OptionsShape`. Each checks it fits a
  declaration, lays some examples out as an `ExampleLayout` (rows,
  copies, each row's unit, each unit's example and role) and builds its
  head from a `HeadSpec`. Each also says how a lesson reads an example
  (`lesson_reads`: `LessonReads(cards, roles)`, a single card's card
  index or each unit's deck, roles in read order: the context first for
  options) and how many reads one needs (`lesson_width(tables)`: 1, 2,
  or 1 + the most options).
- `recipes/`: the registered recipes. `recipe_families.py` has one
  factory per family of metric files sharing a schema (each mirrors an
  object-path wrapper base, reads its data constructor's columns, and
  takes the metric class, whose constants give the label's values):
  `masked_class_recipe`, `masked_regression_recipe` and
  `masked_multi_label_recipe` (a card, its field and the fields that
  give it away masked), `card_average_recipe` (a card -> a number),
  `deck_label_recipe` (a deck -> a number, or a bool read as
  `("false", "true")`), `deck_class_recipe` (a deck -> a class),
  and `deck_card_pick_recipe` (a deck less its target -> which
  candidate: a held-out card among decoys, or a FaB hero or Gwent
  leader among every one its file names). A recipe is named `<game>.<metric file stem>`
  (`recipe_name`; 17lands: `OUTPUT_STEM` and its all-data slice file,
  `seventeenlands_file_of`; the object path's `data_slice` knob is not
  offered). `ported_recipes.py` lists 94 object-path wrappers that only
  named their metric (38 masked-field, 30 card, 26 deck). The FaB hero
  and Gwent leader masked from a deck are picks among the role cards,
  not classes over their names: a held-out hero's name never occurs on
  TRAIN, while a pick drops off-tier candidates.
  `hand_written_recipes.py` spells out the 14 wrappers no family
  covers: cross-game rarity tiers (a multi-game file, each game's rarity
  masked, OTHER dropped), Dominion set (nothing to mask) and cost,
  dense per-bucket vectors (`MaskedVectorLabel` by list position: FaB
  hero and Gwent faction inclusion, 17lands take rate by pick number),
  StS2 character distribution, 17lands pack and pool picks (split by the
  picked card's tier), 17lands combat outcome (attackers against
  blockers, an empty blocker list kept; split by draft) and the four
  StS2 run picks (deck as context; split by run, the card reward may
  skip). `registered_recipes.py` is `METRIC_RECIPES` (106), which the
  resident dojo catalog offers as kinds.
- `metric_graders.py`: the metric dojos' graders over a `HeadBank`.
  `MetricGrader(read, loss)`: an `InputRead` (`FirstUnit` for card and
  pooled reductions, `JoinedPair` for pairs), the bank's MLP over every
  head at once (`bank_mlp`: each layer one matmul for all heads, then
  each lesson's own head's output; it walks the bank's Linears at 0, 2,
  4, ... with a GELU between, so any capacity grades), and a `LessonLoss`
  (`RegressionLoss(huber)`, `ClassLoss(padded)`, `DistributionLoss`,
  `MultiLabelLoss`, `MaskedVectorLoss`) giving `LessonSums` per lesson
  with each head's constants read at its row. `OptionChoiceGrader`
  scores options (against the context when the bank's option MLP reads
  three widths) and the skip when the bank has a skip MLP. The formulas
  restate `readouts.py`'s losses; `tests/training/resident/
  test_metric_graders.py` holds them equal (value, baseline, gradient)
  on one-dojo steps of every kind, and build step 4 retires
  `Readout.loss`.
- `padded_heads.py`: padded head banks, behind `step: pad_head_banks`
  (default off): heads whose loss is one function up to an output width
  share one bank, every dojo's loss, baseline and gradients unchanged
  up to float rounding. Two `PaddingFamily` Strategies: `ClassPadding`
  (ClassReadout heads of any class count, one bank as wide as the most
  classes with the `width=padded` setting; `ClassLoss(padded=True)`
  sets each lesson's logits at or past its head's count, the bank's
  `readout.classes`, to -inf) and `MaskedVectorPadding`
  (MaskedVectorReadout heads and MSE RegressionReadout heads, a
  regression being a width-1 masked vector with column 0 always
  observed; one MaskedVectorReadout bank as wide as the widest, answers
  NaN past each head's width). Members agree on everything but the last
  layer's width (reduction, every other parameter, so heads of another
  capacity stay apart); a family of one shape and Huber regressions
  keep their own banks. `head_paddings({dojo: shape})` gives each
  padded dojo its `HeadPadding(family, own, bank)`;
  `padded_bank(shape, heads, paddings)` stacks the padded rows
  (`HeadBank.of_rows`): the last Linear in the leading rows, zero past
  them (masked, never a gradient); constants padded (a regression's
  mean and std as column 0; padding mean 0, std 1, log prior 0); each
  dojo its own reset template, so a reset draws as in its own bank. On
  the parity config's 18 shapes this is 11 banks (7 class -> 1,
  regression + masked vector -> 1). A padded run's checkpoint loads
  only into a padded run (the banks' shapes differ).
- `padded_lessons.py`: `PaddedLessonWriter(inner, padding)` and
  `PaddedCardServer(inner, padding)` (Decorators): the bank's head
  shape, inner's lessons with answers padded; the inner one sees the
  step's bank block under its own shape's name.
  `tests/training/resident/test_padded_banks.py` holds each family's
  grading equal to the dojo's own bank (value, baseline, embedding and
  head gradients; padding and other rows none).
- `metric_lessons.py`: `MetricLessonWriter`, the dojo's
  `LessonWriter` for the step program (`MetricDojo.lesson_writer(scopes)`,
  over `head_shape()`; unscoped, so `scopes` is unread): one lesson per kept example. Reads in the
  shape's order: a card index, a deck read (an add's decks are its
  draft's non-empty units, in unit order), `EMPTY_UNIT_READ` for a unit
  without cards, -1 unused. Answers are the host labels' values (S1),
  flipped by the shape's `LabelFlip` where a pair was swapped, NaN where
  a masked vector is unobserved; weight 1. A draft of another add is
  refused by its counts. `label_answers(tables, split, example_ids)` is
  the answers alone (unflipped), shared with serving.
- `metric_serving.py`: `MetricCardServer(head_shape, tables,
  input_name)`, a `CardServer` (`../card_examples.py`):
  `MetricDojo.card_server()` for a single-card shape without masked
  fields (None otherwise). It indexes the view's resident TRAIN ids by
  their card's code, and a served lesson reads the step card and answers
  the example's TRAIN label.
- `metric_task.py`: `MetricTask`, a step's device task data (each bay
  row's unit, -1 for padding, units' examples and roles, the pair swaps,
  each example's label row; the example ids stay on the host in
  `MetricDraft`); `LabelTensors(values, mask)`.
- `metric_reductions.py`: `UnitPool` (mean, or attention with one
  learned query; a learned placeholder for a unit without rows) and the
  reductions: `CardReduction` (the bay's first `example_count` rows:
  a single-card task lays one card per example from row 0, so a slice
  sized on the host, never a mask), `PooledReduction`, `PairReduction`
  (example reductions, `[E, F]`) and `OptionsReduction` (`OptionInputs`:
  every unit as `[unit, context, unit * context]`, or alone, with
  `is_option` marking the options; the readout ignores the rest; the
  skip's input: the context, or a learned vector when the label can
  skip). The pool weighs a unit's rows alike: copy counts reach the
  encoder, not the pool. Neither the pool, the reductions nor the
  option readout reads a device value on the host, forward or
  backward: padding rows pool into a spare, dropped unit, and nothing
  is picked by a boolean mask (counts and weights are float32).
- `readouts.py`: `Readout[InputsT]` per label kind (table above), each a
  task head built by its `HeadCapacity` (the option choice readout's
  option and skip heads share one) with its TRAIN constants as buffers;
  `example_readout_of` chooses by label, `readout_family_of` names a
  label's `ReadoutFamily`; `TrainLabels`.
  `settings()` names what changes the loss without a parameter (a head
  shape's settings: the regression's `loss`, huber or mse).
- `metric_head.py`: `MetricHead(reduction, readout)`, trained, moved and
  reset as one module; `reset_parameters` calls each submodule's own,
  keeping every Parameter object.

## How it works

A dojo keeps its example tables on the host and only its labels on the
device (one `LabelTensors` per split, `SplitTensors`, moved by
`DojoPart`; a split's labels may be a slice, whose ids its draws then
come from: TRAIN's game-balanced among the games the slice holds,
scoring's a fixed permutation of the slice; the task's `label_rows`
index the resident labels); its head moves in place on `HEAD`. A slice
saves only label bytes (the example tables stay on the host). Every
example's row
bound is computed once per split.

```mermaid
flowchart LR
    D[draw example ids<br/>TRAIN: game-balanced,<br/>with replacement<br/>scoring: fixed permutation] --> L[peek: per game card_lists,<br/>shape.laid_out]
    L --> P[planner keeps the prefix<br/>that fits B_max]
    P --> O[write_task: units numbered<br/>segment by segment<br/>MetricDraft -> MetricTask]
    O --> T[trainer: embeddings]
    T --> H[loss: labels by example id,<br/>flipped where swapped,<br/>head = reduce + read out]
```

On TRAIN a game is drawn uniformly among those with examples, then an
example of it (`game_balanced: false` draws examples uniformly). A pair
shape with a flip swaps each TRAIN example's sides with probability 1/2
and flips its label; scoring passes never swap. A scoring pass takes a
fixed permutation of the split (the trainer's draws are fixed per run
seed, dojo and split), cut at `pass_examples`, planned step by step
until every example is placed; an example whose rows can exceed `B_max`
refuses the run at assembly. Units within a step are numbered across
its game segments in row order; padding rows belong to no unit.

`card_rows_used(split)` is every card row the shape's inputs of the
split's examples read (deck entries visible on the split; the Unknown row never
counts), expanded in blocks of about 4M bounded rows.

## How to run

```yaml
dojos:
  - name: card_win_rate
    kind: slay_the_spire_2.card_win_rate   # a METRIC_RECIPES name
    games: [slay_the_spire_2]   # required for a multi-game source
    head: {kind: mlp, hidden: 256}   # optional: default the run's metric_heads:
    pooling: attention          # mean | attention
    game_balanced: true
    augmentation: jittered      # optional chunk_mods chain (TRAIN)
    head_reset: {kind: every_rounds, every: 5}
```

The run's capacities, per readout family (top level of the run
config; every key optional, absent keys are today's heads):

```yaml
metric_heads:
  default: {kind: mlp, hidden: 256, depth: 1}   # every family not listed
  class: {kind: linear}                         # one Linear, no hidden layer
  regression: {kind: mlp, hidden: 1024, depth: 2}
  # also distribution, multi_label, masked_vector, options
```

A dojo's own `head:` wins over its family's entry, which wins over
`default`. `{kind: linear}` takes no other key; `{kind: mlp}` takes
`hidden` and `depth` (each >= 1). A dojo's `hidden:` key is retired and
refused with the `head:` spelling.

```python
recipe = MetricRecipe(declaration, SingleCardShape("card"))
spec = MetricDojoSpec("card_average.mtg", recipe, frozenset({GameId.MTG}), None, NeverReset())
dojo = spec.built(context)
drafter = dojo.drafter(chain_indices, seed)
cursor = drafter.training_cursor(dojo.drafter_view(), window)
# The trainer's runway plans each step; then:
with staging.step() as copier:
    task = dojo.device_task(planned.draft, copier)
loss = dojo.task_loss(embeddings, task)
```
