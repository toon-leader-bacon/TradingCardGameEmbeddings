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
  fields' chain, empty without) and `MetricKnobs(hidden=256, pooling=MEAN,
  game_balanced=True)`.
- `metric_specs.py`: `MetricDojoSpec(name, recipe, games, augmentation,
  head_reset, knobs)`, a `ResidentDojoSpec`; `METRIC_RECIPES`, every
  registered recipe keyed by its declaration name (`recipes_by_name`;
  the resident dojo catalog offers each as a kind; none is registered
  yet). `built` fetches the
  declaration's `SplitTables` through the context's `TableStore`
  (entry `metric.<declaration name>`, stamped by the tensorizer),
  restricts them to its games (`SplitTables.of_games`, statistics refit),
  takes the deck tables they name from the shared `DeckTables`, and
  builds the head over `DojoBuildContext.embedding_dim`. Its task chain
  is the recipe's (`DojoBuildContext.built_chain`); the augmentation
  chain is the config's. A spec whose recipe masks fields refuses a game
  they do not cover.
- `masked_fields.py`: `MaskedFields(keys)` (`FixedKeys`, or `of_paths`
  from a translator's `masked_paths()`): the card fields a label is read
  from, masked on every split. Its task chain masks each key's chunks
  (`FixedKeysSpec` + `MaskEdit`), then gives a card lacking a key the
  key's masked chunk (`AbsentKeysSpec`), so a field's absence does not
  hint at the label. The field chunker keeps nested values in one chunk,
  so a nested path masks its whole top-level field (Pokemon's
  `("attacks", i, "cost")` masks `attacks`). A key the run cannot mask (a
  renamed key, a whole-card run) refuses the dojo with its name.
- `metric_dojo.py`: `MetricDojo` and `GameParts(chunks, deck_tables)`.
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
  head from a `HeadSpec`.
- `metric_task.py`: `MetricTask`, an order's device task data (example
  ids, each row's unit, -1 for padding, units' examples and roles, the
  pair swaps); `LabelTensors(values, mask)`.
- `metric_reductions.py`: `UnitPool` (mean, or attention with one
  learned query; a learned placeholder for a unit without rows) and the
  reductions: `CardReduction`, `PooledReduction`, `PairReduction`
  (example reductions, `[E, F]`) and `OptionsReduction` (`OptionInputs`:
  each option as `[option, context, option * context]`, or alone; the
  skip's input: the context, or a learned vector when the label can
  skip). The pool weighs a unit's rows alike: copy counts reach the
  encoder, not the pool.
- `readouts.py`: `Readout[InputsT]` per label kind (table above), each a
  task MLP (`Linear -> GELU -> Linear`) with its TRAIN constants as
  buffers; `example_readout_of` chooses by label; `TrainLabels`.
- `metric_head.py`: `MetricHead(reduction, readout)`, trained, moved and
  reset as one module; `reset_parameters` calls each submodule's own,
  keeping every Parameter object.

## How it works

A dojo keeps its example tables on the host and only its labels on the
device (one `LabelTensors` per split, `SplitTensors`, moved by
`DojoPart`); its head moves in place on `HEAD`. Every example's row
bound is computed once per split.

```mermaid
flowchart LR
    D[draw example ids<br/>TRAIN: game-balanced,<br/>with replacement<br/>scoring: fixed permutation] --> P[pack the prefix<br/>whose row bounds fit]
    P --> S[sort by id = by game]
    S --> L[per game: card_lists,<br/>shape.laid_out]
    L --> O[one segment per game<br/>+ absent rows<br/>MetricTask]
    O --> T[trainer: embeddings]
    T --> H[loss: labels by example id,<br/>flipped where swapped,<br/>head = reduce + read out]
```

On TRAIN a game is drawn uniformly among those with examples, then an
example of it (`game_balanced: false` draws examples uniformly). A pair
shape with a flip swaps each TRAIN example's sides with probability 1/2
and flips its label; scoring orders never swap. Scoring orders take a
fixed permutation of the split (the trainer's draws are fixed per run
seed, dojo and split), cut at `max_examples`, until every example is
placed; an example alone over the budget is an error. Units within an
order are numbered across its game segments in row order; padding rows
belong to no unit.

`card_rows_used(split)` is every card row the shape's inputs of the
split's examples read (deck entries visible on the split; the Unknown row never
counts), expanded in blocks of about 4M bounded rows.

Not yet: the option choice readout's novelty baseline (the score of
picking uniformly among non-TRAIN options) waits for the scoring plug-in
(`plans/holdout_and_scoring.md`), since `DojoLoss` has no extra channel;
recipes are registered as the object path's metric dojos are ported.

## How to run

```yaml
dojos:
  - name: card_average.mtg
    kind: card_average          # a METRIC_RECIPES name
    games: [mtg]                # required for a multi-game source
    hidden: 256
    pooling: attention          # mean | attention
    game_balanced: true
    augmentation: jittered      # optional chunk_mods chain (TRAIN)
    head_reset: {kind: every_rounds, every: 5}
```

```python
recipe = MetricRecipe(declaration, SingleCardShape("card"))
spec = MetricDojoSpec("card_average.mtg", recipe, frozenset({GameId.MTG}), None, NeverReset())
dojo = spec.built(context)
order = dojo.train_order(1024, draws)
loss = dojo.loss(embeddings, order)
```
