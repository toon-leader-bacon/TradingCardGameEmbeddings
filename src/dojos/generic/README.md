# dojos/generic

The reusable dojo "cells": one generic dojo class per
`(input shape, task shape)` pair, each owning a small private decoder
head and a loss. A metric family plugs into a cell by supplying a
`DataConstructor` that turns its parquet rows into (input, label) pairs,
so one cell serves every metric family with the same shape.

## Files

- `generic_dojo.py` - `GenericDojo`, the parquet-backed `Dojo`
  implementation every cell builds on: splits the metric file into
  train/test/validation (`FileManagerParquet`), reads each split through
  a holdout-filtered `VisibleCardLookup`, applies the `ModPipeline`,
  packs examples to the trainer's `BatchBudget`, and checks the metric
  file's embedded `CardBinder`/`DeckBox` versions at construction. Its
  last construction step calibrates the cell's loss to the TRAIN split
  (see "Loss calibration" below).
- `dojo_config.py` - `DojoConfig`, a frozen value object for the
  configuration half of a cell's constructor: `name` (the dojo's
  `Trainer`-facing identity; set it when two metric files share a stem),
  split-file location and prefix, `force_resplit`, `rng_seed`,
  `strict_version_check`. `GenericDojo.__init__` is the only place a
  `None` field falls back to its default.
- `data_constructor.py` - the `DataConstructor` Protocol:
  `build(chunk: pd.DataFrame, lookup: CardLookup) -> List[TrainingDatum[LabelT]]`, on a `DataConstructor[LabelT]`.
- `data_constructors/` - the concrete constructors, one module each
  (see the table below). `row_values.py` holds the shared helpers that
  turn one raw row value into a typed label or card(s).
- `renamed_column_data_constructor.py` - `RenamedColumnDataConstructor`,
  a Decorator that renames a chunk's columns before delegating to any
  other `DataConstructor` - for a metric whose label columns need
  remapping (`fabtcg_decklists`/`play_gwent`'s
  `card_inclusion_dojos.py`). Lives here rather than in
  `data_constructors/` since it wraps any constructor rather than
  mapping to one metric family.
- `paired_metric_dojos.py` - base classes for per-metric wrappers that
  only name their paired metric: `CardAverageMetricDojo`,
  `DeckLabelMetricDojo`, the three masked-field bases
  `MaskedFieldMetricDojo`, `MaskedFieldRegressionMetricDojo` and
  `MaskedFieldMultiLabelMetricDojo`, and `HeldOutDeckCardMetricDojo`
  (passes its deck box on, so the metric version check verifies it)
  (see "Per-metric wrappers" below).
- `pooling.py` - `EmbeddingPooler` Strategy (a padded batch of decks ->
  one `(examples, d)` vector per deck); `MeanEmbeddingPooler` is the
  only implementation.
- `option_scoring.py` - `OptionScoringHead` Strategy:
  `score(options, mask, context, context_mask)` gives a padded batch of
  packs `(examples, max_options)` logits, `-inf` at padding, each
  example optionally conditioned on a context vector (`context_mask`
  False scores that example unconditioned). `PickPredictionCrossEntropyLoss`
  takes those padded logits in one `cross_entropy` call.
  `BilinearOptionScoringHead` is the only implementation. Deliberately
  low-capacity: a high-capacity scorer could solve the task in its own
  weights and leave the card embeddings under-constrained.
- One subdirectory per cell, each with `dojo.py` and `decoder_head.py`
  (`single_card_fixed_classification/` also has `loss_spec.py`):

| Cell | Input | Label | Loss | Calibration (baseline) |
|---|---|---|---|---|
| `single_card_regression/` | one card | float | `MseLoss` or `HuberLoss` (its `objective`) | z-scored labels (MSE: 1.0; Huber: the best constant's Huber loss) |
| `single_card_fixed_classification/` | one card | one of `label_values`, or a dict (its `LossSpec`) | from its `LossSpec` (`FixedClassificationLoss` for class names) | from its `LossSpec` (class-prior entropy for class names) |
| `multi_card_regression/` | a deck | float | `MseLoss` or `HuberLoss` (its `objective`) | z-scored labels (MSE: 1.0; Huber: the best constant's Huber loss) |
| `multi_card_binary_classification/` | a deck | 0/1 | `BceLoss` (one logit) | binary entropy of the positive rate |
| `multi_card_fixed_classification/` | a deck | one of `label_values` | `FixedClassificationLoss` | class-prior entropy |
| `multi_card_option_selection/` | a ragged pack of options | picked option's index | `PickPredictionCrossEntropyLoss` | mean ln(pack size) |
| `multi_group_option_selection/` | `[pack_options, pool]` | picked option's index (with `can_skip`: `len(options)` = none picked) | `PickPredictionCrossEntropyLoss` | mean ln(pack size), +1 option with `can_skip` |
| `multi_group_regression/` | `[group_0, group_1]` | float | `MseLoss` or `HuberLoss` (its `objective`) | z-scored labels (MSE: 1.0; Huber: the best constant's Huber loss) |
| `multi_group_binary_classification/` | `[group_0, group_1]` | 0/1 | `BceLoss` (one logit) | binary entropy of the positive rate |

`multi_group_option_selection/` takes `can_skip=True` for a pick that may be
"none of them" (StS2 card rewards): its decoder head learns one extra
embedding, scored as a last option after the real ones, so the logits run
one longer and a skip's label is `len(options)` (the skip sits right
after each example's real options, before its padding). The data
constructor and the dojo flag must agree.

Single-card and multi-card heads take the encoder's `PaddedEmbeddings`
whole and check its shape first (`require_shape`): single-card heads
read `cards[:, 0]`, multi-card cells pool every deck at once with an
injected `EmbeddingPooler` before their MLP. The option-selection cells
never pool the options: they score each one. Multi-group heads still
receive nested lists; `group_batching.py` packs one group across the
batch into `PaddedEmbeddings`, so they use the same batched pooler and
scorer. Group order is load-bearing for every multi-group cell:
`input_shape_of()` (`src/schema/type_hints.py`) classifies an input by
peeking group 0, so group 0 must never be empty. `multi_group_regression`
pools both groups with one shared pooler, concatenates them in fixed
order, and substitutes a learned placeholder vector when group 1 is
empty; `multi_group_binary_classification` does the same, but its head
outputs a raw logit. For a symmetric pair task ("did group 0 beat group
1", both groups decks) that cell's `group_swap_mod.py` holds
`GroupSwapMod`, a train-only mod that swaps the two groups and flips the
0/1 label with a probability (default 0.5), so TRAIN sees both orders;
it raises on an empty group or a non-float label. Asymmetric inputs
(`[partial deck, kingdom]`) must not use it.

`single_card_fixed_classification`'s required `loss_spec` (a `LossSpec`:
a loss factory and its matching calibration, as one value) is
`FIXED_CLASSIFICATION_LOSS_SPEC` for class names, or lets a metric use
`SOFT_CLASSIFICATION_LOSS_SPEC` (a distribution over `label_values`,
`CardCharacterPredictionDojo`) or `MASKED_VECTOR_REGRESSION_LOSS_SPEC`
(independent per-position rates in [0, 1], `PickNumberDecayCurveDojo`;
not z-scored, since its loss sigmoids the head's output) with the same
head.

## Label types

Labels are typed wherever a cell is built. `TrainingDatum[LabelT]`
(`src/schema/type_hints.py`) carries a label of the dojo's own type, and
`GenericDojo[LabelT]` ties together its `DataConstructor[LabelT]`, its
loss (`NocabLoss[..., List[LabelT]]`) and its `LossCalibration[LabelT]`,
so a constructor, loss or calibration over another label type is a mypy
error where the cell is built. Each cell in the table above fixes LabelT
(float, str or int); `single_card_fixed_classification` stays generic and
takes it from its `LossSpec` (str, or `Dict[str, float]` /
`Dict[int, float]`), so its wrappers name it
(`SingleCardFixedClassificationDojo[str]`). `DeckLabelDataConstructor`
takes it from its required `label_caster` (`cast_to_float` or `str`).
Mods and batching only carry labels, so their methods are generic in
LabelT. Because `Mod` itself is not generic, mypy will not stop a
`GroupSwapMod` (the one mod that reads its label) on a non-float dojo,
so it checks the label is a float at runtime. The type is erased past
the cell: the `Trainer` sees a plain `Dojo` / `DojoBatch`, and the
training catalog holds `GenericDojo[Any]`, since it mixes label types.

## Loss calibration

Every cell passes `GenericDojo` a `LossCalibration`
(`../loss/loss_calibration.py`). As its last construction step,
`GenericDojo` builds an unmodded sample of the TRAIN split through the
data constructor (the first 20,000 TRAIN rows, or every row of a smaller
split; a uniform random sample, since splits are shuffled when written)
and hands it to the calibration. The result, one
`CalibratedLoss`, holds:

- the loss `compute_loss` scores with (`loss_calculator`). Regression
  cells wrap their loss (`MseLoss` by default, `HuberLoss` when given
  `RegressionObjective.huber()`) in `StandardizedLabelLoss`, so the head
  predicts (y - mean) / std of the TRAIN labels; batches keep raw labels.
  The run config's `regression_loss: mse | huber` picks the objective for
  every regression dojo (`../../training/object_training/README.md`).
- the baseline `baseline_loss(batch)` returns for every batch: the loss
  of the best input-ignoring predictor on the sample (column above).
- `label_stats` (regression only): the TRAIN `LabelStats`, to map a
  prediction back to label units (`to_label_units`).

An empty TRAIN sample, a constant regression label (zero std), or a zero
baseline (e.g. one class only) raises `ValueError` at construction.
Each dojo logs one INFO line with the sample size, the time taken and
the baseline (plus label mean and std for regression).

Data constructors:

| Constructor | Metric family | Input -> label |
|---|---|---|
| `CardAverageDataConstructor` | `CardAverageMetric` and 17lands per-card rates | card -> float (`uuid_column` configurable, e.g. `"pool_card_uuid"`) |
| `MaskedFieldDataConstructor` | `MaskedFieldMetric` | card -> masked field's class |
| `MaskedFieldRegressionDataConstructor` | `MaskedFieldRegressionMetric` | card -> masked field's number |
| `MaskedFieldMultiLabelDataConstructor` | `MaskedFieldMultiLabelMetric` | card -> dense `{position: 0.0/1.0}` over `label_values` |
| `CardCharacterPredictionDataConstructor` | `CardCharacterPredictionMetric` | card -> character distribution |
| `PickNumberDecayCurveDataConstructor` | `PickNumberDecayCurveMetric` | card -> sparse `{bucket: take_rate}` (buckets under `min_sample_count` masked) |
| `DeckLabelDataConstructor` | `DeckLabelMetric` and 17lands per-deck labels | deck (from a `DeckBox`) -> label (`label_caster` configurable) |
| `DeckCardMaskDataConstructor` | `DeckCardMaskMetric` | deck minus one card -> that card |
| `PackToPickChoiceSetDataConstructor` | `PackToPickChoiceSetMetric` | pack -> picked index (row skipped if any option is unmatched) |
| `PoolConditionedPickDataConstructor` | `PoolConditionedPickMetric` | `[pack, pool]` -> picked index |
| `HeldOutDeckCardDataConstructor` | `HeldOutDeckCardMetric` | `[candidates, deck minus every copy of the target]` -> target's index. A hidden target skips the row; a hidden decoy is dropped and the index taken after (no decoy left skips); hidden context cards are dropped (empty context skips) |
| `AttackerBlockerCombatOutcomeDataConstructor` | `AttackerBlockerCombatOutcomeMetric` | `[attackers, blockers]` -> net kill delta (empty blockers allowed) |

## Per-metric wrappers

A per-source package (`../gwent_one/`, `../sts_gg/`, `../seventeenlands/`,
...) holds one thin wrapper per metric: a cell subclass with the metric's
output path, label column and constructor filled in. Where a wrapper is
nothing more than that, it subclasses a `paired_metric_dojos.py` base
and sets `METRIC`:

```python
class CardRelicCountDojo(CardAverageMetricDojo):
    """Card -> predicted average relicCount."""

    METRIC = CardRelicCountMetric
```

The three masked-field bases mask the metric's field on every split
(`train_only=False`), plus any keys a wrapper lists because they would
give the answer away: `EXTRA_MASKED_KEYS` (top-level keys, added as
`"[MASK]"` where absent so every card has the same keys) and
`EXTRA_MASKED_PATHS` (nested slots such as `("attacks", 0, "cost")`,
masked only where present). `MaskedFieldMultiLabelMetricDojo` scores its
`SingleCardFixedClassificationDojo` head with
`MASKED_VECTOR_REGRESSION_LOSS_SPEC`: one sigmoid per label value, since
a two-color MTG card is two positives, not one class.

```python
class TypesMaskDojo(MaskedFieldMultiLabelMetricDojo):
    """Pokemon, types and attack costs masked -> P(each energy type)."""

    METRIC = TypesMaskMetric
    EXTRA_MASKED_PATHS = _ATTACK_COST_PATHS
```

A wrapper that needs more (a label literal, a custom loss, a non-default
constructor) subclasses its cell directly.

## How it works

```mermaid
flowchart LR
    P[metric parquet] --> FM[FileManagerParquet<br/>train/test/validation files]
    FM --> DC[DataConstructor.build<br/>rows -> input, label]
    VL[VisibleCardLookup<br/>per-split holdout] --> DC
    DC --> M[ModPipeline] --> B[group_by_budget] --> T[Trainer]
    T -- embeddings --> H[decoder head] --> L[loss]
```

## How to run

```python
from src.data_refinement.card_binder.card_binder import CardBinder
from src.dojos.dojo import BatchBudget
from src.dojos.gwent_one.masked_field_dojos import ColorMaskDojo
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split

binder = CardBinder.load([CardBinder.default_output_path(GameId.GWENT)])
dojo = ColorMaskDojo(binder, HoldoutSpec.no_holdout(), card_embedding_size=32)
batch = next(dojo.batches(Split.TRAIN, BatchBudget(32, lambda card: 1)))
```
