# variants

The variant factory: one card -> its V texts, the slots of X. Which
texts make the best X (masking levels, other serializations, other
languages) is an open research question, so the boundary is **text**: a
recipe that changes the serialization or the source card is just
another recipe, and nothing downstream changes.

## Files

- [variant_steps.py](variant_steps.py): the steps a recipe chains, each
  a small frozen class satisfying `VariantStep.applied_to(card, rng,
  deck_fields)`: a new card (or the card itself when unchanged), drawn
  only from `rng`, never mutating.
  - `MaskDeckFields`: mask the game's deck-defining field group
    (`deck_defining_fields(game)` in `src/dojos/augmentation_defaults.py`).
    When the game has no group, or the card has none of its fields, it
    masks one random key instead, so the slot is never a silent copy of
    the canonical text.
  - `MaskRandomKeys(count)`: mask `count` distinct top-level keys that
    are not masked already.
  - `ShuffleKeys`: reorder the top-level keys (`shuffle_top_level_keys`,
    the edit `ShuffleKeysMod` makes).
- [variant_factory.py](variant_factory.py): `VariantRecipe` (name,
  steps, TRAIN draw weight; no steps is the canonical text),
  `VariantSpec` (slot i is `recipes[i]`; slot 0 is the TEST slot; at
  most one canonical recipe; `weights()` normalized), `VariantFactory`
  (`texts_of(card)` and a running `tally()`), and `VariantTally`.
- [variant_parsing.py](variant_parsing.py): `parse_variant_spec`, the
  config's `inputs:` block -> `VariantSpec`.

## How it works

Slot i of a card is its recipe's steps applied in order, then
`serialize_card_to_json`. The canonical recipe gives exactly the text
`CardEmbeddingPipeline.embed` encodes, so the text evaluation sees.

**Deterministic.** Slot i is made with `card_variant_rng(i,
card.nocab_uuid, VARIANT_FACTORY_SALT)`. The same recipe in the same
slot gives the same text in every run, so the feature cache keeps it,
and two slots with the same recipe still differ. `VARIANT_FACTORY_SALT`
is a literal; editing it changes every cached variant text.

**Best effort.** A step that raises leaves the card as it was before
that step; the next step still runs, and the failure is counted (the
first one is logged as a warning).

**Silent no-ops are reported.** `VariantTally` counts, per slot, the
texts equal to the card's canonical text and the step failures.
`slots_mostly_canonical()` names the non-canonical slots where more than
half the texts equal the canonical text, e.g. after a key is renamed at
ingestion.

## How to run

```yaml
inputs:                      # omit for V = 1, slot 0 canonical
  recipes:                   # slot i = recipes[i]; TEST uses slot 0
    - {name: canonical, weight: 1, steps: []}
    - {name: low,    weight: 1, steps: [{mask_random_keys: 1}]}
    - {name: medium, weight: 1, steps: [mask_deck_fields]}
    - {name: high,   weight: 1, steps: [mask_deck_fields, {mask_random_keys: 1}, shuffle_keys]}
```

```python
spec = parse_variant_spec(ConfigSection(document, "config").optional_section("inputs"))
factory = VariantFactory(spec, deck_defining_fields(GameId.MTG))
factory.texts_of(card)            # 4 texts, slot 0 the canonical one
factory.tally().step_failures     # (0, 0, 0, 0)
```
