# contrastive

The resident contrastive dojos: cards are pulled toward their positives
and pushed from the rest of their own order. No head and no labels from
a metric file. Each is a `ContrastiveDojo`, a `ResidentDojo` (`../`)
composing a positive source (what belongs together on each split) with
a style (how a draw is laid out and scored). Two kinds exist, both in
the single card style: `decks.single_card` (cards that share a main-box
deck) and `self_pairs.single_card` (a card and itself under variant
mods). Teacher neighbours, misfits, staple subsampling and the group
styles come later (`plans/resident_contrastive_dojos.md`).

## Files

- `positive_source.py`: `PositiveSource` (Strategy) and `BlockDraw`.
  Every source draws the same shape, a `[G, k]` block of one game's card
  rows on the device, each block row one group and one example
  (`BlockDraw.examples` is G, from the shape). k is fixed when the
  source is built. A source also reports its examples per split, the
  card rows it covers, the shared deck tables it reads, and its own
  tables' footprint and moves.
- `split_ids.py`: `SplitIds`, a source's own per-split int64 table
  (usable deck ids, anchor card rows), pinned on the host for life and
  moved by `DojoPart` (`DojoPart.splits`).
- `deck_positives.py`: `DeckPositives`, the game's main-box `DeckTable`
  (`../../tensor_tables/`). On split S a deck is usable when it is in
  the table's `split_decks[S]` and shows at least k visible entries; a
  block row is k distinct visible entries of one usable deck. The
  example is the deck, so a VALIDATION deck's TRAIN-tier cards are drawn
  too; a card of a higher tier than S is never visible on S. Its
  coverage is the rows in its usable decks' visible prefixes.
- `self_pair_positives.py`: `SelfPairPositives`, the cards of each
  split's own tier (`holdout.own_tier`: VALIDATION anchors are cards
  never trained on); a block row is one anchor k times. It covers no
  rows, so it never empties a misfit dojo.
- `contrastive_style.py`: `ContrastiveStyle` (Strategy): `groups_for
  (budget, k)`, `order_of(draw, budget, chain)` and `loss(embeddings,
  order, temperature)`, one object so a style's loss reads exactly what
  its layout built.
- `single_card_style.py`: `SingleCardStyle`, every card its own unit.
  Its task data is `PairMasks(positives, ignored)`, `[n, n]` on the
  device. For rows i != j: the same block row is positive; otherwise
  the same card is ignored; otherwise negative. The diagonal and every
  pair with a padding row are ignored. A deck drawn twice gives negative
  cross pairs except same-card ones; a self-pair block row's copies are
  positives. The loss is the InfoNCE core (`../../loss/info_nce.py`)
  with its constant-logit baseline.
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
  `DojoBuildContext`. It refuses k < 2 (a group of one card has no
  positive pair), a temperature that is not positive and finite, and any
  head reset but `never`. `positives` is a `PositiveSourceSpec`:
  `DeckPositivesSpec()` (no task chain; asks the context's
  `DeckTables` for the game's main box) or
  `SelfPairPositivesSpec(variants)` (the named `chunk_mods` chain is
  the task chain, on every split; refused when no mod in it draws
  randomly, since identical copies teach nothing).

The config entries (`../../../training/config_parsing/contrastive_dojo_parsing.py`,
registered in `../../../training/resident/dojo_catalog.py`):

```yaml
dojos:
  - name: decks.mtg
    kind: decks.single_card
    game: mtg
    temperature: 0.0175     # optional, default 0.07
    per_group: 2            # optional, default 2 (k)
  - name: self_pairs.mtg
    kind: self_pairs.single_card
    game: mtg
    variants: jittered      # a chunk_mods chain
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
(-1 for padding) is cached per shape as an `[n]` vector, and the
`[n, n]` masks are built from it and the draw's rows at each order.
