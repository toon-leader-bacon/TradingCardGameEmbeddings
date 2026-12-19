# Batch routing: the vision

A touchstone, not a plan: where the resident trainer is heading. Plans
build toward it a step at a time; open questions live in those plans,
not here. (Written 2026-12-14 from a design conversation.)

## The one-line picture

Pick the cards to embed, embed them once, route every embedding to each
consumer that can use it. Repeat until the StageManager swaps the VRAM
window.

## What a card's embedding is

A card's embedding is the company it keeps: like a token in BERT, a card
means what it means in context. With a multi-card attention model the
same card embeds differently in every deck, group and modification it
appears in. The guiding idea is that a card's canonical embedding is the
average of its embeddings over many contexts and many modifications;
how best to define and measure it is a research question of the project.
Simplifications we accept: one printing per card, and a card is its JSON
blob.

## VRAM and windows

- VRAM is fixed and should be used well.
- All of X (every card's input tables) stays resident on the device.
  It is small, and assuming it is always there keeps everything simpler.
- Everything else (decks, metric labels and targets, neighbour tables,
  whole dojos) moves in and out through windows. It fits today; the
  design assumes a future with about 1000x more training data that will
  not. Growth is in decks and metric rows, not in cards.
- The StageManager prepares the next window while the current one
  trains, then swaps: old data off, new data on (new decks, new targets,
  possibly new dojos). Reasons to swap: a dojo saturated, a dojo's data
  seen N times, rotation for its own sake, or time for a validation
  suite.

## A batch

1. **Pick** the cards and groups to embed, and the mods to apply to each.
2. **Embed** them in one forward pass.
3. **Route** each output embedding to the consumer(s) that need it.

Batches repeat inside a window until the next swap.

## Consumers

- **Multi-card dojos** (deck and group metrics): a deck's embedding
  predicts its targets (win rate, archetype, and so on).
- **Single-card dojos**: one card's embedding predicts its labels.
- **Picky dojos**: single-card dojos that need a specific mask on their
  input (masked-field prediction). The hardest to serve.
- **Contrastive dojos**: pairs of embeddings pulled together or apart.
  Deck siblings are positives; negatives come from other decks in the
  batch or from the whole card corpus (early experiments found these
  comparable).
- **Validation suites**: score the model; nothing trains.

Each consumer declares what it needs: which cards, with which mods, in
which groupings. Declarations are what let the picker share one forward
pass among many consumers.

## Flow: double-dipping

Embeddings flow downstream from bigger groups to smaller ones:

- **Decks feed everything.** A card embedded inside a deck can also serve
  a single-card dojo (its labels on the device too), and a deck's
  members can serve contrastive dojos (anchors sampled from the deck,
  siblings as positives).
- **Single cards feed contrastive dojos.**
- **Picky dojos are served by placement, not luck.** The picker knows
  which masks they want and places those masks on cards inside decks
  (as part of the deck's mods, where the deck dojo tolerates them), then
  routes the masked cards out to them. A card masked for a downstream
  consumer is masked in every copy within its deck, so attention cannot
  read the hidden field from a sibling copy.

A starting budget, in cards embedded per batch: deck metric dojos about
2/3; single-card dojos about 1/6, spent on what the decks could not
supply; contrastive dojos the rest, mostly drawing on what is already
embedded, with a little room for its own cards: misfits that are rare or
absent in decks and other training data.

The embedding budget (cards per forward pass) is not the same thing as a
dojo's quota (examples it receives): embeddings it gets from routing
fill a quota without spending budget.

## Rules that always hold

- **Card holdout comes first.** A card hidden from a split is dropped or
  replaced by the Unknown placeholder before anything is picked, so
  routing never sees it.
- **Strategies are config.** How the budget is split, which mods are
  placed at what ratio and how much is double-dipped are Strategies
  chosen in config, and may change over training (one mix early,
  another for fine-tuning). Finding good ones is research.

## Versions

- **V1:** each embedding has exactly one consumer. Each dojo's order is a
  contiguous slice of the batch.
- **V2+** (once V1 is stable and healthy): one embedding, several
  consumers, as in "Flow" above.
- **First step toward routing:** validation suites declare the cards they
  need (TRAIN and VALIDATION tier, no mods, each card alone), and only
  those are embedded.
