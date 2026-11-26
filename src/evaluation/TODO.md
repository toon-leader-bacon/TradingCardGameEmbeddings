# evaluation TODO

## Card in contexts: identity retention vs. context sensitivity

Use the card-in-contexts contrastive dojo
(`contrastive_card_in_contexts.<game>`,
`src/dojos/contrastive/styles/card_in_contexts.py`) as an evaluation
probe, and build metrics and visualizations from what it finds.

The dojo places one anchor card in two disjoint slices of its deck and asks
whether the anchor's two contextual embeddings still match each other
better than other decks' anchors. Read alone, a good score is ambiguous:
a model that ignores context scores perfectly, and `SingleCardModel` does by
construction. So report it as one axis of a pair:

- **Identity retention**: card-in-contexts loss (normalized by its
  baseline) and top-1 accuracy on TEST batches. Does a card stay
  recognizably itself across decks?
- **Context sensitivity**: how far a card's contextual embedding moves
  away from its isolated one (cosine distance, averaged over contexts), and
  how much its two contexts disagree. Does context change anything at all?

A healthy multi-card model scores well on both. Collapse (context ignored)
shows high retention and near-zero sensitivity. Over-contextualization
(the card overwritten by its deck) shows the reverse. `SingleCardModel`
is the reference point: perfect retention, zero sensitivity.

Ideas:

- A scalar pair per encoder and game, written like the other analyses'
  `scalars.json`.
- A retention-vs-sensitivity scatter: one point per encoder (or per
  checkpoint over a run, to watch it drift), per game.
- Per-card breakdown: which cards lose their identity most in context
  (likely flexible staples), and which never move (likely vanilla or
  narrow cards).
- A small-multiples view of one anchor's contextual embeddings across many
  decks, projected next to its isolated embedding.

Card in contexts stays out of every training diet; see the dojo's
docstring.

## Deck retrieval AUC follow-ups

`DeckRetrievalAuc` (`intrinsic/deck_retrieval/deck_retrieval_auc.py`) is built and runs in
`scripts/run_evaluation.py`. Still open:

- **Retire the experiment copies**: `deck_auc` in
  `experiments/2026-10-10_pooling_probe/analysis/probe.py` and its wrapper
  `experiments/2026-10-11_model_by_diet_r2/analysis/probe_cells.py`, once
  their runs are re-scored here. Numbers differ slightly from theirs:
  VALIDATION decks only, every same-game negative instead of a small
  pool, and ties counted 1/2.
- **Paired per-deck comparison across encoders**, from each encoder's
  `per_deck.csv` (same decks within one evaluation run): a per-deck
  difference and its interval says more than two overlapping intervals.
- **Centered cosine**: subtract the table's mean vector before every
  cosine analysis (deck AUC included), as one shared vector transform
  rather than per analysis. Raised by the r2 referee.
- **Source-driven negatives** (deferred 2026-11-19; the metric is kept as
  is for now, read as weaker evidence than first thought). Every
  same-game card is a negative, but many could never have been in the
  deck for reasons of the data source, not the cards (see the
  intrinsic README's "What the number does and does not measure").
  Options, none built:
  - candidate pools only where provable: a Limited deck's set (17lands
    publishes per set; check our deck box keeps it), a source's known pool (Isotropic's expansions), a
    dated deck plus card release dates (Limitless tournaments); all cards
    otherwise;
  - deck AUC per deck source (17lands vs Moxfield answer different
    questions; today they are averaged);
  - a "covered cards" variant: negatives limited to cards in any deck of
    the source (cheap; drops the played-vs-unplayed signal, which can be
    legitimate);
  - synthetic negatives known to be wrong: invented cards, or text
    spliced from two real cards (too complex for now).
  Cheap checks first: the deck-source mix of the MTG evaluation decks,
  and whether 17lands decks carry their set.

## run_evaluation.py: held-out dojos, cards and games

`scripts/run_evaluation.py` is a Gwent-only prototype with hard-coded
encoders, labels and dojos. Make it drive an experiment's own setup, so
evaluating a finished experiment is one command instead of new
`analysis/` scripts (the 2026-10-11_model_by_diet_r2 step 2 needed
`probe_cells.py`, `extrinsic_held_out.py` and `intrinsic_suite.py`):

- **Encoders:** build from a run's recorded `run_config.yaml`
  (`build_model`), any architecture, plus untrained controls under
  chosen seeds; not the fixed linear-projection reference models.
- **Held-out dojos:** run extrinsic fresh heads on a config's
  `held_out_dojos` (or a named list) via `build_dojos`, with the run's
  own holdout.
- **Held-out cards:** a corpus `TierFilter` option (e.g. only
  VALIDATION/TEST cards under the run's holdout), and per-tier splits of
  every analysis's scalars.
- **Held-out games:** choose the corpus games, and report games no dojo
  trained (e.g. Gwent) separately.
- **Label sources:** chosen per run (game, holdout tier, metric parquets
  for trained and held-out fields), not hard-coded.
- **Shared frozen features:** while the text encoder is frozen, compute
  its pooled output once per card and reuse it for every encoder (the
  experiment scripts' cache; exact against the real model).
- **Standard output:** one scalars CSV across encoders, so experiments
  compare without per-experiment report scripts.

## Controls and noise in extrinsic and intrinsic runs

Gaps found in 2026-10-11_model_by_diet_r2 (Conclusions, and referee
report 1 in its `reviews/`):

- **A head-free frozen-feature reference encoder.** It is the frozen
  pooled (and whitened) feature with no trainable head. In that
  experiment it was the strongest encoder on the probe, but it was
  never run through fresh heads or the intrinsic suite. So "trained
  against frozen" downstream is unmeasured. Every evaluation run should
  include it.
- **Several control seeds and head seeds, with paired differences.**
  Untrained controls under different seeds differ by about 0.08 in median
  fresh-head loss (Gwent), and by up to 0.22 on one dojo. Report each
  encoder's per-dojo difference against the control mean, not against
  one control seed.
- **A convergence check on the fresh-head budget.** At 3,000 steps about
  half the held-out heads (51 of 104) and a fifth of the Gwent heads (32
  of 156) hit their best TEST in the last round. Either stop on plateau, or
  flag dojos whose best round is the last, so a learning-speed difference
  isn't read as a ceiling.
- **Centered-cosine variants** of the cosine-based analyses
  (nearest-centroid, cluster agreement, deck AUC). Encoders differ in
  mean cosine from 0.53 to 0.99, which confounds the cross-encoder
  comparisons.

## Device scoring follow-ups

`device_scoring/` and `scripts/score_encoders.py` are built
(2026-11-21). Still open:

- **Missing-card recall@k** as a device metric: drop one card from a
  deck, rank the game's cards by cosine to the mean of the rest;
  `recall@k` and MRR, from `ScoringDecks`. The labels already exist for
  six games (`data/metrics/final_decks/held_out_card_<game>.parquet`).
- **`scripts/run_evaluation.py` onto the scorer**, retiring the
  Gwent-only prototype's deck AUC path; `score_encoders.py`'s encoder
  loading and config parsing then have two consumers and move to `src/`.
- **Score HELDOUT_ANCHOR from ALL's anchor AUCs**: the two views share
  mates and negatives, so one pass with per-view anchor weights would
  halve the deck work per round (measure first; today's cost is small).
- **`score_encoders.py` runs out of memory with many encoders** (bug,
  found 2026-11-26). Two runs of the knob sweeps' scoring pass (12 and
  19 encoders) were stopped by Claude Code's low-memory check right
  after the last encoder loaded; the controls run (one model) was not
  (incidents in `experiments/2026-11-22_resident_knob_sweeps/bench_notes/`,
  2026-11-25_2144 and 2026-11-26_0920). `load_encoders` loads every
  encoder as a full `CardEncoderModel` (text encoder included) and keeps
  only its head, so the footprint likely grows with the encoder count.
  Likely fix: load a checkpoint's head without building its text encoder
  (the frozen-stage fingerprint check needs the spec, not the weights),
  or free each dropped model before the next. Measure the process's peak
  working set before and after. Workaround until then: several runs of
  3-4 encoders each into one evaluation (the scorer skips what is scored).

