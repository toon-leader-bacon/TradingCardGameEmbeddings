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
  baseline) and top-1 accuracy on VALIDATION batches. Does a card stay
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
  TEST decks only, every same-game negative instead of a small
  pool, and ties counted 1/2.
- **Write per-game centered deck AUC from `run_evaluation.py`.** The
  view is built (`CenteredEmbeddingTable(table, per_game=True)`, which
  subtracts each card's own game mean). `run_evaluation.py` still writes
  only the global centered variant, under `intrinsic/<encoder>.centered/`;
  add deck AUC on the per-game view (e.g. `<encoder>.game_centered/`). Not
  the game-label analyses: per-game centering erases what separates games.
  Waits on the dojo refactor, since that script builds dojos.
- **Share the bootstrap in `paired_deck_comparison.py`.** Its
  `_summarize` and `_add_interval` copy `../bootstrap_intervals.py`:
  - the per-game resampling is `bootstrap_means`;
  - the 2.5/97.5 percentiles are `percentile_interval`.

  Call those two instead, keep the `_lo95` / `_hi95` keys, and check
  that `compare_deck_aucs` gives the same intervals for the same seed.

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
  TEST/VALIDATION cards under the run's holdout), and per-tier splits of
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
  of 156) hit their best VALIDATION in the last round. Either stop on plateau, or
  flag dojos whose best round is the last, so a learning-speed difference
  isn't read as a ceiling. `run_evaluation.py`'s own extrinsic budget
  already stops on plateau (patience 3, up to 60 rounds of 50 steps); the
  experiment scripts' fixed budgets do not, and nothing flags a head
  whose best round is its last.
