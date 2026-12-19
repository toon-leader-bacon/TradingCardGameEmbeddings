# Resident v2: where the build stands (2026-12-08)

Standing directive: build every remaining plan; per plan skeleton -> critic
-> implement -> critic -> check.sh -> README fold-in -> trim plan -> commit.

## Done
- M2 tensor tables core committed (d4ad999), critic findings applied.
- M3 metric dojos committed (ec4cd05), critic APPROVED, non-blocking
  notes applied (two-game numbering test added). Novelty baseline moved
  to plan 3.
- M4 masked-field task chains committed (b425e27): FixedKeys (strict),
  FixedKeysSpec, AbsentKeyFill (packs missing keys into the first free
  slots), MaskedFields on MetricRecipe, DojoBuildContext.built_chain.
- M5a committed (df43ab7): 92 recipe ports (recipes/). Critic escalated
  the deck card mask label (left unregistered; user's call, see plan
  "Ports"). Data job: deck metric re-runs for deck-box footers.
- M5b: 14 hand-written ports (106 recipes); MaskedVectorLabel reads
  dense lists. Metric plan archived; plans/resident_metric_followups.md.

- Plan 3 slice 1 (f5b8e9c): HoldoutSpec.validation_games.
- Plan 3 slices 2-3 (4ea20c1, critic fixes 92131ac): device_scoring
  ported; round scoring + checkpoint selection + scoring: config.
- Metric follow-up E1 (500fd47): FaB hero / Gwent leader masks as picks
  among the file's role cards (user chose option a; "other" label TODO).
- Option novelty baseline + scores.csv + new-best log (cff83ec).
- Plan 3 final check: final_check.py, scripts/score_encoders.py (caf45f3).

## Next
5. StageManager stage 2: 2a (7889534), 2b (9c00425), 2c (b85721b), 2d
   (side-stream staging ahead + transfer log) built 2026-12-08.
6. Report to the user.

## Plan 3 leftovers (not blocking)
- Experiment-tier: which scalar selects checkpoints (scoring.selection);
  more clean held-out games (2-3) so transfer numbers can guide defaults.
- `GameEmbeddingScorer` embeds every row of X, TEST-tier rows included
  (never scored): wasted work about the size of the TEST tier.
- The deck-AUC working memory (about 0.2 GB at 512 decks) sits in the
  activation reserve, not counted apart.
(From `plans/archive/holdout_and_scoring.md`, archived 2026-12-18.)

## Later (step planner runway refinements; not in its first version)

From `plans/step_planner.md`, "Runway" (2026-12-18). Build only if the
runway's "planner starved" numbers show a need:

- Plan across known window changes: the StageManager already guesses
  the next window (`StagingPolicy.upcoming_window`, used by staging
  ahead), so the planner could plan the steps after a boundary against
  it and the runway need not empty at each window change.
- Several planner publishers (threads or processes), safe because each
  step's generator is seeded by (run seed, step index).
