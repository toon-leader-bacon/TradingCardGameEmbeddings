# Resident metric dojos: follow-ups

What is left of `plans/archive/resident_metric_dojos.md` (built: tensor
tables, deck tables, the metric dojo, masked-field task chains, 106
recipe ports; `src/dojos/tensor_tables/README.md`,
`src/dojos/resident/metric/README.md`).

## TODO (later)

- **Role card picks with an off-tier target** (FaB hero, Gwent leader
  masked from a deck; built as `deck_card_pick_recipe` picks, user's
  choice (a) 2026-12-08: no leaking). A deck whose hero is held out is
  split by its hero's tier, so its other cards' tiers do not decide its
  split; arguably such a deck is invalid for training at all. A later
  fix: an "other" candidate card as the label when the target is
  off-tier, keeping the deck in TRAIN without showing the hero.
- `mtg.replay_tutor_target_rate` keeps its source word (user, 2026-12-08:
  fine as is).

## Data jobs

- Every deck recipe's file (26) predates footers naming a deck box and
  is refused until its metric is re-run; the FaB hero and Gwent leader
  re-runs also write their new `candidate_uuids` column.
- 17lands recipes read the all-data slice files
  (`SeventeenLandsSliceFile.build`); build any that are missing.

## V2 (priority)

- Sub-field masking: comes with the step planner's subtree masking
  (`step_planner.md`; the dojos it serves are in `src/dojos/TODO.md`,
  "Nested masks for metric dojos"). `AbsentKeyFill` assumes one chunk
  per key per card and needs a look when it is built.
