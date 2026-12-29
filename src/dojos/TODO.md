# TODO (dojos)

- Reorganize and clean up the dojos module. At time of writing, the dojos directory contains 10+ sub directories. The majority of these are metric specific organizational structure and largely mirrors data_refinement/metrics.
  However, mixed in are common shared utilities and the `contrastive` dojos. Here's what I'm envisioning for the dojos module:
  - A dedicated sub directory that maps similarly to the data_refinement/metrics directory and hide/ organize the bulk of these directories (and clearly illustrate the coupling with the data_refinement/metrics code). I'm not sure of the name, but maybe `dojos/dojos/*` is fine?
  - The `dojos/dojos/` directory is a top level module, that is comparable to the `dojos/contrastive` module. I see these two types of dojos, contrastive and regular? standard? decoder-head? (the name for these dojos is not clear to me) as the two main splits and we should represent that in our dojos module directory layout.
  - The dojos/dojos directory (Ok we've got to come up with a better name than that) should also separate the common infrastructure from the metrics mirror. So we'll want to separate out the loss, mods, generic, file_managers, etc from the scryfall, 17 lands, sts_gg etc. directories.
- **Other deck-derived dojos should use the holdout's deck split.**
  Contrastive dojos take each deck's split from
  `HoldoutSpec.deck_split_of`. Other data built from decks still splits
  its rows on its own, through parquet split files: the FaB
  hero-from-deck dojo, the held-out-deck-card metric
  (`src/data_refinement/metrics/generic/held_out_deck_card/`) and the StS2
  run metrics. A deck can be TRAIN for one and TEST for another, so
  deck-level results across dojos can't yet be read as transfer
  (`experiments/TODO.md`, "How deck splits interact across dojos").
- **Smarter game sampling for `RarityTierDojo`.** The MVP draws each TRAIN
  row by picking a game uniformly, then one of its rows
  (`file_managers/game_balanced_chunk_reader.py`). That repeats StS2's few
  hundred cards many times per pass and under-uses MTG's 35k. Options:
  a temperature between uniform and proportional, or weights by how much
  each game's rarity actually varies. VALIDATION and TEST are read in file
  order, unbalanced.
- **Train `RarityTierDojo` on OTHER rows.** They are dropped now: the label
  is mostly "this is an StS2 non-card", a shortcut to the card's game
  (`cross_game/rarity_tier_data_constructor.py`).
- **A harder rarity task.** With `rarity` masked, a Pokemon card's `name` and
  `subtypes` still show the ex / V / GX mechanic (about 13% of Pokemon rows,
  nearly all TIER_4). Add noise mods if the task proves too easy.
- **Contrastive batch building is slow on the CPU; find ways to speed it
  up.** Seen in experiment 2026-10-11_model_by_diet_r2
  (`analysis/zero_shot_contrastive.py`): scoring the 30 contrastive dojos
  on TEST (at most 1,024 examples each) took about 8-10 min per
  frozen encoder, 12 encoders, about 1.5-2 h in all. The GPU only ran the
  embedding head there (frozen text-encoder output was cached per card), so
  most of the time is probably building deck examples on the CPU.
  Training-side profiling is in experiment 2026-10-29_throughput_shakeout
  (py-spy). It led to the vectorized `clique_positive_mask` (14a101e) and
  the stream self-wait fix (f85006c). It found the remaining limit is
  per-card Python work on one core, about 0.15 ms per card, and that
  `OMP_NUM_THREADS=1` gave +34%.
  - **Build evaluation batches once and reuse them.** A capped
    TEST/VALIDATION pass is deterministic, so every encoder (and every
    training round's VALIDATION pass) rebuilds identical batches. Cache the built
    examples per dojo and split.
  - **Drop undealable decks once, not on every pass.** The same decks are
    skipped and logged on every pass ("Skipping deck ...: N known card(s),
    need M"; 255 lines in that run's log). Filter them when splits are
    assigned, or cache the result.
  - **Get batch building out of the GIL.** A prefetch worker thread
    exists (`hardware.prefetch_depth`), but it shares the GIL with the
    training thread, so a step costs about the batch build plus ~50 ms
    (throughput_shakeout, "Where the time goes"). Options: a
    process-based prefetch worker, or index-native batches. Single-card
    metric dojos over whole games are slower still: 0.9-2.3 s of wait per
    step, measured 2026-10-22 (`../training/ENV_SIZING.md`, "Training
    step"); profile their builders too.
- **A padded multi-group type.** Multi-group dojos still receive nested
  lists (`ModelEmbeddings`' second arm); their heads pack each group with
  `generic/group_batching.py`. A padded type (`(examples, groups,
  max_cards, d)` or groups flattened with an example index) would let the
  heads skip the per-card `from_nested` pack.
- **Bounded mod variants: follow-ups.** `variants:` is built for the
  three card-field mods (`mods/variant_seeds.py`, `{kind: ..., variants:
  N}`); every default is still unbounded (-1). Open:
  - **Turn it on.** Pick N per mod and put it in
    `augmentation_defaults.py`, and put `ShuffleKeysMod` back in the
    defaults once bounded. That changes what the model trains on, so it
    goes through experiment F (`experiments/TODO.md`), which can sweep N.
  - **Cache admission and eviction.** Chained bounded mods multiply a
    card's texts (field mask x key mask). Tune the tiers' slot policies
    (`encoder_model/feature_cache/slot_policy.py`) for the balance
    between noise and cache hits; the disk tier only writes during warm
    today, so modded texts are not kept across runs.
  - **Warm the modded corpus.** A bounded mod can list every variant of
    a card, so warm() could encode them before training (about 5 min per
    unit of N). Only if first-draw misses show up in a profile.
  - **Cost.** Seeding a `random.Random` per card is about 7 us; a keyed
    hash turned straight into a choice would be about 1 us, if a
    batch-building profile ever shows it.
- **More content style mods** (`mods/content_style_mods.py`).
  - *Wrap scalars:* put each scalar value in a one-element list
    (`"hp": 60` -> `"hp": [60]`), all or nothing like the others.
  - *Text formats:* write a card as YAML, CSV, XML or plain
    `key: value` text instead of JSON. A mod cannot do this alone: mods
    edit `raw_content` (a dict) and `serialize_card_to_json`
    (`src/data_refinement/card_chunking/card_text.py`) always writes JSON.
    Planned design: a `text_format` field on `GenericCard` (default JSON,
    ignored by equality and kept by `dataclasses.replace`, like
    `cacheable`) that a format mod sets and the serializer dispatches on.
    The feature cache keys on the text, so it needs no change. Possibly
    too hard a task early on (the model may learn formatting before card
    content); maybe pair it with passing raw tokens, not just the pooled
    vector, into the card embedding model.

## Nested masks for metric dojos (2026-12-20)

- [ ] Dojos that predict a nested field (Pokemon attack costs, Spire
  Codex upgrade costs, the FaB `back_face.name` deck mask) mask the
  whole top-level field today. Once the step planner's subtree masking
  exists (`plans/step_planner.md`), point them at the nested key.

## From archived plans (2026-12-18)

- **17lands slices.** A suite of per-slice dojos (per format, per set)
  and run-config selection of slices; then catalog keys for those dojos.
  Also set-level holdout as a split policy, grouping on the `set` column
  that row-stream slice files carry (count-table slices would need one
  slice per held-out set).
- **`DECK_MOD_GROUPS` entries** for new deck dojos as they land (the
  17lands slice dojos above, the StS2 per-floor picks).
- **Per-dojo mask tables (optional).** A mask dojo whose target is also a
  row of its game's mask table counts a no-op re-mask as a change
  (`gwent_one.faction_mask`, `spire_codex.color_mask`). Tally only, not
  training.
- **`MultiplayerPlacementMetric` has no dojo.** A placement dojo needs a
  ranking cell, so it may not be worth it.
- **Contrastive style ideas** (all six styles are built; candidate arms
  once the style comparison in `experiments/TODO.md` shows which help):
  - Missing card with k missing cards (multi-positive, SupCon-style).
  - Hard negatives for missing card and odd one out: candidates from
    decks of the same archetype or color, not random decks.
  - A swap detector: two slices of one deck, one with a card replaced;
    tell which is original.
  - **Copy counts.** No style asks how many copies a deck runs: missing
    card removes every copy, and the odd-one-out intruder is never a card
    the host deck holds. Count quality is a claim about winning, so it
    belongs to outcome-labelled full-deck dojos (17lands deck win rate,
    StS2 run outcomes, isotropic `copies_bought_distribution`). Softmax
    attention and mean pooling are proportion-sensitive more than
    count-sensitive (a count-aware or sum-pooled deck head is its own
    architecture experiment). Variants: *missing card, keep the other
    copies* (worth an arm: a flag on `MissingCardStyle`; risks a
    copy-matching shortcut); *odd one out, extra copy* (probably skip:
    weak labels unless a per-game typical count is defined).

- [ ] **The same card as its own negative (mixed steps).** Once a step
  mixes dojos and every instance row is in the contrastive negative pool
  (`plans/archive/step_program.md`), Bear-in-deck-A can be a negative of
  Bear-in-deck-B, which pushes a card away from itself. Likely minor;
  worth checking for very common cards (basic lands). The self-pairs
  dojo already pulls a card's contexts and mods together. Options, as a
  per-family switch: mask same-card pairs, count them as positives, or
  leave them as negatives. Set aside 2026-12-25 during the step-program
  design.
