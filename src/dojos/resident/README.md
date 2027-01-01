# resident

The resident dojo contract: what the resident trainer
(`../../training/resident/`) asks of a dojo whose every step is tensors
already on the device. A dojo's drafter decides which cards a step
needs; the step planner (`../../utils/step_planning/`) lays them into a
bay of `B_max` cards; the trainer decides when, assembles the bay, runs
the model and hands the dojo the step's embeddings back for its loss. A dojo
never sees another dojo's cards, and the trainer never sees a dojo's
task data. The contrastive dojos ([`contrastive/`](contrastive/README.md))
and the metric dojos ([`metric/`](metric/README.md)) implement it.

## Files

- `dojo_loss.py`: `DojoLoss(value, baseline)`: device scalars; the
  baseline is detached and >= 0 (0 when the step has nothing to
  compare; the trainer floors it).
- `dojo_chains.py`: `DojoChains(task, train)`, a dojo's segment chains
  (each a `StagedChain`, `../../utils/chunk_mods/staged_chain.py`;
  the run's chain table numbers them), built once:
  VALIDATION and TEST run the task chain (code-built); `train` maps
  each game the dojo reads to its TRAIN chain (composed by
  `DojoBuildContext.dojo_chains`; a dojo reading no game is a
  `ValueError`). `chain_for(game, split)` (a game the dojo does not
  read is a `ValueError` naming the games it does).
- `planned_dojo.py`: the planned dojo contract, a dojo the step
  planner (`../../utils/step_planning/`) lays out. `PlannedDojo[TaskT,
  DraftT]`: `drafter(chains, seed)` (its host half
  over `ChainIndices`, its chain-table entry per (game, split), and the
  run's seed), `drafter_view()` (`DrafterView`: per split the resident
  example ids, None when not a slice), `device_task(draft, copier)`
  (the host task data on the device under the residency now, every
  array through the step's `TaskCopier`) and
  `task_loss(embeddings, task)` (one embedding per bay row, padding
  included). `DrafterView.ids_of(split, count)` gives a split's resident
  ids (every id of the count when not a slice); `scoring_ids(split,
  count, pass_examples, generator)` a scoring pass's: the generator's
  permutation of them cut at `pass_examples` (TRAIN and `pass_examples
  < 1` refused). `StepDrafter[DrawT, DraftT]`, host data only:
  `bounds`, `min_rows_per_example` (the planner peeks `B_max //` it),
  `max_rows_per_example`, `training_cursor(view, window)` (endless
  passes, refused with no TRAIN example), `scoring_pass(view, split,
  pass_examples, generator)` (one pass, window `SCORING_WINDOW`), and
  `write_task(candidates, kept, limits)` (the kept prefix's task data,
  laid out as the bay holds its cards). Task data is a host value that
  `device_task` hands to the copier (`src/utils/task_staging.py`: on a
  GPU a pinned slot of the run's ring, copied non-blocking), and no task
  shape depends on device values, so a training step needs no host sync
  (`tests/dojos/resident/test_sync_free_tasks.py`, one case per kind
  behind a GPU sleep).
- `head_shapes.py`: `HeadShape(grader, reduction, parameters,
  settings, answer_shape, answer_dtype, scoped)`, what makes dojo heads
  one head bank (`plans/archive/step_program.md`): the grader and reduction
  class names, every head parameter's name and shape (`of_head` reads
  them off the module, so a context, a skip vector, a pooling query and
  the hidden width all count), the settings that change grading without
  a parameter (a readout's `settings()`: a regression's `loss`), and the
  lessons' answer layout. `name` (every field, `|`-separated) keys the
  step's lesson block; `budget(count, reads)` is its `LessonBudget`
  (R is the block's, sized to the most its dojos read: not part of the
  shape).
- `example_feed.py`: what step composers draw dojo examples from.
  `LessonWriter[DraftT]` (`head_shape`, `reads`: the dojo's R,
  `lessons_of(draft, added, step, head_index)`: one lesson per kept
  example, as wide as the step's block). `ExampleFeed` (`dojos`,
  `on_window(FeedWindow(window, views))`, `draw(dojo, builder, limit,
  seeds, ceiling=None) -> int`, `serves(dojo)`, `serve_from_step(dojo, builder,
  limit, per_card, seeds) -> int`, `advance(manifest)`) and
  `DrafterFeed(dojo, drafter, writer, head_index, server=None,
  quota=None)`, one dojo over today's drafter (a server of another head
  shape than the writer's is refused; `quota`: its member name in a
  merged bank's block, its own head shape's): `draw` peeks at
  most limit examples (and no more than the room's cards, within an
  optional `StepLimits` ceiling on this add's cards and slots (a mixed
  step's share), and the block's lessons left, capped by its quota's),
  adds them through the `StepBuilder`, writes
  the drafter's task for those kept and adds their lessons; a
  `BudgetFull` add draws 0, a missing block is a KeyError (`EVERY_EXAMPLE`
  is the limit that takes all the room fits). The TRAIN cursor
  moves only in `advance`, by the manifest's draws, which must hold the
  feed's pending add itself. Scoring: `scoring_cursor(view, split,
  pass_examples, generator)` is the drafter's scoring pass, and
  `draw_scored(builder, cursor, seeds)` draws from it as `draw` does,
  moving that cursor past the kept examples at once (no manifest
  waited for; the TRAIN cursor stays). One draw per dojo per builder; a draw into
  another builder forgets one dropped unfinished, and refuses after a
  finished step not yet advanced past. A draw that raises leaves its
  builder unusable. `serve_from_step` (TRAIN steps only; a feed without
  a server refuses) picks through the window's card index
  (`serve_picks`) over the builder's cards, never a hidden card nor any
  place of a card the dojo drew this step, within the block's lessons
  left, and adds them with `add_served_lessons`: no cursor moves.
- `card_examples.py`: serving from the step. `CardExampleIndex.of(codes,
  example_ids)` keys a window's examples by their card's code
  (`matches(codes)`: every (query, example) pair). `serve_picks(index,
  codes, excluded, limit, per_card, rng) -> ServedPicks(example_ids,
  card_indices)`: each distinct card at its first readable place serves
  at most `per_card` of its examples (the popularity cap), at most
  `limit` in all, in step card order. `CardServer` (`head_shape`,
  `card_index(view)`, `served_lessons(picks, step, head_index)`) is what
  a dojo offers a feed; single-card metric dojos without masked fields
  serve (`metric/metric_serving.py`). A served card went through the
  adding dojo's chains, so its fields may be masked or jittered for
  that dojo: a harder example, never a leak.
- `head_banks.py`: `HeadBank`, one head shape's heads stacked
  (`plans/archive/step_program.md`). `of_heads(shape, {dojo: module})` stacks
  each parameter and buffer by its dotted name into `[heads, ...]`
  (a head of another shape is a `ValueError`); `head_index(dojo)`,
  `parameter_of(name)`, `constant_of(name)`, `has_parameter(name)`;
  `reset_head(dojo)` redraws one row from its template's submodules'
  `reset_parameters` (optimizer state is build step 4's), the template's
  parameters in the row's leading corner, zero past it (`corner_padded`).
  `of_constants(shape, {dojo: constants})` builds a headless bank
  (buffers only: a contrastive dojo's temperature); `of_rows(shape,
  parameters, constants, templates)` stacks per-dojo rows already
  shaped for the bank, each dojo its own template (a padded bank:
  `metric/padded_heads.py`). `HeadBanks(banks)` keys
  them by `shape.name` (`bank_of`; two of one shape are refused).
- `graders.py`: what graders share. `Grader.grade(bank, lessons,
  embeddings, batch) -> DojoTallies(values, baselines, weights,
  finite)`, each `[heads]`: per-dojo means. `unit_vectors(embeddings,
  batch, reads, heads, pooling)` reads flat reads: card rows, deck
  reads pooled (the mean through `index_add`, or `UnitPooling.queries`
  per read as a dense softmax over the step's cards), the placeholder
  for `EMPTY_UNIT_READ`, zeros for -1. `block_units` is the rectangular
  block's opt-in gather. `tallies_of(heads, values, baselines, weights,
  head_count)` sums lessons per head (padding, head -1, to a dropped
  spare row), divides by the weights, floors baselines at 0, and flags
  each head's finiteness.
- `grader_registry.py`: `grader_of(shape)`, the one place a shape's
  grader and reduction class names are matched (metric readouts and
  contrastive objectives) (`UnknownGrader` for an
  unknown one, or a regression loss setting outside
  `RegressionLossKind`).
- `lesson_scopes.py`: which lessons a scoped grader compares.
  `LessonScope` (`step`, the default; `game`; `dojo`: a contrastive
  dojo's `scope:`), `ScopeKind` and `ScopeKey` (`of(scope, dojo=,
  game=)`; `of_teacher(teacher, game)`, a teacher-KL dojo's forced
  scope), and `ScopeNumbering.id_of(key)` (`STEP_KEY` is `STEP_SCOPE`
  0, other keys numbered on first sight in assembly's dojo order). Every
  dojo's `lesson_writer(scopes)` takes the run's numbering, so assembly
  builds writers alike for both kinds.
- `pass_cursor.py`: the drafters' shared `ExampleCursor`.
  `PassPlan(length, block_size, block_of)`: every pass's examples, drawn
  in blocks, block `(window, pass, block)` a pure function of its place;
  `PassPlan.whole(order)` is one pass of one given block (a scoring
  pass). `PassCursor(plan, window, candidates_of, *, ends)` walks it:
  endless passes (TRAIN) or one (`ends`, scoring). A peek hands
  `candidates_of` the next examples as block slices (the `PassPart`
  protocol: `example_count`, `sliced`), always at least one: a
  zero-length slice once ended or for an empty pass, so a part keeps
  its layout's shape. Blocks are drawn once and cached by (pass, block);
  `advance(used)` moves past used examples of the last peek and drops
  blocks behind the position; `rewind` refuses another window's state,
  and a rewound cursor peeks the same examples (a dropped block is drawn
  again, alike). `place_generator(seed, name, *place)` is the numpy
  generator of a place.
- `resident_dojo.py`: `ResidentDojo[TaskT, DraftT]`, the Protocol: a
  `PlannedDojo` (its steps and scoring passes planned; a scoring pass's
  draws fixed per run seed, dojo and split, so every round scores the
  same inputs; `name` from it) with `holdout`,
  `head()` (one module for life, or None), `reset_head()` (in place;
  nothing when headless), `deck_sources()` (the shared deck tables it
  reads, `../tensor_tables/`: each a StageManager unit of its own,
  resident whenever the dojo is), `footprint()` (`ResidentFootprint`:
  its own TRAIN, VALIDATION and TEST table bytes and head parameters,
  from shapes; never the deck tables; `table_bytes(part)`),
  `move_to(tier, parts, slices=NO_SLICES)` (`PartSlices`: a table part
  in `slices` moves as an `ExampleSlice` of its examples; that split's
  cursors, built over the next `drafter_view()`, then draw from the
  slice alone), `slice_bytes(part,
  example_slice)`, `chains()` (its `DojoChains`; run assembly
  refuses a dojo whose smallest step, at its chains' widest card, cannot
  fit the run's slot budget), `example_count(split)` (whole,
  whatever slice is resident) and
  `card_rows_used(split)` (per game, the rows its task data covers; what
  derived dojos leave out). Metric and contrastive dojos implement it
  (every catalog kind).
- `split_tensors.py`: `SplitTensors(host, device, slicer)`, a dojo's own
  per-split tables (one NamedTuple of tensors per split), pinned on the
  host for life and moved by `DojoPart` (`DojoPart.table_split`). Any
  split may be resident as a slice of its fixed order
  (`example_order.py`), gathered by the tables' slicer
  (`table_slicers.py`). Moving to another slice drops the old device
  copy first (the peak is the larger, never the sum); a slice of every
  example counts as whole; a slice the move cannot use (to PINNED, of
  HEAD, of a part not moving) is refused. `resident_ids` and
  `resident_rows(split, ids)` map ids into the resident slice;
  `example_count` and `slice_bytes` size it.
  `SplitIds`, one int64 table per split, sliced and moved alike
  (`resident_ids`, `count`). Shared by the contrastive positive sources
  and the metric dojos' labels.
- `example_order.py`: `example_order(split, count)`, a split's fixed
  order (a permutation seeded by the split and count alone: dojos with
  the same example list slice alike, and the run seed never changes a
  slice), and `slice_ids(order, example_slice)`, a slice's ids
  ascending.
- `table_slicers.py`: `TableSlicer` (Strategy) cuts one split's tables to
  some examples (`require_shaped`, `example_count`, `sliced`,
  `sliced_bytes`); `RowSlicer(per_example)` gathers named per-example
  fields (checked against the tables at construction) and keeps per-card
  ones whole. Teacher neighbour lists bring `NeighbourSlicer`.
- `dojo_building.py`: what a dojo is built from.
  - `DojoBuildContext(tables, card_snapshots,
    regression_loss, holdout, mod_context, chains, deck_tables,
    table_store, embedding_dim, covered_rows=None, teachers=None,
    shared_suites=NO_SHARED_SUITES, metric_heads=DEFAULT_METRIC_HEADS)`:
    the run's X and card snapshots, the run's regression loss, metric head
    capacities (`metric/head_capacity.py`) and holdout, what
    chunk mods build against, the config's named `chunk_mods:` chains,
    the run's `DeckTables` (a dojo asks it for every deck source it
    reads while it is built, and reports them in `deck_sources()`), and
    the run's `TableStore` (`../tensor_tables/README.md`), where a dojo
    keeps tables of its own between runs. `embedding_dim` is the
    model's card embedding width (heads are built over it); `tensorizer`
    (built on first use) is the run's metric `Tensorizer`.
    `covered_rows` (per
    game and split, host bool over the game's card rows) is set only
    for derived dojos (misfits), built after the others. `teachers`
    (a `TeacherShelf`, None when the config has no `teachers:` section)
    gives a teacher neighbour dojo the views of a named run teacher.
    `shared_suites` are the run's game and every-card suites
    (`../../utils/chunk_mods/shared_suites.py`, built by run
    assembly). `dojo_chains(spec, task)` builds a
    dojo's `DojoChains`:
    per game the spec reads, the task chain then, stage by stage, its
    named augmentation chain (if any) and, when the spec
    `takes_shared_augmentations`, that game's suite and the every-card
    suite (so an augmentation's borrowing, stage 1, runs before a
    task's mask, stage 2), every chain at the spec's `base_depth`. A
    dojo at depth 0 (whole cards) whose task certainly masks a key in
    one of its games (`task.certainly_masked_keys`, a masked-field
    dojo's fields) is refused (the key's nearest held ancestor is the
    root: the mask would hide the card on every example); a random task
    mask, and any other mod, may run at depth 0 (the planner opens
    pointers as the tree allows). A TRAIN chain holds at
    most one `ExpandFields` across its sources (the error names them)
    and a task none (task chains run on every split); its
    `ExpandFields` skips the keys the task certainly masks (read from the
    task alone: augmentation and suite masks are random per card);
    `named_chain(dojo, name)` builds one named chain (an augmentation,
    or a self-pair dojo's variants); `built_chain(dojo, specs)` builds a
    dojo's own specs (a metric dojo's masked fields). Every chain is a
    `StagedChain`. An unknown or unbuildable chain, or one out of stage
    order, is a `ValueError` naming the dojo.
  - `TeacherShelf`: `teachers_of(name, game)` -> each student split's
    `Teacher` (`../../teacher/`); training implements it
    (`RunTeachers`), so the dojos name a teacher and never open the decks
    it counts.
  - `ResidentDojoSpec`, the Protocol a kind's parsed config entry keeps:
    `name`, `games` (the run builds X for their union), `derived`,
    `augmentation`, `takes_shared_augmentations` (False:
    `shared_augmentations: off` in its entry), `base_depth` (a
    `FrontierDepth`, `FIELD_DEPTH` by default), `head_reset` and
    `built(context)`.
- `stage_tier.py`: `StageTier` (`DEVICE`, `PINNED`) and `DojoPart`
  (`TRAIN_TABLES`, `VALIDATION_TABLES`, `TEST_TABLES`, `HEAD`), the
  units a dojo moves; `table_split` names a table part's split (None for
  `HEAD`); `ExampleSlice(start,
  stop)`, a range of a split's fixed example order
  (`require_within(count)` checks it); `PartSlices` (part to slice) and
  `NO_SLICES`, a move's slices.
- `head_reset_policy.py`: `HeadResetPolicy` (Strategy) with
  `resets_now(round_index, newly_saturated)`: `NeverReset`,
  `ResetEveryRounds(every)` (after rounds `every - 1`, `2 * every - 1`,
  ... of a phase) and `ResetOnSaturation` (on the round the dojo turns
  SATURATED, not again while it stays so).

## Rules every resident dojo keeps

- **Card visibility:** per split, only card rows whose tier is in
  `holdout.visible_tiers(split)`; anchors (the card an example is about)
  from the split's own tier. Nothing leaks from a higher tier (TEST
  above VALIDATION above TRAIN) into a lower one.
- **Sizes on the host:** every size and row of a step comes from a host
  generator or host arrays (the drafter's); the device only draws the
  vector mods' values. No device value is read while planning a step.
- **Residency:** a built dojo's parts start in host memory; the
  StageManager moves them. A head keeps its `Parameter` objects for life
  (moves and resets change their data in place), so the optimizer
  registered over them stays bound.
