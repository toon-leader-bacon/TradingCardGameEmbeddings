# resident

The resident dojo contract: what the resident trainer
(`../../training/resident/`) asks of a dojo whose every step is tensors
already on the device. A dojo decides which cards a step needs; the
trainer decides when and how many, assembles them, runs the model and
hands each dojo its slice of the embeddings back for its loss. A dojo
never sees another dojo's cards, and the trainer never sees a dojo's
task data. The contrastive dojos ([`contrastive/`](contrastive/README.md))
and the metric dojos ([`metric/`](metric/README.md)) implement it.

## Files

- `orders.py`: what a dojo hands the trainer.
  - `CardSegment(game, rows, chain, grouping, copies=None)`: one game's
    card rows (int64 on the device) under one mod chain (applied by
    `CardAssembler.assemble`) and one grouping, `Singletons()` or
    `Groups(sizes)` (consecutive runs of rows, host ints summing to the
    rows). `copies` (float32, each >= 1) is how many copies of its card
    a row stands for; None is all 1. A group never spans two segments.
    Shapes, dtypes and devices are checked from metadata.
  - `CardOrder(segments, examples, task)`: one step's (or one scoring
    batch's) request. Its `size` (the segments' rows) is the budget it
    was asked for, exactly; `examples` is the host count of real
    examples, for example-weighted scoring means; `task` is the dojo's
    own per-step data, opaque to the trainer.
  - `absent_segment(chunks, count)`: `count` absent cards (the game's
    Unknown sentinel row, no mods, each alone), which fill an order's
    unused positions. `CardAssembler` keeps Unknown rows at zero weight
    whatever a chain does. `padded_segments(chunks, segment, budget)`:
    a segment followed by the absent rows up to the budget;
    `filled_segments(chunks, segments, budget)` the same for several.
  - `StepDraws(host, device)`: a numpy generator for sizes and
    structure, a torch generator for which rows fill the positions and
    for the mods.
  - `DojoLoss(value, baseline)`: device scalars; the baseline is
    detached and > 0.
- `dojo_chains.py`: `DojoChains(task, train)`, a dojo's segment chains
  (`CardSegment.chain`, a `StagedChain`,
  `../../utils/chunk_mods/staged_chain.py`), built once:
  VALIDATION and TEST run the task chain (code-built); `train` maps
  each game the dojo reads to its TRAIN chain (composed by
  `DojoBuildContext.dojo_chains`; a dojo reading no game is a
  `ValueError`). `chain_for(game, split)` (a game the dojo does not
  read is a `ValueError` naming the games it does) and
  `most_added_slots` (the widest TRAIN chain).
- `planned_dojo.py`: the planned dojo contract, a dojo the step
  planner (`../../utils/step_planning/`) lays out. `PlannedDojo[TaskT,
  DraftT]` (runtime checkable): `drafter(chains, seed)` (its host half
  over `ChainIndices`, its chain-table entry per (game, split), and the
  run's seed), `drafter_view()` (`DrafterView`: per split the resident
  example ids, None when not a slice), `device_task(draft)` (the host
  task data on the device under the residency now) and
  `task_loss(embeddings, task)` (one embedding per bay row, padding
  included). `DrafterView.ids_of(split, count)` gives a split's resident
  ids (every id of the count when not a slice). `StepDrafter[DrawT, DraftT]`, host data only:
  `bounds`, `min_rows_per_example` (the planner peeks `B_max //` it),
  `max_rows_per_example`, `training_cursor(view, window)` (endless
  passes, refused with no TRAIN example), `scoring_pass(view, split,
  pass_examples, generator)` (one pass, window `SCORING_WINDOW`), and
  `write_task(candidates, kept, limits)` (the kept prefix's task data,
  laid out as the bay holds its cards). Task data is a host value copied
  by `device_task`; fixed task buffers come with the threaded runway.
  Metric and contrastive dojos are planned (every catalog kind); a
  planned dojo also keeps its `ResidentDojo` steps until the old path
  is deleted.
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
- `resident_dojo.py`: `ResidentDojo[TaskT]`, the Protocol:
  `train_order(budget, draws)`, `scoring_orders(split, budget,
  max_examples, draws)` (from the split's resident examples; draws fixed
  per run seed, dojo and split, so every round scores the same inputs),
  `loss(embeddings, order)`,
  `head()` (one module for life, or None), `reset_head()` (in place;
  nothing when headless), `deck_sources()` (the shared deck tables it
  reads, `../tensor_tables/`: each a StageManager unit of its own,
  resident whenever the dojo is), `footprint()` (`ResidentFootprint`:
  its own TRAIN, VALIDATION and TEST table bytes and head parameters,
  from shapes; never the deck tables; `table_bytes(part)`),
  `move_to(tier, parts, slices=NO_SLICES)` (`PartSlices`: a table part
  in `slices` moves as an `ExampleSlice` of its examples; that split's
  orders then draw from the slice alone), `slice_bytes(part,
  example_slice)`, `chains()` (its `DojoChains`; assembly refuses a
  TRAIN chain that can add more chunks to a card than the run's
  `extra_slots`), `example_count(split)` (whole,
  whatever slice is resident) and
  `card_rows_used(split)` (per game, the rows its task data covers; what
  derived dojos leave out). `require_scoring_request(split,
  max_examples)` is the check every `scoring_orders` makes first.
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
  `SplitIds`, one int64 table per split with a uniform draw;
  `drawn_positions`, the uniform with-replacement draw. Shared by the
  contrastive positive sources and the metric dojos' labels.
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
  - `DojoBuildContext(tables, card_snapshots, extra_slots,
    regression_loss, holdout, mod_context, chains, deck_tables,
    table_store, embedding_dim, covered_rows=None, teachers=None,
    shared_suites=NO_SHARED_SUITES)`: the
    run's X and card snapshots, the
    assembler's free slots, the run's regression loss and holdout, what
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
    assembly). `dojo_chains(spec, task, masked_keys=None, *, planned=False)` builds a
    dojo's `DojoChains`:
    per game the spec reads, the task chain then, stage by stage, its
    named augmentation chain (if any) and, when the spec
    `takes_shared_augmentations`, that game's suite and the every-card
    suite (so an augmentation's borrowing, stage 1, runs before a
    task's mask, stage 2), every chain at the spec's `base_depth`. A
    masked-field dojo at depth 0 (whole cards) is refused (its fields'
    nearest held ancestor is the root: the mask would hide the card);
    any other dojo at depth 0 may run vector mods only, since a whole
    card has no field pointers to edit, unless it is `planned=True`
    (`MetricDojoSpec` passes it: the planner opens pointers as the tree
    allows). A TRAIN chain holds at
    most one `ExpandFields` across its sources (the error names them)
    and a task none (task chains run on every split); its
    `ExpandFields` skips `masked_keys`, the task's fixed-key masked
    keys (a masked-field dojo's, passed by `MetricDojoSpec`);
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
- **Sizes on the host:** every size in an order comes from a host
  generator or host arrays; only which rows fill the positions may be
  drawn on the device. No device value is read while building an order.
- **Residency:** a built dojo's parts start in host memory; the
  StageManager moves them. A head keeps its `Parameter` objects for life
  (moves and resets change their data in place), so the optimizer
  registered over them stays bound.
