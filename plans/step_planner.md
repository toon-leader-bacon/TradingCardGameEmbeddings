# Step planner (draft, 2026-12-18)

Builds on `archive/chunk_forest.md` (steps 1-2, built): its chunk
forest (the host shape tables priced here) and its three mod stages (stage 1, the
size-changing mods, runs here on the host). In the card routing vision
(`batch_routing_vision.md`: pick, embed, route) this is "pick" at the
step level.

## Summary: how batch planning works (end state, with `packed_slots.md`)

Every training step has a fixed slot budget (`P_max` chunk pointers,
the one batch-size knob) and a card ceiling (`B_max`), so the GPU always
sees the same tensor shapes and one compiled graph serves the whole
run. A planner thread on the CPU works a couple of steps ahead of the
GPU. It pulls the next block of examples from the scheduled dojo's
cursor and prices each card's chunk count with precomputed tree tables:
base depth, plus borrowed and filled chunks (mandatory), plus optional
`ExpandFields` expansion. It then fills the budget in three passes:
whole examples up to `(1 - r)` of the slots, randomly prioritized
expansions into the reserve `r` (and any other room the first pass
left), and a top-up of unexpanded examples into whatever is left. Examples it didn't use go back to the cursor for
the next step. Still on the CPU, it builds the final chunk pointers
(stage 1, the size-changing mods), applies masking and dropping to
pointers and weights (stage 2, the pointer mods), and chooses which
slots each vector mod will touch (stage 3's selections). It writes all
of this into a pinned buffer of fixed size (tens to hundreds of
kilobytes, set by `P_max` and `B_max`). The GPU copies that buffer, fetches the
vectors from X, applies the vector edits to the chosen slots, pools
each card's slots into one embedding, and runs the head and the dojo's
loss. A one-time probe step at assembly checks that a full step fits in
VRAM, and the logs show slots used, leftover slots and refused
expansions, so `P_max` and `r` can be tuned from evidence.

This plan builds the first, padded version (`[B_max, W_max]` buffers),
with every dojo, round scoring and the final check on it ("One path");
`packed_slots.md` packs the slots and makes `P_max` bind.

## Role

One component, run on the host ahead of the GPU, turns a request
"dojo D trains step t" into a step plan: exactly which examples, which
cards, and which chunk ids fill each card's slots, inside fixed limits.
It owns every size and pointer decision of a step: stage 1, stage 2
and the stage-3 selections run here. The GPU only copies, gathers,
applies the vector edits to the slots chosen for them, and runs the
model. Every dojo (metric and contrastive), round scoring and the final
check go through it; there is no second path ("One path").

It is not the StageManager, and it never reads it. The StageManager
decides what lives on the device (windows of dojos and data slices,
changing over minutes); the training thread decides which dojo trains
each step (the round schedule) and sends the planner requests; the
planner decides what one step holds.

## Current contracts replaced or extended (cited)

- `ResidentDojo.train_order(budget: int, draws: StepDraws) ->
  CardOrder[TaskT]` fills exactly `budget` card rows;
  `scoring_orders(split, budget, max_examples, draws) ->
  Iterator[CardOrder[TaskT]]` scores a fixed permutation of the split's
  resident examples, cut at `max_examples`
  (`src/dojos/resident/resident_dojo.py`, `metric/metric_dojo.py`).
- `CardOrder(segments, examples, task)`, `CardSegment(game, rows int64
  [n] on the device, chain, grouping, copies=None)` (copies on the rows'
  device), `Groups(sizes)`, `Singletons()`, `StepDraws(host:
  np.random.Generator, device: torch.Generator)`
  (`src/dojos/resident/orders.py`). Losses read `CardOrder.task`;
  contrastive styles also build their tasks from `segment.rows`
  (`single_card_style.py`, `pair_objectives.py`).
- `OrderComposer(assembler)` pads every segment to the run-wide
  `chunk_width`, copies group ids host to device, and composes one
  batch; `require_fills` keeps one batch shape per run, so one compiled
  graph serves every step (`order_composition.py`).
  `TrainingStep.take(...)` runs one step with no device read
  (`src/training/resident/`, README).
- Two kinds of scoring: dojo scoring (`scoring.py`, `SplitScorer`, draws
  from `scoring_draws(run seed, dojo, split)`) runs each dojo's
  `scoring_orders`; round scoring (`round_scoring.py`, the encoder
  suite) and the final check compose device-row `CardSegment`s with no
  mods.
- `StageManager.record_step(dojo, examples)` and `set_candidates(...)`
  return the window they decide without entering it, and
  `enter_training(window)` enters that decision (built, build step 1;
  `src/training/resident/README.md`); `open_phase` decides and enters
  the phase's first window; `RoundValidation` calls
  `enter(validation_window)` per sweep cut, then
  `enter(stage.training_window)` (`stage_manager.py`,
  `round_validation.py`). `enter` moves slices; `move_to` changes a
  dojo's resident ids.
- The round schedule is drawn on the training thread
  (`draw_round_schedule(..., _schedule_rng)`, `resident_trainer.py`)
  and redrawn when a window changes; `step_attempts` counts per phase,
  and a failed step is not retried (the next attempt is a new index).
- `MetricDojo` draws candidates on the host, lays out only the prefix
  that fits by precomputed per-example row bounds (`_row_bounds_of`),
  and sorts kept ids by game; its labels are pinned on the host, its
  example tables are plain numpy. Contrastive dojos draw an exact group
  count per step (`groups_for(budget, k)`, `contrastive_dojo.py`). CSR
  helpers exist (`contrastive/host_spans.py`,
  `distinct_draws.padded_spans`).
- Round scorers declare their fixed device bytes to the StageManager
  (`fixed_bytes`, `round_scoring.py`).
- `TransferStream` (`transfer_stream.py`): `InlineStream` for CPU runs
  and tests; `SideStream.copying` waits for all queued compute first and
  times each copy until round end. Built for slice moves, not per-step
  copies.

## Limits

```python
@dataclass(frozen=True)
class StepLimits:
    max_cards: int   # B_max: card rows per step; replaces TrainerSettings.budget
    max_width: int   # W_max: slots per card
    max_slots: int   # P_max: slots per step, as the reader sees them
```

The GPU always sees `[B_max, W_max]` buffers; a step that fills less
carries padding (weight 0, absent cards). With this padded layout:

- `P_max` must equal `B_max x W_max` (refused otherwise); it binds once
  a packed layout or reader buckets exist (neither is in this plan).
- `W_max` is the one source of the step width (one graph per run); it
  replaces `OrderComposer.chunk_width`'s derivation from `C_max +
  extra_slots`. The width clamp and its assembly check (below) keep
  every card within it.
- The cut is by card rows only, and a step's rows are bounded by the
  drafter's own row bounds (below). The planner peeks `B_max //
  min_rows_per_example` examples, so when examples carry more rows the
  row cut drops the tail of the peek; those examples go back to the
  cursor and lead the next step. The cut machinery is built
  now so the packed layout only changes pricing.

`packed_slots.md` (after this plan) replaces the padded layout with one
packed list of `P_max` slots and makes `P_max` the one batch-size knob:
examples up to a reserve, `ExpandFields` expansions into the reserve,
then a top-up of examples. It removes `W_max` and the width clamp,
keeps `B_max` as a card capacity, replaces `StepBuffers`' step part
with packed arrays, and adds a VRAM probe step at assembly. Everything below is the padded
first version.

`W_max` is a config value, set high enough that the clamp below is
rare. Starting value from the measured forest
(`experiments/2026-12-19_chunk_forest_shape`, max p99.9 width over games, Dominion
excluded, rounded up to a power of two): 32 at base depth 1 (p99.9 20,
Digimon) and 64 at full expansion (p99.9 35, one Slay the Spire 2 card;
26 without it). Neither clamps any card of today's binders.

**Width clamp.** A card whose stage-1 decisions would pass `W_max`
loses its expansion choices (it stays at its base depth); no example is
cut for width, so wide cards are not trained less. Clamped cards are
counted per log window (`StepFill`), so a `W_max` set too low shows.
Sound because no later stage-1 mod's added count depends on
ExpandFields' choices (BorrowChunks draws its count alone;
AbsentKeyFill counts a key present when it or a descendant is there,
whatever the depth). The run is refused at assembly if a card at its
chain's base depth plus the chain's maximum stage-1 additions (BorrowChunks' high plus the
fill's key count) passes `W_max`.

## The dojo / planner split

A planned dojo's TRAIN step becomes four calls:

1. The planner peeks the dojo's example cursor (below): the next
   examples in use order, enough to reach `B_max` cards by the drafter's
   row bounds.
2. The planner prices them, keeps the longest prefix within the limits,
   and runs stage 1 on the kept cards.
3. The drafter writes its task data for the kept prefix (a host draft;
   `device_task` stages it through the run's pinned task slots).
4. The cursor advances by the kept count. Examples peeked but not kept
   come first on the next step, so no drawn example is thrown away and a
   pass over the resident examples uses each one exactly once.

A prefix never splits an example, and the dojo receives whole examples
in cursor order. Each drafter states its `bounds` (`ExampleBounds`:
`min_examples` and `max_examples`) once: 1 and None (as many as fit) for metric dojos; for
a contrastive dojo, its group count G, set in config as fixed
(`min_examples = max_examples = G`, today's behaviour and the default)
or a minimum (`min_examples = G`, `max_examples = None`; the loss scale
then varies per step). They reach the planner on the candidates
(`Candidates.bounds`), and the planner's cut respects both (the padded
cut here; `packed_slots.md`'s `SlotBudgetPolicy` later). The lower bound
holds only when the peek returned at least `min_examples`: the last
batch of a scoring pass may hold fewer (today's "the last one fewer",
`ContrastiveDojo.scoring_orders`), and is admitted as it is. Under the padded layout an example's row count
bounds its cost, so the check is exact and made at assembly; a packed
layout would reopen it.

### Planned dojos

Built for metric dojos (slice 2f) in the form its build-order entry
records: `drafter(chains, seed)`, `StepDrafter[DrawT, DraftT]` and
`write_task` returning the host task data, staged by `device_task`
through the step's `TaskCopier` (3c). Every dojo satisfies `PlannedDojo`. It replaces `ResidentDojo`'s step
interface (`train_order`, `scoring_orders`), which build step 2 deletes;
the rest of `ResidentDojo` (what the StageManager reads: footprint,
slices, moves) stays.

```python
class PlannedDojo(Protocol[TaskT, DrawT]):
    def drafter(self) -> StepDrafter[DrawT]: ...
    def task_buffers(self, limits: StepLimits) -> TaskBuffers: ...           # pinned host, one set per bay
    def device_task_buffers(self, limits: StepLimits) -> DeviceTaskBuffers: ...  # two sets (ping-pong)
    def device_task(self, host: TaskView, device: DeviceTaskBuffers) -> TaskT:
        """On the compute stream: expand compact task data copied to the
        device (contrastive [n, n] masks are derived here, never shipped)."""

class StepDrafter(Protocol[DrawT]):
    """A dojo's host half: holds only host data (numpy, pinned host
    copies; never a device tensor, a head, or draws.device). Picklable."""
    bounds: ExampleBounds         # per step; max == min for fixed G (the one source;
                                  # cursors copy it onto Candidates.bounds)
    min_rows_per_example: int     # >= 1; the planner peeks B_max // this many examples
    max_rows_per_example: int     # for the assembly checks
    def training_cursor(self, view: DrafterView, window: int) -> ExampleCursor[DrawT]:
        """A new TRAIN cursor over a training window's resident view,
        at pass 0. The cursor holds the view it was built over, so no
        later view (a validation cut) changes it."""
    def write_task(self, candidates: Candidates[DrawT], kept: int,
                   into: TaskBuffers) -> TaskLengths: ...
    def scoring_pass(self, view: DrafterView, split: Split, pass_examples: int,
                     generator: np.random.Generator) -> ExampleCursor[DrawT]:
        """One scoring pass over the split's resident examples: a fixed
        permutation drawn once from generator, cut at pass_examples (the
        whole pass's length, not a per-step bound); the
        cursor ends with the pass."""
```

`TaskBuffers`, `TaskLengths`, `TaskView`, `DeviceTaskBuffers` and
`DrafterView` are skeleton detail; a metric task needs only length
fields for its variable id arrays.

### Example cursors

A dojo yields examples on request through a cursor; the planner pulls
in blocks (one peek per step, never one call per card).

```python
@dataclass(frozen=True)
class CursorState:
    window: int        # the window number whose resident examples it walks
    pass_index: int
    position: int      # the next unused example in the pass's order

class ExampleCursor(Protocol[DrawT]):
    """A dojo's examples in use order: passes over the resident
    examples, each pass a permutation seeded by (run seed, dojo, window,
    pass index); the window number is run-wide, never reset at a
    phase, so no two phases replay a permutation. An example's content (its rows, drawn positives, task
    data) depends only on the cursor's seed and the example's place, so
    re-peeking after a rewind gives the same examples."""
    def peek(self, max_examples: int) -> Candidates[DrawT]:
        """The next max_examples examples without advancing; a training
        cursor crosses into the next pass, a scoring cursor returns fewer
        at its end (none once ended)."""
    def advance(self, used: int) -> None:
        """Move past the first used examples of the last peek."""
    def position(self) -> CursorState: ...
    def rewind(self, state: CursorState) -> None: ...
```

A drafter keeps no current view: each cursor is built over the view it
is given, so a validation sweep (a scoring pass over a cut's view)
never touches a training cursor's view or position. `rewind` refuses a
`CursorState` whose `window` is not the cursor's own.

Per-example random content is drawn by place, vectorized (a
counter-based draw keyed by pass and position, so a block is a fixed
number of array operations); the draw function is skeleton detail.
Training and dojo scoring use the same protocol.

A cursor is the seam for several dojos per step: a budget split
Strategy pulls from several cursors in a ratio (see "Not in this
plan").

The training thread keeps its own drafter instance (scoring and the
inline runway use it); a thread or process runway holds another.
Drafters keep no view; `Runway.send_views` builds the planner side's
new training cursors, and scoring passes are given their view by the
training thread.

### Candidates

```python
@dataclass(frozen=True)
class CandidateSegment:
    """One game's candidate cards under one chain, example-major."""
    game: GameId
    rows: np.ndarray            # int64 [n], host; card snapshot rows
    absent: np.ndarray          # bool [n]; Unknown or padding cards (skip stage 1)
    example_offsets: np.ndarray # int64 [m + 1]; example i is rows[o[i]:o[i+1]] (may be empty)
    group_sizes: np.ndarray     # int64 [g]; consecutive groups, none spans two examples
    copies: np.ndarray | None   # float32 [n], each >= 1; None is all 1
    chain_index: int            # index into the run's composed chain table

@dataclass(frozen=True)
class Candidates(Generic[DrawT]):
    """A dojo's candidate examples for one step."""
    segments: tuple[CandidateSegment, ...]
    bounds: ExampleBounds       # the drafter's min_examples / max_examples
    draw: DrawT                 # the drafter's own record of what it drew (opaque)

@dataclass(frozen=True)
class ExampleBounds:
    min_examples: int           # >= 1
    max_examples: int | None    # None: as many as fit; >= min_examples
```

Invariants, checked when `Candidates` is built: every segment has the
same example count `m`; example i owns `rows[o[i]:o[i+1]]` in every
segment (empty where it has no cards there); the cut follows example
index across all segments, so the kept cards are a prefix of each
segment.

## The planner

Package placement (built 2026-12-20, `src/utils/README.md`): the chunk
packages are layered one way, `chunk_inputs` <- `step_planning` <-
`chunk_mods`, pinned by `tests/utils/test_layering.py`. `step_planning`
holds the planner and every protocol it calls (`SizeMod`,
`HostPointerMod`, `HostSelection`); `chunk_mods` holds every concrete
host form, `VectorEdit` and its device forms (they take a `ChunkBatch`),
and builds the planned chains.

```python
@dataclass(frozen=True)
class PlannedChain:
    """One chain-table entry's host forms (from its StagedChain, by
    chunk_mods' planned_chains_of)."""
    base_depth: FrontierDepth
    size_mods: tuple[SizeMod, ...]
    pointer_mods: tuple[HostPointerMod, ...]
    vector_selections: tuple[tuple[HostSelection, int], ...]  # each vector mod's selection
                                                              # and its vector mod table index

class StepPlanner:
    def __init__(self, shapes: ForestShapes, chains: tuple[PlannedChain, ...],
                 limits: StepLimits) -> None:
        """chains: indexed like the run's chain table (host data only;
        the training thread keeps only the vector mod table's
        VectorEdits). Each host form carries the tables it reads (a
        game's masked chunk ids, the descendant and ancestor tables),
        built once against the run's mod context, as specs are today
        (ChunkModContext); ForestShapes stays shape data only."""

    def plan(self, candidates: Candidates[DrawT], seeds: np.random.SeedSequence,
             into: StepBuffers) -> StepFill:
        """Price, cut, and run stage 1 for one dojo's candidates (one
        child generator spawned from seeds per host stage), writing
        into a bay's step buffers (padding segment included). Host only;
        a fixed number of array operations independent of B (no Python
        loop over cards or examples)."""

# PlannedChain, planned_chains_of (with the run's VectorModTable) and
# StepBuffers.vector_selections: built (slice 2d, src/utils/step_planning/
# README.md, src/utils/chunk_mods/README.md). The table's entries are
# ChunkEdits until 2e swaps in VectorEdit.

# ForestShapes, CsrIds: built (slice 2a, src/utils/step_planning/README.md):
# run-wide children, frontier_sizes, chunk_key_ids, and card_pointers (each
# base depth the run uses -> every card's pointers), in place of the
# card_roots / card_fields / card_leaves sketched here, and unknown_cards
# (each game's Unknown row, always absent). The lending rows live in
# BorrowChunks (slice 2c), so ForestShapes stays shape data only.

class StepBuffers:
    """One bay's step part: fixed-shape arrays in one pinned block."""
    chunk_ids: np.ndarray      # int32 [B_max, W_max]; run-wide ids, shared pad where empty
    weights: np.ndarray        # float32 [B_max, W_max]; after stage 2
    vector_selections: np.ndarray  # bool [V, B_max, W_max]; stage-3 selections ("Stages 2 and 3")
    rows: np.ndarray           # int64 [B_max]; card snapshot rows (pad where absent)
    copies: np.ndarray         # float32 [B_max]
    group_ids: np.ndarray      # int32 [B_max]; the step's grouping (one source)
    absent: np.ndarray         # bool [B_max]
    segment_bounds: np.ndarray # int64 [S_max + 1]; segment s is rows [b[s], b[s+1])
    segment_games: np.ndarray  # int16 [S_max]
    segment_chains: np.ndarray # int32 [S_max]; chain table index
    segment_count: np.ndarray  # int32 [1]
```

Key ids are not stored: they are `chunk_key_ids[chunk_ids]`. `CsrIds` and `StepFill` (cards, slots,
examples kept and drawn, cards clamped) are skeleton detail.

**Stage 1 on the host.** Built (slice 2c, `src/utils/step_planning/
README.md`, `src/utils/chunk_mods/README.md`): `SizeMod` (decide,
then write), `ModDecisions(added, expansion)`, `SizeMod.planned(tables)`
and `planned_chains_of`, host forms of BorrowChunks and AbsentKeyFill, the width clamp, the refund check and per-segment
stage generators. As built, stage 1 runs on the kept cards after the
cut (the padded layout prices rows only); `packed_slots.md` moves the
decisions before the cut, since its pricing needs sizes, and `written`
then takes the kept prefix. Each mod's decisions hold the ids it will
add, drawn when it decides (BorrowChunks' lent ids included), so a
later mod sees them: AbsentKeyFill counts them as present.
ExpandFields is built too (slice 2c', `src/utils/chunk_mods/README.md`):
it opens only a card's own pointers (not ids an earlier mod lends), and
it chooses with `expansion_selection` (rate, count, exact fixed keys).

## Stages 2 and 3 on the host

Built (slice 2d, `src/utils/step_planning/README.md`,
`src/utils/chunk_mods/README.md`): `HostCardChunks.weights`,
`HostPointerMod` and its forms (drop, mask, subtree mask, shuffle),
every selection's host form over real slots only (rate, count, one
chunk by chance, key groups widened to subtrees), the planner's stage 2
and stage-3 selections, the vector mod table and its masks in the step
buffers. As built: the table matches edits by equality (the key
statistics edits by spec); the old path keeps the torch selections and
pointer mods until 2h2, which deleted them. The device half:

```
device:          copy -> gather X[chunk_ids] -> vector edits on the selected slots -> model
```

**Stage 3: selected on the host, edited on the device.** The run's
**vector mod table** holds one entry per distinct vector edit spec
(equal specs, whatever their selection, are one entry; `V` entries); a
chain listing the same edit spec twice gets a second entry. Each
segment's selections for an entry are written into that entry's mask
(segments own disjoint slots, so masks never collide). The device
applies the table in one fixed run order, each edit over the whole
batch under its mask; a slot of a segment whose chain does not hold an
edit is never selected for it. So the order of vector mods within a
chain is not kept (consistent with "no order within a stage",
`src/utils/chunk_mods/README.md`, "Stages").

`VectorEdit` (`edited_where(batch, selected, generator)`) and the
device stage (`PlannedAssembler`) are built (slice 2e,
`src/utils/chunk_mods/README.md`).

Every stage keeps the mod rules: a new value returned, draws only from
the caller's generator, no device read.

## From a ready plan to the device

Built (slice 3b, `src/training/resident/README.md`: `step_copies.py`,
`runway.py`, `resident_step.py`; `DeviceStep` and `PlannedAssembler` in
`src/utils/chunk_mods/README.md`): take, copy into one of two device
step sets on a side stream behind the set's released event, release the
bay with the copy's landed event, the step on the compute stream behind
it, then the set's released event (also when the step raised). Vector
edits' value draws come from the trainer's device generator. The device
step sets count as fixed bytes.

Task data is each dojo's host draft; `device_task` copies it through
the run's `PinnedTaskStager` (3c, `src/utils/README.md`): one ring of
`SIDE_COPY_SETS + 1` pinned slots of `task_slot_bytes(B_max)` for the
whole run, not a buffer pair per dojo, since the metric label rows are
read from the residency at copy time. The ring is small (128 KiB a slot
at B 1,024) and not declared as fixed bytes. The step's device views of the
segment arrays and rows (in place of `CardOrder` for the losses and
styles) are not built either: nothing on the device reads them yet.

## One path

Every dojo, metric and contrastive, is a `PlannedDojo`; so are round
scoring and the final check. Build step 2 deletes the old path in the
development branch, so the merge carries one path. The dojo half is
deleted (slice 2h1), and the mod half (slice 2h2): `CardAssembler`,
the device mods and the torch selections.

- **Round scoring and the final check** plan through the planner
  without a dojo or a loss. Each scored game's card list becomes a
  cursor:

  ```python
  class FixedCardsCursor(ExampleCursor[None]):
      """Single cards of one game in the given order (identity, no
      permutation), each its own example, under one chain; ends after
      the last card. Bounds (1, None)."""
      def __init__(self, game: GameId, rows: np.ndarray, chain_index: int) -> None: ...
  ```

  Round scoring builds one per `GameScoringSet.scored_rows` with the
  chain table's empty chain, at the run's canonical base depth (any
  depth, -1 included), calls `plan` synchronously, as dojo scoring does,
  and declares its fixed device bytes as today (`fixed_bytes`). The
  final check runs offline over a checkpoint entry's own X
  (`ChunkTables.build_for_model`, games the model never saw included),
  so each entry builds its own `ForestShapes` and `StepPlanner` over
  that X, with one empty chain and the final check's own `StepLimits`
  (from its config, beside its other controls).
- **`embed(cards)`** stays the one separate input path: its cards are
  not in X. It builds each card's frontier at the canonical depth from
  its tree on the host and encodes the texts ("Base depth with the
  planner").
- **Several dojos per step** need every dojo behind the planner; this
  is what keeps that extension a matter of new requests and routing,
  not a second path ("Not in this plan").

Every dojo gets a new random stream and, for metric dojos, a new card
order within a step (kept ids are no longer sorted by game). Runs are
reproducible under a seed, not draw-for-draw comparable with runs from
before the branch.

## Dojo scoring

Dojo scoring of a planned dojo calls the planner synchronously, on the
training thread, outside the runway, with its own inline buffers. Per
scoring pass, `scoring_draws(run seed, dojo, split)`'s host generator
draws the pass's permutation (`StepDrafter.scoring_pass`), and each
batch's `seeds` are `SeedSequence((run seed, stable hash of dojo,
split, batch index))`, from which `plan` spawns both host children
(stage 1, and stage 2 with the stage-3 selections). Vector-edit value
draws in scoring come from `scoring_draws`' device generator, never the
trainer's, so scores do not depend on training state (a contrastive
variant chain such as `jittered` is a task chain, so its dim, blend
and noise run in scoring). Its chain is the task chain only; its
stages run on the host like training's. A validation sweep's `enter` of a cut gives the cut's
view to `scoring_pass`, so a pass scores the resident cut; the training
cursors are not touched.

## Contrastive drafters

Contrastive dojos draw on the device today (`draws.device`) in
`split_tensors.py` (`drawn`, `drawn_positions`), `distinct_draws.py`,
the positive sources (`deck_positives.py`, `self_pair_positives.py`,
`teacher_neighbour_positives.py`, `positive_source.py`) and the styles
(`single_card_style.py`, `pooled_units_style.py`, `odd_one_out_style.py`
via `contrastive_style.py` / `contrastive_dojo.py`). Each becomes a
drafter:

- **Draws on the host, keyed by place** (the cursor's rule): a positive
  source's `draw` returns a host `BlockDraw` (numpy `[G, k]` rows, with
  optional weights). The device draws get numpy forms:
  `distinct_positions` (Floyd, vectorized), `weighted_distinct_columns`
  (exponential keys, `argpartition` for the top k), `row_shuffles`,
  `padded_spans` (beside the existing `host_spans.py`).
- **Tables on the host.** The sources' own tables already have pinned
  host copies (`SplitTensors`); the deck positives read host copies of
  the shared deck tables and keep weights. Whether deck tables then
  still need device residency (the StageManager's windows) is open; the
  draws no longer do.
- **Task data compact, expanded on the device** (`device_task`):
  positive layouts (`CLIQUE`, `STAR`) and the `[n, n]` masks are derived
  from group ids and the layout; odd one out's membership
  (`holds(example_ids, rows)`) is computed on the host and shipped as a
  small boolean mask; teacher targets are gathered on the device from
  shipped row indices into the per-card target table.

Acceptance, before the device draws are deleted: distribution tests per
draw (uniform k-subsets, weighted draws without replacement in
proportion, star layouts), and equal losses given identical rows.

## Timing

Constraints: host only; on average below the GPU step time minus the
training thread's own host time; target under about 1 ms per step for
the whole planned step, the cursor peek and task writing
included; a fixed number of array operations per step, independent of
B; no per-step allocation of pinned or device buffers (bays and device
sets are allocated at run start). Host scratch arrays are allowed:
stage-1 and stage-2 host forms return new `HostCardChunks`, since mods
never mutate their input. Profiled on real forest shapes.

The GIL: numpy calls at this size are microseconds and rarely release
it, so the thread runway lowers the interpreter's switch interval
(logged); otherwise the planner can hold back the training thread's
kernel launches. Logged per log window: steps the training thread
waited for a plan ("planner starved"), mean ready plans, and the
training thread's host time per step (GIL contention shows here),
beside the run's hardware utilization numbers.

## Runway

Plans are made ahead of the GPU and wait in a runway, a ring of pinned
host **bays**. A bay holds one step: its `StepBuffers` and the
scheduled dojo's `TaskBuffers`.

```python
@dataclass(frozen=True)
class StepRequest:
    phase_index: int
    step: int                   # the step_attempts index the step will be taken at
    dojo: str
    window: int

class Runway(Protocol):
    def request(self, request: StepRequest) -> None: ...
    def take(self, step: int) -> PlannedStep:
        """Block until the bay for step is ready; re-raise its planner
        exception if it has one."""
    def cancel_pending(self) -> None:
        """Cancel every outstanding request; return once the planner is
        idle (no bay filling, no drafter mid-draw)."""
    def send_views(self, views: Mapping[str, DrafterView], window: int) -> None:
        """Replace every planned dojo's training cursor with
        training_cursor(view, window) (planner idle)."""
    def stop(self) -> None: ...
```

- **Allocation.** `planner_runway + 1` bays (the runway plus one in
  flight), each one pinned block holding its step buffers and one task
  buffer set per planned dojo, allocated at run start, never per step.
- **Bay states (a small finite state machine):** free -> filling ->
  ready -> in flight -> free once its `landed` event has completed. The
  planner thread queries in-flight bays' events itself (non-blocking,
  safe from any thread) whenever it needs a free bay, and its wait also
  wakes on `release`, cancel and stop; so neither thread waits on the
  other to poll. A bay found stale is dropped: ready -> free at once;
  in flight -> dropped -> free after its event.
- **Thread or process behind one interface.** An inline implementation
  (plans on request, synchronously; CPU runs and tests, as
  `InlineStream`), then a thread implementation. Requests in, plans out,
  drafters picklable, the planner holding host forms only: a process
  implementation (bays in shared pinned memory) can sit behind the same
  interface if profiling shows GIL contention. Several planner threads
  are an escape valve, not built in v1.
- **Determinism.** Examples come from the cursors, keyed by place.
  Each request's mod generators are spawned from `SeedSequence((run
  seed, phase index, step))`: one child for stage 1 (decisions and
  admission priorities), one for stage 2 and the stage-3 selections, so
  the number of examples peeked never shifts a mod draw. Value draws of
  vector edits stay on the trainer's device generator. Because a step starts where the previous step's kept count left
  the cursor, planning is strictly in step order (one planner, as
  today); a plan depends on the steps taken before it, never on runway
  length or timing.
- **Cursor rewind.** Each bay records its dojo's `CursorState` before
  its peek. `cancel_pending` rewinds each cursor to the state recorded
  by the earliest cancelled bay (the state after the last step taken),
  so cancelled steps' examples are used again, by the same replanned
  steps. A step taken and then failed keeps its examples used (a failed
  step is not retried, as today).
- **Errors and stopping.** A planner exception is kept with its
  request; it is re-raised when that step is taken, and discarded if
  the request was cancelled. A planner exception during
  `cancel_pending` still releases the wait. A stop event ends the
  planner at the safe-halt points (STOP file, phase end).
- **Configurable.** `planner_runway` in the trainer settings (default
  2).

### Window changes and stale plans

Each request carries the **window number**: a run-wide counter the
training thread keeps (never reset at a phase), one more on every
training window it enters (including the one `open_phase` enters). Validation sweeps run with the runway
flushed and do not count.

Moving slices while the planner draws would hand it torn resident ids,
so deciding a training window is split from entering it (built: build
step 1, `record_step` / `set_candidates` then `enter_training`; the
policy is not consulted again while a decision waits). `enter` stays
for validation sweeps; `open_phase` decides and enters in one call (the
runway is idle at phase start).

On a decided window the training thread:

1. `runway.cancel_pending()` (the planner is idle);
2. `StageManager.enter_training(window)`; on an exception the counter
   does not move;
3. window number + 1; `runway.send_views(...)` with the new resident
   views and window number (each planned dojo gets a new training
   cursor, `training_cursor(view, window)`, at pass 0); the schedule is
   redrawn;
4. requests restart from the next step to be taken, with the same
   `(phase index, step)` seeds, so cancelling never costs
   reproducibility.

Flushes without a window change (round end, scoring, phase end) rewind
the cursors instead (`cancel_pending`), so the next round starts at the
first unused example.

After `open_phase`, the same steps 3 and 4. Round end (quarantine
included), scoring and phase end flush the runway the same way, and
planning restarts with the next round's requests.

## Not in this plan

- **Several dojos per step.** Important and the next increment after
  this line of plans (`batch_routing_vision.md`, V1: each dojo a
  contiguous slice of one batch; a budget split such as decks first,
  then single-card metrics, then misfits). Here one request is one dojo
  filling the whole step; `Candidates` and the segment arrays already
  carry several segments, and a budget split pulls from several
  example cursors, so the split changes how requests share the limits,
  not the step's shape. Its first slice: a **misfit filler**, a dojo
  that takes the slots the main dojo left (cards rare or absent in decks,
  embedded as singles and used by contrastive dojos as extra
  negatives). It needs no fair sharing, only "the rest". With cursors
  and the top-up pass (`packed_slots.md`) the leftover is small unless
  `B_max` binds first, so the filler matters most for steps of many
  narrow cards.
- **The packed layout and a binding `P_max`:** `packed_slots.md`, which
  also removes `W_max` and adds the VRAM probe.

Extension points for several dojos per step, all additions to this
plan's contracts:

1. A request naming several dojos, and a budget-split Strategy that
   divides the limits among their cursors.
2. A **route table** for one embedding serving several dojos (a card in
   a deck also feeding a single-card metric dojo and a contrastive
   dojo): per dojo, the step positions its loss reads, shipped as task
   data; the step's loss a weighted sum over its dojos; `record_step`
   once per dojo.
3. **Mod placement for picky dojos:** chains chosen per card rather
   than per segment (split segments, or a per-card chain index), so the
   planner can place a masked-field dojo's mask on cards inside a deck.
   Stage 2 on the host makes this possible: the planner sees every
   pointer before anything ships.

## The chunk forest on the host (from `chunk_forest.md`, 2026-12-20)

Built on `chunk_refactor` (`chunk_forest.md` steps 1-2, now archived):
the three mod stages and `StagedChain` (`src/utils/chunk_mods/README.md`,
"Stages"), the tree chunker and `FrontierDepth`
(`src/data_refinement/card_chunking/README.md`), tree snapshots
(`src/data_refinement/snapshots/README.md`), `card_roots`, `card_forest`,
forest key statistics and `KeyTree` (`src/utils/chunk_inputs/README.md`),
base depth per dojo and the model's canonical depth (0 or 1;
`src/training/resident/README.md`). The forest's sizes are measured in
`experiments/2026-12-19_chunk_forest_shape`. Before this plan, every
stage runs on the device as today's `ChunkMod`s and only base depths 0
and 1 exist; a dojo at base depth 0 runs vector mods only (its X holds
one pointer per card, which nothing can open before the planner). This
section is the rest of the forest, built here with the host path.

**Base depth with the planner.** Every reader goes through the planner
(round scoring and the final check as planned dojos over a fixed card
list), so any base depth, -1 (every leaf) included, serves training and
scoring alike. `card_roots`, `card_chunks` and `card_forest` leave the
device once the planner writes every step's ids; only the table and
`chunk_key_ids` stay. `ForestShapes` (built, slice 2a) hold each card's
pointers at each of the run's base depths, each chunk's next level and
its frontier size at each depth `0..D_max`.
Setting the canonical depth equal to an experiment's training depth
keeps its scores free of a train/score depth gap; a run whose dojos
train at several depths is scored at the one canonical depth (logged).

### Run-wide chunk ids

A chunk id (a pointer) means the same node everywhere in a run: a
borrowed chunk (`ANY_GAME`) or a multi-game step puts several games'
chunks in one buffer. One run-wide id space, each
game's ids offset by its start in one run-wide table `[sum N + 1, d]`,
one shared pad id, each game's Unknown card with no pointers (all pad
once laid out in a step), one run-wide
device `chunk_key_ids`, and each game's `masked_chunk_ids` holding
run-wide ids; the host `ForestShapes` are built run-wide. Built (slice
2a): the run table with each game's table a view of it, `chunk_starts`,
`pad_id`, `run_chunk_key_ids`, `ForestShapes`. Each game's
`masked_chunk_ids` stays local; the host mask reads them offset
(`run_wide_masked_ids`, built in slice 2d). Stage-2 mods
still read the
segment's own game's tables (`MaskEdit` reads the segment game's masked
ids, so a chunk borrowed from another game stays unmasked, as today).

### Host mod forms

Built (slices 2d and 2h2, `src/utils/chunk_mods/README.md`): every mod
exists only as its host form. A spec's `staged(context) -> StagedChain`
(`ChunkModContext` holds host arrays) places its forms in their stage
fields: `SizeMod` (stage 1), `HostPointerMod` (stage 2) and
`VectorMod(selection, edit)` (stage 3, a `HostSelection` and its device
`VectorEdit`). A selected edit dispatches twice: `SelectedEditSpec`
builds the selection, then the edit's `staged_over(selection, context)`
picks its form (a mask under a key-group selection is a subtree mask).
`built_staged_chain` refuses specs out of stage order;
`planned_chains_of(chains)` only splits the chains and numbers the
vector mod table. `added_slots` and `CardAssembler.extra_slots` are
replaced by the step's width limit (`W_max`, checked by the planner and
naming `run.extra_slots`), and then by the step-wide slot budget alone
(`packed_slots.md` removes `W_max`).

**ExpandFields in composition.** Built (slice 2c',
`src/dojos/resident/README.md`): one per composed chain, none in a
task, skipping the task's fixed-key masked keys, which `dojo_chains`
takes from the dojo (`masked_keys`): only a masked-field dojo's task
holds a fixed-key mask, and once built a fixed-key and a deck-group
selection look alike. Now that `StagedChain` holds host forms, the
fixed-key mask is a `SubtreeMask` over a selection built from
`FixedKeysSpec`, so inspecting the composed chain may replace the
parameter (follow-up). Subtree masking (built, slice 2d)
keeps the mask correct at whatever depth the expansion left. The run's
chain table holds composed chains, one per (dojo, segment game, split).

### Subtree masking

Built (slice 2d, `src/utils/chunk_mods/README.md`: `selection_forms.py`,
`pointer_mod_forms.py`; `KeyTree.subtree_mask`). Remaining:

- `MaskedFields` in a tree run masks each label's own wildcard path (not
  its top-level key, as `of_paths` collapses it today), so a dojo that
  names `attacks[*].cost` hides the costs and shows the rest of each
  attack wherever the card is expanded that far.

### Stage-1 mods in a tree run

Placement: ExpandFields and compacting or removing chunks (future) are
stage 1; a vector-level mask (future) is stage 3.


- **ExpandFields.** Built (slice 2c'). A future stage-1 mod that
  compacts or removes chunks breaks `ModDecisions.opened`'s premise
  (stage-1 mods only append, so own positions hold): it must run after
  ExpandFields or carry its own remapping.
- **AbsentKeyFill.** A key counts as present when the key or any of its
  descendant keys is on the card, so a field expanded into children is
  not filled again. It and the key registry assume one chunk per key per
  card, but a wildcard key repeats on a card (one chunk per list item):
  measured only for MTG `card_faces[*]` (up to 5 per card) and Pokemon
  `attacks[*]` (up to 4, on 60% of cards with attacks) and
  `abilities[*]`.
- **BorrowChunks.** Borrows nodes at a configured depth (`depth`,
  default 1) from the lending card's tree.
- Absent cards (the Unknown row, step padding) skip stage 1 and keep
  weight 0; the host writes weight 0 for them after stage 2 as a guard.

## Later: runway refinements (not in its first version)

Build these only if the runway's "planner starved" numbers show a need:

- Plan across known window changes. The StageManager already guesses
  the next window (`StagingPolicy.upcoming_window`, used by staging
  ahead), so the planner could plan the steps after a boundary against
  it, and the runway need not empty at each window change.
- Several planner publishers (threads or processes). This is safe
  because each step's generator is seeded by (run seed, step index).

## Build order

1. StageManager decide/enter split. Built (2026-12-20,
   `src/training/resident/README.md`).
2. **The one path**, synchronous with the inline runway: run-wide
   chunk ids ("Run-wide chunk ids"; one run-wide
   table and host `ForestShapes`, built here rather than adapted into
   the device code it deletes); cursors,
   `PlannedDojo` and a drafter for every dojo (metric first, then each
   contrastive source and style), `FixedCardsDrafter` for round scoring
   and the final check; host stage 1 with ExpandFields, base depth -1;
   host stage 2 with subtree masking; stage-3 selections and the
   device vector edits; the synchronous dojo-scoring path; then delete
   the old path. Acceptance: distribution tests for every host draw
   against its device form, run before the deletion (numpy and torch
   draws differ); exact equality for draw-free chains (AbsentKeyFill,
   fixed-key `MaskEdit`; subtree masking at base depth 1 equals today's
   mask); round-scoring scores of a base-depth-1 checkpoint unchanged
   (float tolerance). Carved into slices (2026-12-20), each committed on
   its own; every slice until 2h1 adds the host path beside the old one
   and tests it against it:
   - 2a. Run-wide X (one device table, each game's a view of it;
     run-wide ids) and `ForestShapes` (children, frontier sizes, each
     base depth's card pointers).
   - 2b. Planner core: `StepLimits`, `ExampleBounds`, `Candidates`,
     `StepBuffers`, `HostCardChunks`, base-depth pointers, the row cut,
     `FixedCardsCursor`; no mods yet. Built (`src/utils/step_planning/
     README.md`). As built: `HostCardChunks` is per segment (one game,
     `pointers` a `CsrIds`); padding rows past the kept cards are no
     segment; `StepBuffers` is a dataclass of CPU tensors with its one
     writer `fill`; `examples_to_peek` sits on `StepLimits`; `plan` takes
     no seeds until 2c; `game_index_of` / `game_at` in `src/schema/`.
   - 2c. Stage 1 on the host: the decide/clamp/write machinery, the
     refund check, seeds, BorrowChunks and AbsentKeyFill host forms.
     Built (`src/utils/step_planning/README.md`,
     `src/utils/chunk_mods/README.md`; "Stage 1 on the host"). Then the
     chunk packages' one-way layering ("The planner"): the mods moved
     from `chunk_inputs` to `chunk_mods`, `ModStage` to `step_planning`.
     Acceptance as built: AbsentKeyFill planned equals assembled (field
     run); BorrowChunks' mean lent count matches the device form's.
   - 2c'. ExpandFields. Built (`src/utils/chunk_mods/README.md`). As
     built: its walk stops at skipped keys; the device path and run
     assembly refuse it until the trainer runs the planner (2f);
     acceptance: every field expanded to depth k equals base depth
     k + 1 (all leaves: base depth -1) slot for slot.
   - 2d. Stage 2 and the stage-3 selections on the host, the vector mod
     table. Built (`src/utils/step_planning/README.md`,
     `src/utils/chunk_mods/README.md`). As built: `ExpandFields` chooses
     with `expansion_selection` (exact keys), every other mod with the
     widened `planned`; acceptance: the fixed-key mask planned equals the
     assembled one (field run), a masked field reads alike at base depths
     1, 2 and -1, and every host draw matches its device form's
     distribution.
   - 2e. The device stage (gather from planned buffers, `VectorEdit`s);
     round scoring and the final check through the planner. Built
     (`src/utils/chunk_mods/README.md`, `src/training/resident/README.md`:
     `canonical_reading.py`). As built: the copy is synchronous and
     always a copy; padding rows stay in the batch, each its own group;
     the reader's bay is as wide as the widest card at the canonical
     depth (no config width: no canonical card may be cut) and builds its
     own forest shapes and planner (2f shares the run's); acceptance: the
     canonical planned batch equals the assembled one, and round-scoring
     scores equal embedding every row directly.
   - 2f. Metric drafters and cursors, the inline runway, metric dojos
     and dojo scoring on the planner. Built
     (`src/dojos/resident/README.md`: `planned_dojo.py`;
     `src/dojos/resident/metric/README.md`: `metric_drafting.py`;
     `src/training/resident/README.md`: `run_chains.py`,
     `dojo_planning.py`, `runway.py`, `inline_runway.py`). As built:
     `StepDrafter[DrawT, DraftT]`'s `write_task` returns the host task
     data (`DraftT`), which `device_task` copies (3c: through pinned
     task slots); device ping-pong sets came with step 3. `drafter(chains, seed)`
     takes the dojo's chain-table entries and the run's seed. A metric
     TRAIN pass is game-balanced draws with replacement by default (a
     permutation otherwise), keyed by place as the plan's passes are.
     `W_max` is the composer's chunk width while contrastive dojos run
     the old path, so both give one step shape. The runway seam
     (`Runway`: request, take, send_views) is the plan's; the inline form
     holds one request; cancel_pending, rewind and stop come with step
     3. Views are sent only for the dojos a window trains. A
     masked-field dojo at base depth 0 is refused; a planned dojo may
     run any mod at depth 0 and hold an `ExpandFields`. Acceptance: dojo
     scoring through the planner equals the old scoring orders (card,
     deck and pair dojos, one step), and a two-phase trainer run trains
     a planned metric dojo window by window. Contrastive dojos keep the
     old path until 2g (their ExpandFields and depth-0 refusals with
     it). `MaskedFields` wildcard paths ("Subtree masking") remain open.
   - 2g. Contrastive drafters (host draws), in two:
     - 2g1. Host draws. Built (`src/dojos/resident/contrastive/README.md`:
       `host_draws.py`, each source's host half). As built: a source's
       `host_positives()` draws a `HostBlock` for given example ids (its
       own numbering; the cursor draws the ids); membership is its own
       host object (`host_membership()`, a binary search of each deck's
       sorted card rows, not the padded compare); teacher targets stay off
       the host block. Acceptance: every host draw matches its device
       form's distribution; padded spans and membership equal.
     - 2g2. Contrastive drafters. Built (`src/dojos/resident/README.md`:
       `pass_cursor.py`; `src/dojos/resident/contrastive/README.md`:
       `contrastive_drafting.py`, host layouts). As built: one shared
       `PassCursor` over `PassPlan`s (blocks keyed by (window, pass,
       block), cached, pruned behind the position; a peek always has a
       part, a zero-length slice when ended or empty); the metric
       drafter moved onto it. Contrastive TRAIN passes are blocks of 4096
       draws with replacement, rounded up to whole blocks. Deviations:
       bounds are (1, None), so the planner keeps `B_max // R` examples,
       the plan's fixed G while a step's cost is its rows (a configured
       or packed G comes with `packed_slots.md`); a scoring pass is a
       permutation cut (each example once), not draws with replacement;
       every group layout is example-major (missing card's order changed);
       odd one out's intruders come from the same draw block. Every
       catalog dojo is now planned, so the ExpandFields refusal only
       guards a non-planned `ResidentDojo`. Acceptance: given the same
       rows, every style's planned task scores as its order; every style
       trains a planned step and scores VALIDATION and TEST through the
       planner. Left for 2h: the drafters' near-identical `scoring_pass`
       bodies. For `packed_slots.md`: the single card shape cache is
       keyed by kept groups (bounded by `B_max // R` entries).
   - 2h1. One path for dojos. Built (`src/dojos/resident/README.md`,
     `src/dojos/resident/contrastive/README.md`,
     `src/dojos/resident/metric/README.md`,
     `src/training/resident/README.md`). Deleted: `orders.py`
     (`DojoLoss` moved to a file of its own; `StepDraws` became
     scoring's `ScoringDraws`, since training's host draws are the
     cursors' and `TrainingStep` takes only the device generator),
     `order_composition.py`, `distinct_draws.py`, every dojo's
     `train_order` / `scoring_orders` / `loss`, the styles' `order_of` /
     `groups_for`, the sources' device draws and `holds`, and
     `SplitIds.drawn`. `ResidentDojo[TaskT, DraftT]` is a `PlannedDojo`;
     `PlanningParts` no longer holds the dojos (the trainer and the
     runway take them), `TrainerSettings` no budget, and `W_max` is
     `StepLimits.of_tables` (the widest game's chunk width plus
     `extra_slots`). The drafters' shared scoring ids are
     `DrafterView.scoring_ids`. `dojo_chains` lost its `planned` flag
     and the not-planned depth-0 refusal (any dojo may run any mod at
     depth 0). As built: host-draw tests check each draw against its
     exact distribution (the device forms are gone); the GPU no-sync
     step test is a strict expected failure, since the inline runway
     copies the bay synchronously (pinned bays and the copy stream come
     with step 3); a passing GPU test guards everything after the copy
     (model, loss, backward, clip, optimizers, ledger). `MetricTask`
     no longer copies the example ids (they stay in `MetricDraft`).
     Follow-ups: see 2h3.
   - 2h2 (built). The chunk mods are host forms only ("Host mod
     forms"): specs build them directly, `StagedChain` holds them, and
     the device mods, the torch selections and `CardAssembler` are
     deleted. Gone with them: `DojoBuildContext.extra_slots`,
     `DojoChains.most_added_slots` and run assembly's room check (the
     planner's width check names `run.extra_slots`). As built: the
     resident-matches-live tests run through the planner and
     `PlannedAssembler`; host draw tests check exact distributions; the
     test reference for canonical cards is `canonical_batch` (gathered
     straight from the chunk snapshot).
   - 2h3 (built, 2026-12-21). The 2h1 and 2h2 follow-ups
     (`src/utils/chunk_mods/README.md`, `src/utils/chunk_inputs/README.md`,
     `src/dojos/resident/README.md`, `src/training/resident/README.md`):
     the mod forms lost "Planned" (the clashing specs gained "Spec");
     `ContrastivePassPart`, `MetricPassPart`, `SizeMod`; a dojo's
     expansion skips what its task chain certainly masks
     (`ChunkPointerMod.certainly_masked_keys`, a selection's
     `mask_over` in place of `MaskEdit`'s `isinstance`); X keeps no card
     layout on the device (`card_chunks` and `card_roots` deleted,
     `card_forest` on the host); `train_rows_of` returns host rows;
     `DeckPositives`' keep weights stay on the host; the base-depth
     guard is lifted (only depth 0 without roots is refused), after
     `StepLimits.of_shapes` sized `W_max` at every base depth (the old
     rule read depth 1's width and refused deeper runs). As built: the
     root refusal is narrower (a certain task mask in one of the dojo's
     games, not any masked-field dojo). Open: the other sources' device
     tables (teacher neighbour lists, the usable deck ids) are now read
     only for staging bookkeeping (`resident_ids`, slicing); whether a
     source should hold any device table is a StageManager question.
3. Threaded runway, `StepCopies`, window number, cancelling and
   cursor rewind. The window number was built in 2h1. Carved
   (2026-12-21):
   - 3a (built). `ThreadedRunway` (`src/training/resident/README.md`):
     a planner thread, `planner_runway + 1` bays (free -> filling ->
     ready -> taken -> free), `cancel_pending` with cursor rewind,
     `stop`, planner exceptions kept with their request, the lowered
     switch interval, starved / ready counts in the log, and
     `run.planner_runway` (default 2; 0 is the inline runway). As built:
     both runways plan through `TrainingCursors`, so their plans are
     equal (tested over two phases); requests are ordered by (phase
     index, step); runway-level failures raise `RunwayFault`, which ends
     the run instead of counting as a dojo failure; a taken bay is valid
     until the next take (no `release()` yet: the copy is synchronous).
     The trainer requests the schedule's next `planner_runway` steps,
     never past the schedule, so nothing is queued at round end and the
     round-end flushes this plan describes never happen; cancelling
     happens only before entering a decided window, where `send_views`
     replaces the cursors anyway, so in the trainer the rewind has no
     effect (it is tested on the runway). Consequence for the log: the
     first take of every schedule (each round, each window change) is
     starved. Not built: the training thread's host time per step
     (the GIL contention number in "Timing").
   - 3b (built). `StepCopies` (`src/training/resident/README.md`,
     `step_copies.py`; `DeviceStep` in `src/utils/chunk_mods/README.md`):
     pinned bays on a GPU, `SIDE_COPY_SETS` (2) device step sets in turn,
     the non-blocking side-stream copy behind each set's released event,
     a landed event the compute stream waits for, the in-flight bay state
     and `Runway.release(step, landed)`. As built: task data stays the
     drafters' host draft objects, but every `device_task` copy is now
     non-blocking (`to_device`), so the whole GPU step runs with no host
     sync (the former strict expected failure passes). Measured on this
     machine (ROCm Windows build): a side stream does not run beside the
     compute stream, so the copy never overlaps compute here; the gain is
     the host never waiting. The device step sets count as fixed bytes
     (`DEVICE_STEP_SETS`). The training thread's host time per step
     (3a's open item) was measured by the 2026-12-22 profile.
   - 3c (built). Sync-free steps (D1 below): `src/utils/task_staging.py`
     (`TaskCopier`, `TaskStaging`, `DirectTaskCopier`,
     `PinnedTaskStager`); `PlannedDojo.device_task(draft, copier)` and
     every style's copies through it; `PlannedRunner(model, assembler,
     staging)` with one staging step per `loss_of`; the metric
     `CardReduction` a host-sized slice; the pooled-units rows staged
     contiguous by the copier. A no-sync test per dojo kind behind a GPU
     sleep (`tests/dojos/resident/test_sync_free_tasks.py`), each shown
     to fail with its sync put back. `to_device` is unchanged (it has
     callers off the step path); its docstring now names the wait.

Then `packed_slots.md`.

## Later: graph capture (not in this plan's build)

Fixed step shapes are the precondition for replaying each step as a
captured CUDA (HIP) graph; nothing in v2 captures one yet. From
`plans/archive/graphed_steps.md` (spikes A1-A3, 2026-11-19, on the
prototype's pre-chunk step; scripts were in a scratchpad, now gone):

- **Value is batch-size bound, so re-measure first.** The step was
  host-bound (~20-30 us host time per op, ~120-150 ops). Graph replay
  paid ~1.6x at B = 512, ~1.2x at B = 1,024 (3.35 -> 2.77 ms/step with
  the GPU-side savings) and nothing at B >= 2,048. The chunk reader adds
  GPU work per step, so measure the gain on the real step once the
  planner runs, before building anything.
- **Everything captured**: `multinomial`, Gumbel `topk`, the KL loss,
  `clip_grad_norm_`, and `AdamW(fused=True, capturable=True)` with the
  learning rate as a device tensor written in place. v2's AdamW is
  fused but not capturable, and its lr is a Python float.
- **Reset the generator with `manual_seed`**, never by restoring a
  cloned state (`graphsafe_set_state` gave different batches). With
  `manual_seed`, graph and eager runs were bitwise equal (1,000 losses,
  final weights, tallies), so an equivalence test can demand equality.
- **Lifecycle that worked**: a few warm-up steps per graph at lr scale 0
  on a side stream (weights bitwise unchanged), capture, then replay in
  any order with eager scoring and tally reads between replays; reset
  the AdamW step count after warm-up.
- **One shared memory pool for all graphs.** Separate pools cost ~42 MiB
  each at B = 512 (growing with B^2); shared, the pool is one graph's
  worth. Capture took 4-16 ms per graph.
- Keep `step.mode` (graph or eager) a run-config choice.

## Profiled (2026-12-22)

`experiments/2026-12-21_step_path_profile` (B 1,024, 4 games, 37
dojos; ms per step): the step is 8.8 wall, the training thread's host
time 8.5, and every step ends in lockstep with the GPU.

- **Every step syncs.** On ROCm Windows a non-blocking copy from
  pageable memory waits for the stream, so `to_device` of each task's
  host draft is a full sync (task copy 2.5 ms). Pinned (what-if), the
  single-card and odd-one-out kinds stop syncing and their wall drops
  ~21%. Still syncing: the metric card reduction's boolean-mask
  indexing (`metric_reductions.py`, `embeddings[task.units >= 0]`, and
  its backward), and the pooled-units styles (cross_slice, slice_match,
  missing_card, card_in_contexts): their task rows are a
  non-contiguous view, and a non-contiguous source syncs even pinned
  (37 ms behind a GPU sleep vs 0.04 ms contiguous; the experiment's
  addendum).
- **The planner thread slows the training thread ~50%** (host 4.4 inline
  vs 6.6 threaded on sync-free kinds); GIL suspected (the runway lowers
  the switch interval to 0.5 ms), not shown.
- **Planning is 3.6 ms uncontended**, 3.6x the 1 ms target; the runway
  keeps up at B <= 1,024 (<= 0.9% starved), not at B 2,048 (4.8%).
- **Host time is ~6.5 ms at every B; clean GPU time 2.9 / 4.9 / 9.6 ms
  at B 512 / 1,024 / 2,048.**

Decisions: D1 build pinned task buffers (with the other two syncs
removed in the same slice; built, 3c); D2 device pointer mods not now; D3 test
the switch interval first, the process planner if the GIL is
confirmed; D4 graph capture re-measured after D1 and D3.

Order: (1) remove the syncs (built, 3c); (2) the contention; (3) re-profile with
the experiment's harness (`analysis/profile_run.py`), then D2 and D4.

Conventions for the step path (now in `src/training/resident/
README.md`):

- No host-to-device copy from pageable or non-contiguous memory: task
  data goes through the task staging's pinned slots, bays are pinned.
  `to_device` stays general (callers off the step path) and its
  docstring names the wait. A pinned block's first allocation also
  waits once: allocate at run start.
- No data-dependent shapes on the device: no boolean-mask indexing,
  `nonzero`, `masked_select`, `unique`, `.item()`, `.tolist()`, or
  `repeat_interleave` with tensor repeats inside a step. Sizes come
  from the host plan (it knows every count), so reductions take a
  fixed-size slice or a planned index.
- A no-sync test per dojo kind on the GPU: queue a GPU sleep, take one
  planned step, and require the host to finish it well inside the
  sleep (the experiment's probe). Sync debug mode is not enough: it
  misses pageable copies.

## Open

- Seen once, not reproduced (2026-12-22, full check.sh while another
  test worker spun the GPU for minutes): `test_step_copies.py::
  test_the_compute_stream_reads_the_copied_bay` read the device step's
  old weights (4,096, not 1,536), as if the compute stream read before
  the side-stream copy landed. 5 runs alone and 4 beside a GPU hog
  passed. If it recurs, suspect the cross-stream event wait under
  contention on this ROCm build before the test.
- If profiling shows the host stage 2 too slow for the runway, pointer
  mods move to the device in a packed torch form behind the
  `HostPointerMod` seam (one implementation either way, never both).
