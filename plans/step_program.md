# Step program: one graph for every dojo, mixed and double-dipped steps

Status: draft for discussion (2026-12-25; architect-critic pre-pass folded in). It replaces
`plans/process_runway.md` (superseded) as step 3 of
`plans/throughput_roadmap.md` and merges step 4, graph capture, into it.
It builds V2 of `plans/batch_routing_vision.md` ("pick, embed, route").

## Goal

A training step is **one fixed program**, captured once as a CUDA (HIP)
graph and replayed every step. Every dojo's work fits into it as data.
Requirements:
- **Mixed steps.** One step holds examples from many dojos and both
  input kinds, single cards and decks.
- **Double-dipping.** One output row (a card instance or a group) can
  feed any number of losses.
- **Research-friendly planning.** How a step is composed is a pluggable
  Strategy, and no strategy can produce an invalid step.
- **Determinism.** A step depends only on its seeds and the feeds'
  cursor states, never on timing or on which runway planned it.

What this buys:
- the training thread's ~6.5 ms of per-op host work per step becomes a
  copy and a replay;
- the planner-thread GIL contention mostly disappears with it, because
  one side of it stops churning the GIL;
- empty family blocks get filled by double-dipping, not wasted.

Out of scope:
- how the stage manager chooses windows (its policies stay as they are);
- VRAM pool sizing beyond v1's fixed budgets;
- the same-card-as-its-own-negative question (`src/dojos/TODO.md`);
- graphed scoring (scoring stays eager in v1).

## Terms

- **Instance:** one card inside one group in one step, with its mods.
  Every instance is its own pass through the trainable model. With a
  multi-card model the same card embeds differently in every group,
  so instances are never shared or deduplicated below the model's
  output. The only shared input is X, the frozen BERT features,
  gathered by index.
- **Group:** a set of instances that attend to each other: a deck,
  slice or context, or a single card as a group of one. Copies are a
  count on the instance (a multiset), not repeated instances.
- **Output rows:** `E_inst [I_max, D]`, one row per instance, and
  `E_group`, the pooled rows. Every loss reads output rows by index.
- **Family:** a batched block of the step program that scores one kind
  of example, for every dojo of that kind at once.
  - A dojo is (feed, family, head slot, per-row settings).
  - About 3 reductions (card gather, pooled group, options + context) and
    about 8 scoring families (InfoNCE, teacher KL, odd-one-out choice,
    regression, class, multi-label, distribution or masked vector,
    option choice) cover the 230 dojos of
    `configs/resident_v2/scale_full.yaml`.
- **Example feed:** serves examples to one or more dojos that read the
  same metric tables. One MTG deck feed, for example, serves all nine MTG
  deck kinds. It is not a data source: dojos still name metrics, never
  data sources.

## Current contracts this replaces or builds on (cited)

- **Step path today** (`src/training/resident/README.md`): one dojo per
  step.
  - `StepRequest(phase_index, step, dojo, window)` and the `Runway`
    protocol (`request`, `take`, `release`, `cancel_pending`,
    `send_views`, `read_counts`, `stop`).
  - `DojoStepPlanner.planned(drafter, cursor, seeds) -> PlannedStep(fill,
    step: StepBuffers, draft: object)`.
  - `PlannedRunner.loss_of(dojo, step: DeviceStep, draft, generator)`:
    assembled, embedded, then `dojo.device_task(draft, copier)` and
    `dojo.task_loss`.
  - `StepCopies` (two device sets, side stream), `TaskStaging` (a 3-slot
    pinned ring), and `HeadOptimizers` (one fused AdamW per dojo head).
- **`StepBuffers` fields** (`src/utils/step_planning/step_buffers.py`):
  - slots: `chunk_ids`, `weights`, `vector_selections`;
  - cards: `card_offsets`, `rows`, `copies`, `group_ids`, `absent`;
  - segments: `segment_bounds`, `segment_games`, `segment_chains`,
    `segment_count`;
  - limits: `StepLimits(max_cards, max_slots)`.
- **Model:** `ChunkedCardModel.forward(batch: ChunkBatch, groups:
  CardGroups)` runs reader, head, then context stage. Its
  `GroupAttention` keeps rows within their group and adds log(copies)
  to each key's score.
- **StageManager:** windows of units (`DojoUnit` tables and heads,
  `DeckTableUnit`), each `enter` a fresh device allocation through
  `TransferStream`. `record_step(dojo, examples)` is called after every
  step; deciding a window and entering it are separate calls.
- **Device-side reads by dojos today:**
  - metric labels (`labels.values[task.label_rows]` in `metric_dojo.py`);
  - teacher vectors, device tensors of the positive source gathered by
    card row (`contrastive_dojo.device_task`);
  - `SelfPairPositives`' device `SplitIds` anchors.

  Deck positives and neighbour tables are read on the host (numpy) by
  the drafters, and the option-novelty baseline is computed once on the
  host.

## Central decision S1 (accepted 2026-12-25): per-example data travels with the step

**Proposal:** the device keeps only fixed, run-long residents. Every
per-example value a loss needs (targets, teacher targets, option
candidates) is written by the planner into the `StepInput` and copied
with the step.

- **Why it's cheap.** A step's targets are a few bytes to ~1 KB per
  example. Even 1,024 masked-vector targets of 256 floats, or 1,024
  teacher vectors, are a few MB: well under 0.2 ms at the measured
  24.7 GiB/s pinned rate. Today's whole step copy is ~0.4 MB. On this GPU
  side streams never overlap compute (measured 2026-12-21), so the copy
  is serial: cheap, but not hidden.
- **What it removes:**
  - device label pools and their row maps;
  - window transfers to the device;
  - graph addresses that change per window;
  - the drop-and-rewind protocol;
  - most of the stage manager's VRAM bookkeeping.
- **What stays resident (fixed addresses for the whole run):** X, the
  model, the head banks with their optimizer state, the encoder
  optimizer, the step program's activations, and two device
  `StepInput` sets.
- **The stage manager stays, one level up.** It still decides which
  dojos and slices are active, and why: saturation, rotation,
  validation. A window becomes a **host-side** set of active metric
  data that the feeds plan from. Its budget is host RAM, not VRAM, and
  the 1000x-data future is met by windows from disk into host RAM.
- **Fallback, not built in v1:** a fixed device pool for a family whose
  per-step target bytes grow too large. The planner would write pool
  row indices into `StepInput` in place of values, and the stage
  manager would fill the pool's rows (fixed addresses, so graphs stay
  valid).

S1 changes the touchstone's "VRAM and windows" section. If accepted,
`plans/batch_routing_vision.md` gets a one-paragraph update.

## Components

### 1. Host windows (the stage manager, re-scoped, on the planning side)

- **What it owns.** Which feeds and slices are active, as today's
  policies decide. Under S1 a window is host-only, so changing one
  touches nothing on the device.
- **Accounting happens on the planning side, at plan time.** Right after
  `finish`, the manifest moves the feeds' cursors and goes to the stage
  manager as
  `record_step(counts: Mapping[str, int]) -> TrainingWindow | None`.
  Today's call is `record_step(dojo: str, examples: int)`, once per
  dojo. A window decided after step n's plan applies from step n+1's
  plan. The decision therefore lands at the same step index under the
  inline and the threaded runway, which keeps the determinism goal.
- **No drain and no rewind.** Steps already planned carry their own
  targets (S1), so they train correctly after the switch. The old
  window's host data can be released at once.
- **Rounds and validation** happen at known step indices, decided on the
  planning side as well.
- **No device transfers.** The only device copy left is the step's.

### 2. Example feeds (`src/dojos/resident/`, replace drafters)

A feed owns host metric tables, cursors and a card → examples index for
the current window. It serves examples to the dojos registered on it.
It is not a data source: it wraps a dojo's metric tables.

Two queries:
- **`draw`:** the next examples from the feed's cursor for one of its
  dojos (today's drafter behaviour). The cursor moves only through the
  manifest.
- **`serve_from_step`:** examples for one of its dojos that instances
  already in the step can answer. For example, Bear's cost regression is
  served by any Bear instance. This is what double-dipping uses.
  - Served examples are picked through the card index, not a cursor. The
    manifest records them separately (`served` ids), and they **do not
    move the cursor**.
  - Whether served examples count toward exhaustion and saturation is
    open question 6.
  - So is the popularity bias: staples and lands would be served far
    more often than rare cards. The composer's caps and weights are the
    lever for it.

An example is written through the builder: it adds instances and groups
when it needs new ones, and family rows that point at output rows.

**Holdout is checked per serving dojo.** A hidden card is dropped or
replaced by the Unknown placeholder before anything is picked (the
touchstone's rule). An instance placed by one dojo and served to
another must also pass the **serving** dojo's holdout and split:
`add_row` refuses an output row whose card is hidden from that dojo's
split. TRAIN and VALIDATION examples never share a step.

### 3. Step builder (`src/utils/step_planning/`, shared machinery)

The only writer of a `StepInput`. It:
- adds groups and instances (with their mods), and slots;
- adds family rows that point at instance or group rows, with their
  per-row settings and targets, refusing a row that breaks its dojo's
  holdout;
- adds contrastive positive pairs: explicit (row a, row b, weight)
  entries, up to a fixed number per family;
- enforces every budget (slots, instances, groups, family rows, pairs),
  and refuses anything over budget without changing the step;
- keeps segments by (game, chain), so the per-chain mods keep working;
- writes padding that is safe to compute on: padding instances have
  copies 1, each sits in its own padding group, and they have zero
  weight. A softmax over an all-masked row would give NaN and poison
  the batch (`GroupAttention`);
- `finish`es into the pinned ring slot (every array padded to its
  maximum, and the step's learning rate written in) and returns the
  `StepManifest`.

A strategy therefore cannot make an invalid step.

### 4. Step composer (Strategy: the research surface)

Decides what goes into a step, by calling feeds and the builder.
- **Pluggable.** Each composer has its own config, a discriminated union
  on `kind`, parsed into a typed spec.
- **Inputs:** the active feeds, the diet shares (read as example or
  loss-weight shares), the step's seeds and the builder.
- **Must be deterministic** given those inputs and the feeds' cursor
  states. `serve_from_step` reads the builder's instances, which the
  composer itself put there in a fixed order.
- **First training composer (`ReservedShares`):** the hybrid.
  - Reserve a share of the slots for deck examples from deck feeds.
  - Then fill card-level and contrastive family rows with
    `serve_from_step` over the instances already in the step.
  - Then a share for single-card `draw`s.
  - The rest goes to misfits.
  - Shares and serving caps are config.
- **Scoring composer (`DojoScoring`), fixed and not pluggable.** It puts
  one dojo's VALIDATION (or TEST) examples in each step, with negatives
  scoped to that dojo. Scores then never depend on what else shared the
  step, and round-to-round selection (the TEST tier, Gundam) stays
  comparable. Sweeps over VALIDATION orders become host windows of
  VALIDATION data, planned by this composer.

### 5. Runway (seam kept, payload changed)

- **`StepRequest` loses `dojo`:** the composer picks the dojos.
- **`take` returns the planned `StepInput` slot and its `StepManifest`.**
  The feeder uses the manifest for the ledger only; cursors and windows
  were already accounted at plan time. `release` keeps its copy-event
  rule.
- **`cancel_pending` and the rewind go away** (no drain needed under S1).
- **`send_views` goes away:** windows are decided on the planning side
  (component 1).
- **Runways:** `InlineRunway` and `ThreadedRunway` stay, with the new
  payload. Their bays become ring slots of `StepInput`. A process runway
  is not built: graph capture removes most of the contention it targeted.
  If a measurement still shows contention, the fixed-array `StepInput`
  makes a process boundary small.

### 6. Feeder (the training thread)

Per step:
1. take a `StepInput` slot;
2. copy it (pinned, side stream) into the next of two fixed device sets.
   The learning rate travels in it: writing a Python float into a device
   tensor is a pageable copy, which syncs on this ROCm setup;
3. replay the step program on that set;
4. release the slot with the copy's event;
5. record the manifest in the ledger.

Loss, baseline and fault tallies stay on the device and are read once
per log window, as today. Two graphs, one per device set, share one
memory pool; the alternative is a single graph with one fixed input set
plus a device-to-device copy. The spike decides.

### 7. Step program (the captured graph)

```
StepInput (device set)
  -> trunk: gather X by chunk id + vector edits (on-device generator)
            -> reader -> head -> context stage (attention within groups)  => E_inst [I_max, D]
  -> reductions: card gather | pooled group (copies-weighted) | options + context  => unit rows
  -> families: each a fixed block over its rows; head weights and per-dojo
               buffers gathered from the family's bank by each row's dojo slot
  -> per dojo slot (segment sums): value, baseline, finite flag
  -> loss = sum over dojos of weight_d * value_d / max(baseline_d, floor)   (today's normalisation)
  -> backward
  -> clip_grad_norm_ over the encoder and the banks
  -> encoder: AdamW(fused, capturable), lr from StepInput
  -> heads: masked bank AdamW (a dojo with no rows this step moves not at
            all: no momentum, no weight decay; a step count per slot)
```

- **Normalisation and faults.** Each dojo's value and baseline come from
  its own rows, as `DojoLoss` does today. InfoNCE's baseline (log of
  the negative count) now depends on what else is in the step, so it is
  computed from each row's own comparison set. Per-slot finite flags
  let the ledger blame the dojo that went non-finite, which feeds
  `fault_verdict` and quarantine. What the step does then is open
  question 7.
- **Contrastive comparison sets.**
  - An anchor row compares against every candidate row in scope **of the
    same level**: instance rows against instance rows, group rows
    against group rows.
  - The default scope is the whole step, configurable per family as
    `step`, `game` or `dojo`.
  - Positives are the builder's explicit pairs, carrying today's
    clique and star layouts and the `w_i * w_j` weights; pairs that are
    neither positive nor negative are masked.
  - **Teacher KL is the exception.** Its comparison set is forced to the
    rows its teacher covers (the same teacher space), because it
    compares teacher-vector cosines. It is not a free scope setting.
- **Banks hold more than weights.** Per slot, a bank holds:
  - the head;
  - the per-dojo buffers computed from TRAIN data (regression mean, std
    and location, class log prior, distribution log mean, multi-label
    rate logits, masked-vector means and stds);
  - an output-width mask for every vector family (distribution,
    multi-label, masked vector, class);
  - the loss kind where a family has a choice, such as MSE vs Huber.

  Heads are standardised within a family (one MLP width per bank).
  `reset_slot` re-initialises one dojo's head and clears its optimizer
  state in place, at fixed addresses (`head_reset_policy.py`'s resets).
- **Attention cost.** Today's group bias is a dense `[I_max, I_max]`, so
  mixed steps with whole decks grow it with the square of `I_max`.
  Keeping decks sliced, or switching to block-diagonal or
  variable-length attention, is a capacity decision (open question 8).
- **Graph-safe randomness and lifecycle**, from the November spike
  (`plans/step_planner.md`, "Later: graph capture"):
  - the generator is reset with `manual_seed`;
  - warm-up runs at lr scale 0 on a side stream, then capture;
  - `step.mode` (graph | eager) is a run-config choice, and eager runs
    the same program for tests and debugging.

## Contract manifest

```python
# src/utils/step_planning/step_input.py: the planner -> feeder -> graph boundary
@dataclass(frozen=True)
class StepShape:
    max_slots: int; max_instances: int; max_groups: int; max_segments: int
    vector_mods: int; family_rows: Mapping[FamilyKind, int]; family_pairs: Mapping[FamilyKind, int]  # fixed at capture

@dataclass(frozen=True, eq=False)
class TrunkArrays:                       # today's StepBuffers, per instance
    chunk_ids: Tensor      # int32 [P]
    weights: Tensor        # float32 [P]
    vector_selections: Tensor  # bool [V, P]
    instance_offsets: Tensor   # int32 [I + 1]: each instance's slots
    instance_rows: Tensor  # int64 [I]: card snapshot rows, -1 padding
    instance_cards: Tensor # int64 [I]: card ids (same-card masks, accounting)
    copies: Tensor         # float32 [I]; 1 on padding
    group_ids: Tensor      # int32 [I]; each padding instance in its own padding group
    absent: Tensor         # bool [I]
    group_games: Tensor    # int16 [G]
    segment_bounds: Tensor; segment_games: Tensor; segment_chains: Tensor; segment_count: Tensor

@dataclass(frozen=True, eq=False)
class FamilyBlock:                       # one per family; each family adds its own target fields
    dojo_slots: Tensor     # int32 [N_f]: the row's dojo's bank slot, -1 padding
    units: Tensor          # int32 [N_f, K_f]: output rows (instance or group index), -1 unused
    weights: Tensor        # float32 [N_f]: the row's loss weight (0 for padding)
    targets: Tensor        # the family's own target layout, [N_f, ...] (S1: values, not pool rows)

@dataclass(frozen=True, eq=False)
class PairBlock:                         # contrastive families only
    pairs: Tensor          # int32 [M_f, 2]: positive (anchor row, positive row), -1 padding
    pair_weights: Tensor   # float32 [M_f]: w_i * w_j today
    scope_ids: Tensor      # int32 [N_f]: the row's comparison scope (step, game, dojo or teacher space)

@dataclass(frozen=True, eq=False)
class StepInput:
    shape: StepShape; trunk: TrunkArrays
    families: Mapping[FamilyKind, FamilyBlock]; pairs: Mapping[FamilyKind, PairBlock]
    learning_rates: Tensor  # float32 [2]: encoder, heads (scheduled values for this step)
    @classmethod
    def allocate(cls, shape: StepShape, pinned: bool) -> "StepInput": ...
    def copy_to(self, device_set: "StepInput", stream: torch.cuda.Stream) -> CopyEvent: ...

@dataclass(frozen=True)
class StepManifest:                      # host bookkeeping, never copied to the device
    drawn: Mapping[str, ExampleSpan]     # dojo name -> the cursor span its draws consumed
    served: Mapping[str, np.ndarray]     # dojo name -> example ids served from the step (no cursor move)
    counts: Mapping[str, int]            # dojo name -> examples in this step (drawn + served)
    fill: StepFillCounts                 # slots, instances, groups, rows and pairs used per family

# src/utils/step_planning/step_builder.py: what composers and feeds write through
class StepBuilder:
    def add_group(self, game: GameId, chain: int) -> GroupRef: ...
    def add_instance(self, group: GroupRef, card: CardRef, copies: float, mods: InstanceMods) -> InstanceRef: ...
    def add_row(self, family: FamilyKind, dojo: str, units: Sequence[OutputRef], target: object, weight: float) -> RowRef: ...
        # raises HoldoutRefused for a card hidden from dojo's split
    def add_pair(self, family: FamilyKind, anchor: RowRef, positive: RowRef, weight: float) -> None: ...
    def room(self) -> StepRoom: ...                 # what is left of every budget
    def instances(self) -> Sequence[InstanceView]:  # in insertion order; what serve_from_step reads
    def finish(self, learning_rates: tuple[float, float]) -> StepManifest: ...  # writes the pinned slot
    # every add_* raises BudgetFull and leaves the step unchanged

# src/dojos/resident/example_feed.py
class ExampleFeed(Protocol):
    @property
    def dojos(self) -> frozenset[str]: ...
    def on_window(self, window: FeedWindow) -> None: ...  # new cursors and card index
    def draw(self, dojo: str, builder: StepBuilder, limit: int, seeds: SeedSequence) -> int: ...
    def serve_from_step(self, dojo: str, builder: StepBuilder, limit: int, seeds: SeedSequence) -> int: ...
    def advance(self, manifest: StepManifest) -> None: ...  # at plan time; only `drawn` moves cursors

# src/training/resident/step_composers.py: the research surface (Strategy)
class StepComposer(Protocol):
    def compose(self, feeds: Mapping[str, ExampleFeed], builder: StepBuilder,
                shares: DietShares, seeds: SeedSequence) -> None: ...
ComposerSpec = ReservedSharesSpec | ...   # discriminated union on `kind`; composer_of(spec) -> StepComposer
# DojoScoring: the fixed scoring composer (one dojo per step, negatives scoped to the dojo)

# src/training/resident/stage_manager.py (changed)
# record_step(counts: Mapping[str, int]) -> TrainingWindow | None   # at plan time, planning side

# src/training/resident/runway.py (changed)
# StepRequest(phase_index, step, window); take(step) -> RunwayStep(request, slot: StepInput, manifest)
# release(step, landed); read_counts(); stop()   (cancel_pending and send_views removed)

# src/training/resident/step_program.py: the feeder -> graph boundary
class StepProgram:
    def __init__(self, model: ChunkedCardModel, banks: FamilyBanks, shape: StepShape, mode: StepMode) -> None: ...
    def run(self, inputs: StepInput) -> None: ...   # replay (graph) or call (eager); no host sync
    def tallies(self) -> StepTallies: ...           # per dojo slot: value, baseline, finite; read per log window

# src/dojos/resident/families.py: what a dojo becomes
@dataclass(frozen=True)
class DojoDeclaration:
    name: str; feed: str; family: FamilyKind; settings: FamilyRowSettings  # temperature, scope, loss kind, ...
class FamilyBanks:                      # every family's head bank and per-dojo buffers, resident for the run
    def slot_of(self, dojo: str) -> int: ...
    def reset_slot(self, dojo: str) -> None: ...    # head and its optimizer state, in place
    def parameters(self) -> Iterator[nn.Parameter]: ...
```

Names such as `ExampleSpan`, `InstanceMods`, `OutputRef`, `StepRoom`,
`FeedWindow` and `FamilyRowSettings` are for the skeleton to derive. The
boundaries above are the commitment.

## Build order

1. **Spike (scratchpad, short GPU runs only):** capture today's trunk
   plus two families at the shake-out's B and P, and measure eager vs
   replay step time and host time. Also check a masked bank AdamW with
   per-slot step counts under capture on ROCm Windows. This gives a
   go/no-go before any refactor.
2. **`StepInput`, `StepBuilder` and `StepManifest`,** with one composer
   reproducing today's one-dojo steps. A golden test checks for
   identical trunk arrays under fixed seeds.
3. **Example feeds** over today's drafters, with `draw` first, then
   `serve_from_step`, the card → examples index and the per-dojo
   holdout check.
4. **Families and banks:** the metric readouts and contrastive objectives
   recast as batched families, run eagerly. Equivalence tests compare
   each against today's per-dojo `DojoLoss` (value and baseline) on
   single-dojo steps.
5. **Step program (eager),** then the feeder, the runway payload, the
   `DojoScoring` composer, and the stage manager re-scoped to host
   windows accounted at plan time (S1).
6. **Graph mode** behind `step.mode`, then the `ReservedShares` composer,
   then a benchmark against the shake-out's numbers.

## Open questions

1. ~~**S1**~~ **Decided 2026-12-25:** per-example targets (teacher vectors
   included) travel with the step, and the device holds only run-long
   residents.
2. **Decided 2026-12-27: family row and pair budgets** (`StepShape`)
   live in the composer's config, so each strategy sizes its own mix;
   changing them means a re-capture at run start. Heads are small next to
   the trunk, so budgets can be generous (padding rows weigh 0).
3. **Graph per device set:** two graphs sharing one memory pool, or one
   graph plus a device-to-device copy? The spike decides (technical only).
4. **Decided 2026-12-27: scoring** stays eager, through `DojoScoring`
   over the same `StepInput` and families with no backward; it is off the
   speed path.
5. **Decided 2026-12-27: picky consumers.** In v1 only the feed that adds
   an instance chooses its masks; masks placed for another dojo's benefit
   are a later composer feature.
6. **Decided 2026-12-27: served examples and the diet.** Only drawn
   examples count toward exhaustion and saturation (the cursor is the
   truth, so the stage manager's rotation is unchanged). Popularity bias
   is a per-card cap on serves per step, a composer config knob.
7. **Decided 2026-12-27: a non-finite dojo in a mixed step** skips the
   whole step in v1 (today's found-inf behaviour), blamed on the
   offending dojo through its per-dojo finite flag so quarantine still
   works. Zeroing just that slot's rows is a later refinement.
8. **Decided 2026-12-27: attention capacity: packed 256-row bins.**
   Metric deck examples already enter whole (every visible entry, one
   row per distinct card with its copies; `example_inputs.py`), and decks
   are capped at 256 entries, so deck size is bounded. The cost is the
   dense `[I_max, I_max]` bias over the whole step, which grows with the
   square of rows per step and is almost all masked. The builder packs
   groups (decks, slices, singles) into fixed bins of 256 rows, a group
   never split across bins, and attention runs per bin (`[bins, 256,
   256]`): a fixed shape for capture, and no variable-length kernel
   needed on ROCm. Contrastive slicing (`cross_slice`, `slice_match`) is
   a modelling choice and stays.
