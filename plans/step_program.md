# Step program: one graph for every dojo, mixed and double-dipped steps

Status: draft for discussion (2026-12-25; architect-critic pre-pass folded
in; vocabulary fixed 2026-12-27). It replaces `plans/process_runway.md`
(superseded) as step 3 of `plans/throughput_roadmap.md` and merges step 4,
graph capture, into it. It builds V2 of `plans/batch_routing_vision.md`
("pick, embed, route").

## Goal

A training step is **one fixed program**, captured once as a CUDA (HIP)
graph and replayed every step. Every dojo's work fits into it as data.
Requirements:
- **Mixed steps.** One step holds lessons for many dojos, over decks and
  singles together.
- **Double-dipping.** One card embedding can be read by any number of
  lessons.
- **Research-friendly planning.** How a step is composed is a pluggable
  Strategy, and no strategy can produce an invalid step.
- **Determinism.** A step depends only on its seeds and the feeds'
  cursor states, never on timing or on which runway planned it.

What this buys:
- the training thread's ~6.5 ms of per-op host work per step becomes a
  copy and a replay;
- the planner-thread GIL contention mostly disappears with it, because
  one side of it stops churning the GIL;
- unused lesson room gets filled by double-dipping, not wasted.

Out of scope:
- how the stage manager chooses windows (its policies stay as they are);
- VRAM pool sizing beyond v1's fixed budgets;
- a deck embedding as a model output (a later, downstream task);
- the same-card-as-its-own-negative question (`src/dojos/TODO.md`);
- graphed scoring (scoring stays eager in v1).

## Vocabulary (fixed 2026-12-27)

> A step embeds a batch of decks and singles into card embeddings, then
> each grader class (a readout or objective) grades the lessons routed to
> its dojos.

- **Step:** one forward and backward pass. It has two parts, the batch
  and the lessons. ("Batch" never means a whole step.)
- **The batch:** what gets embedded.
  - **Deck:** any set of cards that attend to each other: a real deck, a
    slice, an odd-one-out set, a contrastive collection. Two slices of
    deck #812 are two decks of the batch. Where it matters, "deck #812"
    is the deck-box data and "a batch deck" is the step's.
  - **Single:** a deck of one card.
  - **Card:** one card placed in one deck or single, with its mods and
    its copy count (a multiset count, not repeated cards). Bear in deck A
    and Bear alone are two cards of the batch. Every card is its own pass
    through the trainable model: with a multi-card model the same card
    embeds differently in every deck, so cards are never shared or
    deduplicated. The only shared input is X, the frozen BERT features,
    gathered by index. The catalog card is the card's **card id**.
  - **Card embedding:** the model's one output per card (`E [C_max, D]`),
    as a BERT model gives one embedding per token. There is no deck
    embedding output: a dojo that reads a whole deck pools its cards'
    embeddings inside its own head.
- **Lesson:** one thing to be graded. It names its dojo, the card
  embeddings (or the deck) it reads, its answer (S1: the value itself)
  and a weight. A contrastive lesson reads two or more: an anchor and its
  positive. Double-dipping is several lessons reading the same card.
- **Dojos stay the resident dojos:** `MetricDojo` (a reduction and a
  readout) and `ContrastiveDojo` (a style and an objective), with their
  configs and recipes unchanged. `mtg.cmc` is still a `MetricDojo` with a
  `RegressionReadout`. No new dojo hierarchy.
- **Grader:** the code similar dojos share, which already exists as the
  readout and objective classes: `RegressionReadout`, `ClassReadout`,
  `DistributionReadout`, `MultiLabelReadout`, `MaskedVectorReadout`,
  `OptionChoiceReadout`, `InfoNceObjective`, `TeacherKlObjective`, plus
  odd-one-out's own grading. These cover the 230 dojos of
  `configs/resident_v2/scale_full.yaml`. Each grader class gains a
  batched grading: the step program grades every lesson of that class in
  one call. "All regression dojos" means every `MetricDojo` whose readout
  is a `RegressionReadout`; it is referred to by the class name.
- **Head bank:** one per grader class, every dojo of the class with its
  head (and per-dojo buffers) stacked in it, picked by the dojo's **head
  index**.
- **What the other resident parts become:** the reductions become what a
  lesson reads (`CardReduction`: one card; `PooledReduction`: a deck,
  pooled in the head; `PairReduction`: two decks; `OptionsReduction`: a
  context deck plus option cards). The contrastive styles become mostly
  feed logic (which cards, decks and pairs a lesson uses). The drafters
  become the example feeds.
- **Example feed:** serves examples to one or more dojos that read the
  same metric tables. One MTG deck feed, for example, serves all nine MTG
  deck kinds. It is not a data source: dojos still name metrics, never
  data sources. An example becomes cards and decks in the batch plus one
  or more lessons.
- **Engineering terms, out of design talk:** a **slot** is one of a
  card's chunks (fields), what mods act on; a **bin** is a fixed run of
  256 card positions that decks are packed into for attention; **padding**
  is unused room, weight 0.

## Current contracts this replaces or builds on (cited)

These use today's names (rows, groups, units), not the vocabulary above.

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
  `GroupAttention` keeps rows within their group by a dense `[B, B]`
  bias and adds log(copies) to each key's score.
- **Metric deck examples enter whole** today: every visible entry, one
  row per distinct card with its copies (`example_inputs.py`). Decks are
  capped at 256 entries. Slicing is a contrastive style (`cross_slice`,
  `slice_match`, `deck_slices`), a modelling choice that stays.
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

**Decision:** the device keeps only fixed, run-long residents. Every
answer a lesson needs (targets, teacher targets, option candidates) is
written by the planner into the `StepInput` and copied with the step.

- **Why it's cheap.** A lesson's answer is a few bytes to ~1 KB. Even
  1,024 masked-vector targets of 256 floats, or 1,024 teacher vectors,
  are a few MB: well under 0.2 ms at the measured 24.7 GiB/s pinned
  rate. Today's whole step copy is ~0.4 MB. On this GPU side streams
  never overlap compute (measured 2026-12-21), so the copy is serial:
  cheap, but not hidden.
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
- **Fallback, not built in v1:** a fixed device pool for a grader class
  whose per-step answer bytes grow too large. The planner would write
  pool indices into `StepInput` in place of values, and the stage
  manager would fill the pool (fixed addresses, so graphs stay valid).

S1 changes the touchstone's "VRAM and windows" section:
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
  answers (S1), so they train correctly after the switch. The old
  window's host data can be released at once.
- **Rounds and validation** happen at known step indices, decided on the
  planning side as well.
- **No device transfers.** The only device copy left is the step's.

### 2. Example feeds (`src/dojos/resident/`, replace drafters)

A feed owns host metric tables, cursors and a card id → examples index
for the current window. It serves examples to the dojos registered on
it. It is not a data source: it wraps a dojo's metric tables.

Two queries:
- **`draw`:** the next examples from the feed's cursor for one of its
  dojos (today's drafter behaviour). It adds the decks and singles the
  examples need, and their lessons. The cursor moves only through the
  manifest.
- **`serve_from_step`:** lessons for one of its dojos that cards already
  in the batch can answer. For example, Bear's cost regression can be
  answered by any Bear card. This is what double-dipping uses.
  - Served examples are picked through the card id index, not a cursor.
    The manifest records them separately (`served` ids), and they **do
    not move the cursor** and do not count toward exhaustion or
    saturation (decided 2026-12-27: the cursor is the truth).
  - Popularity bias (staples and lands served far more than rare cards)
    is held down by a per-card cap on serves per step, a composer knob.

**Holdout is checked per grading dojo.** A hidden card is dropped or
replaced by the Unknown placeholder before anything is picked (the
touchstone's rule). A card placed for one dojo and read by another's
lesson must also pass the **reading** dojo's holdout and split:
`add_lesson` refuses a lesson reading a card whose card id is hidden from
that dojo's split. TRAIN and VALIDATION examples never share a step.

**Masks are placed by the feed that adds a card** (v1, decided
2026-12-27). A masked-field dojo reads only cards masked for it; masks
placed for another dojo's benefit are a later composer feature.

### 3. Step builder (`src/utils/step_planning/`, shared machinery)

The only writer of a `StepInput`. It:
- adds decks (singles included) and their cards, with mods and copies,
  and the cards' slots;
- adds lessons that read cards or decks, with their per-lesson settings
  and answers, refusing a lesson that breaks its dojo's holdout;
- enforces every budget (slots, cards, decks, bins, lessons per dojo
  class), and refuses anything over budget without changing the step;
- **packs decks into bins:** each deck goes whole into one 256-card bin
  (a deck never splits; decks are capped at 256 cards), singles filling
  the gaps, and each card gets its bin position;
- keeps segments by (game, chain), so the per-chain mods keep working;
- writes padding that is safe to compute on: padding cards have
  copies 1, each sits in its own padding deck, and they have zero
  weight. A softmax over an all-masked row would give NaN and poison
  the step (`GroupAttention`);
- `finish`es into the pinned ring slot (every array padded to its
  maximum, and the step's learning rates written in) and returns the
  `StepManifest`.

A strategy therefore cannot make an invalid step.

### 4. Step composer (Strategy: the research surface)

Decides what goes into a step, by calling feeds and the builder.
- **Pluggable.** Each composer has its own config, a discriminated union
  on `kind`, parsed into a typed spec. The config includes the step's
  lesson budget per grader class (`StepShape`, decided 2026-12-27);
  changing them means a re-capture at run start. Heads are small next to
  the trunk, so budgets can be generous.
- **Inputs:** the active feeds, the diet shares (read as example or
  lesson-weight shares), the step's seeds and the builder.
- **Must be deterministic** given those inputs and the feeds' cursor
  states. `serve_from_step` reads the builder's cards, which the
  composer itself put there in a fixed order.
- **First training composer (`ReservedShares`):** the hybrid.
  - Reserve a share of the cards for deck examples from deck feeds.
  - Then add card-level and contrastive lessons with `serve_from_step`
    over the cards already in the batch.
  - Then a share for single-card `draw`s.
  - The rest goes to misfits.
  - Shares and serving caps are config.
- **Scoring composer (`DojoScoring`), fixed and not pluggable.** It puts
  one dojo's VALIDATION (or TEST) examples in each step, with negatives
  scoped to that dojo. Scores then never depend on what else shared the
  step, and round-to-round selection (the TEST tier, Gundam) stays
  comparable. Sweeps over VALIDATION orders become host windows of
  VALIDATION data, planned by this composer. Scoring runs eagerly
  (decided 2026-12-27), through the same `StepInput` and graders
  with no backward.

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
   The learning rates travel in it: writing a Python float into a device
   tensor is a pageable copy, which syncs on this ROCm setup;
3. replay the step program on that set;
4. release the slot with the copy's event;
5. record the manifest in the ledger.

Loss, baseline and fault tallies stay on the device and are read once
per log window, as today. Two graphs, one per device set, share one
memory pool (decided 2026-12-27 on the spike: the second graph costs
~72 MiB at B 1,024; one graph plus a device-to-device copy measured
0.1 ms a step slower).

**One graph runs at a time** on ROCm Windows: a replay blocks the host
(with the GIL released) until the previous graph has finished, then
launches in ~0.03 ms. The host therefore runs at most one step ahead.
The feeder queues the next step's copy before it replays, and the set it
copies into belongs to the graph that has just finished, so the two
sets never race.

### 7. Step program (the captured graph)

```
StepInput (device set)
  -> trunk: gather X by chunk id, slot weights, vector edits (on-device generator)
            -> reader -> head                                   => one vector per card
  -> attention: cards laid out in bins [bins, 256, D]; each card attends only
                to its own deck (bias -inf elsewhere, + log(copies) on keys)
                                                                => E [C_max, D] card embeddings
  -> graders (readout and objective classes): each grades its lessons in one
                   batched call: gather the embeddings each lesson reads (a deck
                   lesson pools its deck's cards, copies-weighted, inside the
                   grader); head weights and per-dojo buffers gathered from the
                   class's head bank by each lesson's head index
  -> per dojo (segment sums over its lessons): value, baseline, finite flag
  -> loss = sum over dojos of weight_d * value_d / max(baseline_d, floor)   (today's normalisation)
  -> backward
  -> clip_grad_norm_ over the encoder and the head banks
  -> encoder: AdamW(fused, capturable), lr from StepInput
  -> heads: masked bank AdamW (a dojo with no lessons this step moves not
            at all: no momentum, no weight decay; a step count per head)
```

- **Normalisation and faults.** Each dojo's value and baseline come from
  its own lessons, as `DojoLoss` does today. InfoNCE's baseline (log of
  the negative count) now depends on what else is in the step, so it is
  computed from each lesson's own comparison set. Per-dojo finite flags
  let the ledger blame the dojo that went non-finite, which feeds
  `fault_verdict` and quarantine. A non-finite step is skipped whole in
  v1 (today's found-inf behaviour, decided 2026-12-27); zeroing just
  that dojo's lessons is a later refinement.
- **Contrastive comparison sets.**
  - An anchor compares against every candidate of the same kind in
    scope: card embeddings against card embeddings, pooled decks against
    pooled decks (pooled inside the class, as above).
  - The default scope is the whole step, configurable per dojo as
    `step`, `game` or `dojo`.
  - Positives are the lessons' explicit (anchor, positive) pairs,
    carrying today's clique and star layouts and the `w_i * w_j`
    weights. A candidate that is the anchor's positive in another lesson
    is neither positive nor negative for this one: it is masked.
  - **Teacher KL is the exception.** Its comparison set is forced to the
    cards its teacher covers (the same teacher space), because it
    compares teacher-vector cosines. It is not a free scope setting.
- **Head banks hold more than weights.** Per dojo, a bank holds:
  - the head;
  - the per-dojo buffers computed from TRAIN data (regression mean, std
    and location, class log prior, distribution log mean, multi-label
    rate logits, masked-vector means and stds);
  - an output-width mask for every vector-shaped class (distribution,
    multi-label, masked vector, class);
  - the loss kind where a class has a choice, such as MSE vs Huber.

  Heads are standardised within a grader class (one MLP width per bank).
  `reset_head` re-initialises one dojo's head and clears its optimizer
  state in place, at fixed addresses (`head_reset_policy.py`'s resets).
- **Attention in bins** (decided 2026-12-27). Today's bias is dense over
  every card of the step and almost all masked, so its cost grows with
  the square of cards per step. Packing decks into fixed 256-card bins
  and attending per bin keeps a fixed shape for capture, and needs no
  variable-length kernel on ROCm. At 4,096 cards that is 16 bins of 65k
  entries, about 1 M instead of 16 M.
- **Graph-safe randomness and lifecycle**, from the November spike
  (`plans/step_planner.md`, "Later: graph capture"):
  - the generator is reset with `manual_seed`;
  - warm-up runs at lr scale 0 on a side stream, then capture;
  - `step.mode` (graph | eager) is a run-config choice, and eager runs
    the same program for tests and debugging.
  - from the 2026-12-27 spike: the program returns detached tensors (an
    output still tied to autograd keeps the warm-up's graph alive, and
    capture then segfaults in `hipStreamEndCapture`, with no Python
    error); nothing in it reads the device (`F.one_hot` checks its range
    on the device, so use a comparison against `arange`);
  - graph and eager are bitwise equal (tallies and weights, 30 steps,
    dropout included) only under `torch.use_deterministic_algorithms`.
    Without it eager is not repeatable even against itself (the atomic
    adds in indexing's backward). Equivalence tests run deterministic;
    training does not (it costs ~1.2 ms a step).

### Measured (spike, 2026-12-27)

A synthetic step at the shake-out's sizes (B 1,024 cards, P 24,576
slots, ~9,500 real), with today's mean reader and residual MLP head, 9
InfoNCE dojos and 37 regression heads in one bank (1,024 + 512 lessons).
GPU ms a step:

| | no attention | binned attention |
|---|---|---|
| today's reduction (one padding segment) | 8.9 | 12.6 |
| padding split into pieces, eager | 4.9 GPU (6.1 wall, host-bound) | 8.7 GPU (11.2 wall, host-bound) |
| padding split into pieces, graph replay | 5.6 | 9.2 |

- **The trunk's reduction was most of the step.** `segment_reduce` runs
  each segment serially, and the padding tail (~15k slots) is one
  segment: 3.6 ms. Split into P / 64 pieces it takes 0.11 ms, with the
  cards' sums bitwise equal. Built into today's `ChunkBatch`
  (2026-12-27). On today's trainer (the shake-out's a9 config, 4,000
  steps) the GPU's own work per step fell from 7.1 to 4.3 ms (probed
  steps), but the wall did not move (~7.5 ms): the step is now
  host-bound (GPU still busy at a step's start 0.4% of the time, was
  86%; host 6.7 ms a step). The host floor is what graph replay removes.
- **With that fixed, graph replay pays** by taking the host from ~6 ms
  to ~0.03 ms a step; the GPU is then the floor (5.6 ms).
- **Attention's cost is the layers' fp32 linears,** not the attention
  core (the core is ~0.6 ms of the 4.2 ms forward + backward at
  B 1,024, and 9.2 ms at 4,096). Bins beat today's dense bias only a
  little at 1,024 (4.2 vs 4.6 ms), but dense grows with B squared.
- The masked bank AdamW captures, and a head with no lessons does not
  move. The encoder's fused capturable AdamW takes its lr and `found_inf`
  as device tensors. A warm-up at lr 0 leaves every weight bitwise
  unchanged.

## Contract manifest

```python
# src/utils/step_planning/step_input.py: the planner -> feeder -> graph boundary
@dataclass(frozen=True)
class StepShape:                         # fixed at capture; from the composer's config
    max_slots: int; max_cards: int; max_decks: int; bins: int; max_segments: int
    vector_mods: int; lessons: Mapping[type[Grader], int]

@dataclass(frozen=True, eq=False)
class BatchArrays:                       # today's StepBuffers, per card
    chunk_ids: Tensor      # int32 [P]
    weights: Tensor        # float32 [P]
    vector_selections: Tensor  # bool [V, P]
    card_offsets: Tensor   # int32 [C + 1]: each card's slots
    card_rows: Tensor      # int64 [C]: card snapshot rows, -1 padding
    card_ids: Tensor       # int64 [C]: catalog card ids (same-card masks, accounting)
    copies: Tensor         # float32 [C]; 1 on padding
    deck_ids: Tensor       # int32 [C]; each padding card in its own padding deck
    bin_positions: Tensor  # int32 [C]: each card's place in the [bins * 256] layout
    absent: Tensor         # bool [C]
    deck_games: Tensor     # int16 [K]
    segment_bounds: Tensor; segment_games: Tensor; segment_chains: Tensor; segment_count: Tensor

@dataclass(frozen=True, eq=False)
class LessonBlock:                       # one per grader class; each class adds its own answer fields
    head_indices: Tensor   # int32 [N]: the lesson's dojo's index in the class's head bank, -1 padding
    reads: Tensor          # int32 [N, R]: card (or deck) indices the lesson reads, -1 unused;
                           #   contrastive: [anchor, positive]; option choice: context deck + options
    weights: Tensor        # float32 [N]: the lesson's weight (0 for padding)
    answers: Tensor        # the class's own answer layout, [N, ...] (S1: values, not pool indices)
    scope_ids: Tensor | None  # int32 [N]: contrastive classes: the comparison scope

@dataclass(frozen=True, eq=False)
class StepInput:
    shape: StepShape; batch: BatchArrays
    lessons: Mapping[type[Grader], LessonBlock]
    learning_rates: Tensor  # float32 [2]: encoder, heads (scheduled values for this step)
    @classmethod
    def allocate(cls, shape: StepShape, pinned: bool) -> "StepInput": ...
    def copy_to(self, device_set: "StepInput", stream: torch.cuda.Stream) -> CopyEvent: ...

@dataclass(frozen=True)
class StepManifest:                      # host bookkeeping, never copied to the device
    drawn: Mapping[str, ExampleSpan]     # dojo name -> the cursor span its draws consumed
    served: Mapping[str, np.ndarray]     # dojo name -> example ids served from the step (no cursor move)
    counts: Mapping[str, int]            # dojo name -> examples in this step (drawn + served)
    fill: StepFillCounts                 # slots, cards, decks, bins and lessons per class used

# src/utils/step_planning/step_builder.py: what composers and feeds write through
class StepBuilder:
    def add_deck(self, game: GameId, chain: int) -> DeckRef: ...          # a single is a deck of one
    def add_card(self, deck: DeckRef, card_id: CardId, copies: float, mods: CardMods) -> CardRef: ...
    def add_lesson(self, dojo: str, reads: Sequence[CardRef | DeckRef],
                   answer: object, weight: float) -> None: ...
        # raises HoldoutRefused for a read card hidden from dojo's split
    def room(self) -> StepRoom: ...                 # what is left of every budget
    def cards(self) -> Sequence[CardView]:          # in insertion order; what serve_from_step reads
    def finish(self, learning_rates: tuple[float, float]) -> StepManifest: ...  # packs bins, writes the pinned slot
    # every add_* raises BudgetFull and leaves the step unchanged

# src/dojos/resident/example_feed.py
class ExampleFeed(Protocol):
    @property
    def dojos(self) -> frozenset[str]: ...
    def on_window(self, window: FeedWindow) -> None: ...  # new cursors and card id index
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
    def __init__(self, model: ChunkedCardModel, banks: HeadBanks, shape: StepShape, mode: StepMode) -> None: ...
    def run(self, inputs: StepInput) -> None: ...   # replay (graph) or call (eager); no host sync
    def tallies(self) -> StepTallies: ...           # per dojo: value, baseline, finite; read per log window

# src/dojos/resident/graders.py: what the readouts and objectives share
# MetricDojo and ContrastiveDojo stay the dojos (one object per configured dojo); each now
# also carries its feed name and head index. Their readout or objective class is its grader.
class Grader(Protocol):                  # RegressionReadout, ..., InfoNceObjective, TeacherKlObjective, odd-one-out
    @classmethod
    def grade(cls, bank: HeadBank, lessons: LessonBlock, embeddings: Tensor,
              batch: BatchArrays) -> DojoTallies: ...
        # every lesson of this class in one batched pass; per-dojo state lives in the bank,
        # never on the class
class HeadBank:                          # one per grader class: its dojos' heads and buffers, resident for the run
    def reset_head(self, dojo: str) -> None: ...    # head and its optimizer state, in place
    def parameters(self) -> Iterator[nn.Parameter]: ...
class HeadBanks:                         # every class's bank
    def bank_of(self, grader: type[Grader]) -> HeadBank: ...
    def parameters(self) -> Iterator[nn.Parameter]: ...
```

Names such as `ExampleSpan`, `CardMods`, `StepRoom`, `FeedWindow` and
`DojoTallies` are for the skeleton to derive. The boundaries above are
the commitment.

## Build order

1. **`StepInput`, `StepBuilder` and `StepManifest`,** with one composer
   reproducing today's one-dojo steps. A golden test checks for
   identical batch arrays under fixed seeds (bin positions aside).
2. **Example feeds** over today's drafters, with `draw` first, then
   `serve_from_step`, the card id → examples index and the per-dojo
   holdout check.
3. **Graders and head banks:** the metric readouts and contrastive
   objectives gain batched grading over head banks, run eagerly. Equivalence
   tests compare each against today's per-dojo `DojoLoss` (value and
   baseline) on single-dojo steps.
4. **Step program (eager),** then the feeder, the runway payload, the
   `DojoScoring` composer, and the stage manager re-scoped to host
   windows accounted at plan time (S1).
5. **Graph mode** behind `step.mode`, then the `ReservedShares` composer,
   then a benchmark against the shake-out's numbers.

## Open questions

None open.

Decided (2026-12-25 to 12-27), folded into the components above: S1
(answers travel with the step); lesson budgets in the composer's config;
eager scoring; masks placed by the adding feed; only drawn examples
count toward exhaustion, with a per-card serve cap; a non-finite step is
skipped whole and blamed per dojo; attention in packed 256-card bins;
card embeddings are the only model output; two graphs sharing one pool
(the spike, 2026-12-27: go).
