# Step program: one graph for every dojo, mixed and double-dipped steps

**Archived 2026-12-29: built** (build steps 1-5 on `chunk_refactor`).
Current state is in `src/training/resident/README.md`,
`src/dojos/resident/README.md` and `src/utils/step_planning/README.md`;
source docstrings still cite this file's component numbers. Its "Later:
dense contrastive lessons" section moved to `src/training/TODO.md`.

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

Built (build step 1): `StepInput`, `StepShape`, `DeckBins`,
`StepBuilder` and `StepManifest`; see `src/utils/step_planning/README.md`.
Adds are vectorized: `add_examples` plans a peek against the room left
(today's planner, policy and mods), `add_lessons` adds a class's block.
Lesson blocks are keyed by `GraderName` (the class's name: src/dojos
imports step_planning). Bins are sized `bins_for_cards(C)` (first fit
never refuses then); a tighter count is an attention-cost question for
when attention is on.

The holdout check (`HoldoutRefused`, one `VisibleCards` per step),
`cards()` (a `StepCards` of arrays) and the manifest's `served` ids are
built (build step 2). The deck cap of 256 is checked at run assembly
(build step 4).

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
2. copy it (pinned, side stream) into the fixed device set (one set and
   one graph as built in 5b; the two-set design below is kept for 5c).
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
                   lesson pools its deck's cards inside the grader, as today's
                   UnitPool: rows alike, copies reach the encoder, not the pool;
                   an EMPTY_UNIT_READ reads the head's placeholder); head weights and per-dojo buffers gathered from the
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
    weights. The same card (or slice match's same multiset) in another
    lesson is masked, as today; a candidate that is the anchor's positive
    in another lesson stays a negative (decided 2026-12-28: expected to
    wash out with volume; negative sampling policies are an experiment
    in experiments/TODO.md).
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

### Head banks: one per head shape (decided 2026-12-28)

Heads of one grader class differ in shape (reduction width: 1x, 2x or
3x the embedding for a card or deck, a pair, options; the dojo's
`hidden`; its output size), and a bank is one batched matmul, so a
bank holds the heads of one **head shape**: grader class, reduction,
hidden and output size. Dojos of one shape share a bank; lesson blocks
are keyed by the same head shape (its `GraderName` names it). This
favours configs whose dojos share shapes; head tuning is not a goal
(the embedding is), and heads are reset as a research option. Not
chosen: padding a class to its largest shape (wasted compute, output
masks); one head per dojo, looped (~20 small kernels a dojo, ~10 ms a
step at 100 dojos), a distant nice-to-have for custom heads.

## Contract manifest

```python
# src/utils/step_planning/ (step_input, step_builder, visible_cards, card_codes) and
# src/dojos/resident/ (example_feed, card_examples, lesson_scopes, head_shapes): BUILT
# (build steps 1 and 2; see their READMEs). Composers use: StepBuilder(planner, target,
# visible), add_examples, add_lessons, add_served_lessons, cards() -> StepCards, finish
# -> StepManifest(split, adds, fill, served); ExampleFeed.draw(dojo, builder, limit,
# seeds), serves(dojo), serve_from_step(dojo, builder, limit, per_card, seeds),
# on_window, advance; every dojo's lesson_writer(scopes: ScopeNumbering).

# src/training/resident/step_composers.py: the research surface (Strategy). BUILT (5a)
class StepComposer(Protocol):
    mixes: bool                          # takes MixOrders (else DojoOrders)
    def open_phase(self, sampler: DietSampler) -> None: ...
    def compose(self, order: StepOrder, builder: StepBuilder,
                seeds: SeedSequence) -> int: ...   # added: examples and served lessons
# StepOrder = DojoOrder(dojo) | MixOrder(active) (step_orders.py); the `step: composer:`
# union ComposerSettings = DojoOrderSettings | ShareSettings (step_spec.py), built into
# DojoOrderComposer(feeds) | ReservedShares(feeds, members, serving_order, settings)
# DojoScoring: the fixed scoring composer (one dojo per step, negatives scoped to the dojo)

# src/training/resident/stage_manager.py (changed, BUILT)
# record_steps(examples: Mapping[str, int]) -> TrainingWindow | None

# src/training/resident/runway.py (changed)
# StepRequest(phase_index, step, window); take(step) -> RunwayStep(request, slot: StepInput, manifest)
# release(step, landed); read_counts(); stop()   (cancel_pending and send_views removed)

# src/training/resident/step_program.py: the feeder -> graph boundary
class StepProgram:                       # BUILT (build steps 4a, 5)
    def __init__(self, model: ChunkedCardModel, assembly: ProgramAssembly, banks: HeadBanks,
                 shape: StepShape, learning: ProgramLearning,
                 scoring_shape: StepShape | None = None) -> None: ...
        # assembly: assembler and vector-edit generator; learning: encoder AdamW, ProgramLoss.of
        # (weighting, max_grad_norm), the BankAdamW factory (built over the program's banks)
    def run(self, inputs: StepInput, dojos=None, held=False) -> None: ...   # no host sync
    def tallies(self) -> StepTallies: ...           # per dojo: value, baseline, finite; read per log window
    generator: torch.Generator                      # the vector edits' (a graph registers it)
    def make_capturable(self) -> None: ...          # the encoder AdamW's groups
# src/training/resident/step_graph.py: StepRunner (run(lessons), release()) = EagerRunner |
# StepGraph (captured once per phase, replayed; CaptureFault on a failed capture)

# src/dojos/resident/graders.py: what the graders share. A grader is an instance per head
# shape, built by grader_of(shape) (grader_registry.py) from the shape's grader and
# reduction class names: metric graders compose an input read (by reduction) and a
# lesson loss (by readout); per-dojo state lives in the bank, never on the grader.
# MetricDojo and ContrastiveDojo stay the dojos (one object per configured dojo).
class Grader(Protocol):
    def grade(self, bank: HeadBank, lessons: LessonBlock, embeddings: Tensor,
              batch: BatchArrays) -> DojoTallies: ...
        # every lesson of the block in one batched pass; DojoTallies(values, baselines,
        # weights, finite) per head, means over each dojo's lessons (tallies_of)
class HeadBank:                          # one per HeadShape (src/dojos/resident/head_shapes.py): its dojos' heads and buffers
    def reset_head(self, dojo: str) -> None: ...    # the head in place; a trained bank's goes
        # through BankAdamW.reset_head(bank, dojo), which also clears its optimizer state
    def parameters(self) -> Iterator[nn.Parameter]: ...
class HeadBanks:                         # every class's bank
    def bank_of(self, shape: HeadShape) -> HeadBank: ...   # keyed by shape.name; its grader
        # is grader_of(shape)
    def parameters(self) -> Iterator[nn.Parameter]: ...
```

Names such as `ExampleSpan`, `CardMods`, `StepRoom`, `FeedWindow` and
`DojoTallies` are for the skeleton to derive. The boundaries above are
the commitment.

## Build order

Build step 1 (`StepInput`, `StepBuilder`, `StepManifest`,
`SingleDojoComposer`, golden test) is built.

2. **Example feeds and lesson layouts:** built (head shapes, metric
   and contrastive lessons, feeds, serving from the step, the holdout
   check, lesson scopes; READMEs in `src/dojos/resident/`, `metric/`,
   `contrastive/` and `src/utils/step_planning/`).
3. **Graders and head banks:** the metric readouts and contrastive
   objectives gain batched grading of those lesson blocks over head
   banks (one per head shape), run eagerly. Equivalence
   tests compare each against today's per-dojo `DojoLoss` (value and
   baseline) on single-dojo steps. Two constraints (2026-12-28), so a
   dense contrastive lesson stays additive later:
   - contrastive graders compute one similarity matrix over the step's
     reads with masks for positives, negatives and scope; never a loop
     over pairs;
   - nothing shared assumes the rectangular `[lessons, k]` read layout
     (shared code reads flat reads; the rectangle's gather is opt-in), so
     a ragged layout (flat reads plus a lesson id per read) can be added
     as a new head shape without touching the others.
   Built: head banks, `unit_vectors`/`tallies_of`, the metric and
   contrastive graders and `grader_of` (READMEs in `src/dojos/resident/`,
   `metric/`, `contrastive/`).
4. **Step program (eager)** (built: `StepProgram`, `BankAdamW`,
   `assembled_arrays`; README in `src/training/resident/`), then the feeder, the runway payload, the
   `DojoScoring` composer, and the stage manager re-scoped to host
   windows accounted at plan time (S1). The head banks' masked AdamW
   owns their optimizer state, and `reset_head` clears a dojo's there.
   Assembly also builds each step
   split's `VisibleCards`, one `ScopeNumbering` for the writers, and
   keeps decks over `BIN_WIDTH` (256) cards out of every split (the deck
   cap, in `DeckTable`; interim, `src/data_refinement/deck_box/TODO.md`).
   **The new loop (decided 2026-12-28 with the user):** the step
   program's engine beside today's, in one shared `ResidentTrainer`
   loop (4d; the old engine and today's dojo paths stay as examples
   until the refactor earns confidence; then they are deleted), chosen
   by a run-config switch (`run: engine:`). Head banks stay in VRAM (no head
   tiers; active vs inactive dojos is a later increment). A new
   checkpoint format (model, banks, encoder and bank optimizer state),
   no backwards compatibility. One dojo per step in step 4 (today's
   round schedule), `ReservedShares` and double-dipping in step 5.
   Slices:
   - **4b `StepFeeder`** (`src/training/resident/step_feeder.py`): the
     run's feeds (`DrafterFeed` per dojo), its planner, one pinned host
     `StepInput` and one device set (inline: the training thread plans;
     the threaded runway moves to `StepInput` with graph mode, step 5),
     `VisibleCards` per split. `train_step(dojo, seeds, rates) ->
     StepManifest | None`: a TRAIN builder, the dojo's draw, finish,
     `advance`, the copy. `StepProgram.score(inputs) -> StepTallies`:
     the same forward and graders, no backward, under `no_grad`.
     *Built (see `src/training/resident/README.md`: `step_feeder.py`;
     `score` takes the scoring pass's generator).*
   - **4c `ProgramScoring`** (*built*, `program_scoring.py`, behind
     `SplitScorer`'s `StepLosses`): a dojo's VALIDATION or TEST scoring passes
     (today's scoring draws and seeds) through the feeder's scoring
     builder and `StepProgram.score`, summed as `LossSums`, behind the
     interface `RoundValidation` already scores through.
   - **4d the `StepEngine` seam** (*built*: see `src/training/resident/README.md`;
     the user chose, 2026-12-28, one shared
     loop over a second copy): `ResidentTrainer` keeps phases, rounds,
     faults, validation, sweeps, round scoring, checkpoints and logs;
     what a step is moves behind a Strategy, `StepEngine`
     (`step_engines.py`): `depth` (steps requested ahead), `scorer`
     (the run's `SplitScorer`), `open_phase(phase, phase_index,
     encoder)`, `has_head(dojo)`, `train_heads()`, `request(StepRequest)`, `take(dojo, step, rates,
     ledger) -> int` (examples kept), `clear_gradients()`,
     `leave_window()` (before a decided window is entered),
     `enter_window(window, views)`, `read_counts() -> RunwayCounts`,
     `reset_head(dojo) -> bool`, `stop()`. `RunwayEngine`
     (`runway_engine.py`) is today's path moved out of the trainer
     unchanged (runway, copies, `TrainingStep`, `PlannedScoring`, head
     optimizers); `ProgramEngine` (`program_engine.py`) is the feeder,
     one `StepProgram` per phase (the phase's encoder optimizer and
     clip) over the run's banks and one `BankAdamW` kept across phases,
     `ProgramScoring` through it, `BankAdamW.reset_head`. The trainer
     builds a `RunwayEngine` unless its parts name an engine.
     `PhaseFaults.record_failure` takes the engine's gradient clearing.
     The stage manager runs as today (dojo units still move: the views
     follow residency; a host-only stage manager is later). Golden test: a short
     plan through both engines gives the same round reports.
   - **4e checkpoints and assembly**: the new checkpoint (*built*: each
     engine's `head_state()` beside the encoder optimizer in
     `latest/state.pt`; banks and `BankAdamW.state_dict()` on the step
     program's path); run assembly (*built*: `program_assembly.py`,
     `run: engine: program`; left: a short GPU run)
     builds the banks (dojos grouped by head shape), one
     `ScopeNumbering`, the writers and feeds, `VisibleCards` per split,
     and the deck cap (*built*, in `DeckTable`);
     the config switch; a short end-to-end CPU run and a short GPU run.
5. **Mixed steps, then graph mode, then a benchmark** against the
   shake-out's numbers. Decided 2026-12-28 with the user (option 2):
   every step holds every head shape at its share, so a captured graph
   has no wasted blocks; the trainer hands the composer the window's
   active dojos instead of picking one dojo a step, and per-dojo counts,
   statuses and quarantine come from each step's manifest. Head-shape
   standardization is a later performance item (`src/training/TODO.md`).
   Slices:
   - **5a mixed steps (eager)**: *built* (see `src/training/resident/README.md`:
     `step_orders.py`, `step_composers.py`'s `ReservedShares`,
     `step_spec.py`, `lesson_budgets.py`, the trainer's `MixOrder`
     steps, `StageManager.record_steps`; the builder's and feeds' draw
     ceiling). Every TRAIN step of `step: composer: {kind:
     reserved_shares}` is a mix of the window's active dojos; segments
     are sized for the `draws_per_step` dojos with the most chains.
     Decided 2026-12-29 with the user: a share never refuses a draw's
     first example (admitted past it, a WARNING each time); blocks under
     the window's shares are counted and warned (exact sizing with graph
     mode); scoring steps are their own workflow with their own shape (B
     lessons a block). Watch items in `src/training/TODO.md`.
   - **5b graph mode**: *built* (see `src/training/resident/README.md`:
     `step_graph.py`, `step: mode: graph`). Deviations from the earlier
     text, decided in the build (2026-12-29): one device set and one
     graph, not two (side streams never overlap compute on this GPU; the
     host still builds step n+1 while step n runs; the spike measured
     ~0.1 ms a step for the serialized copy: check in 5c); warm-up runs
     held (the optimizers skip as for a non-finite step) with both
     generators snapshotted and restored, instead of lr 0 then a state
     reset; gradients set to None inside the graph as eager does (they
     live in its pool). A failed capture is a `CaptureFault` (a
     `RunwayFault`: the run stops). Graph vs eager (every bank graded) is
     bitwise under deterministic algorithms, mixed and one_dojo.
   - **5c benchmark**: *done* (2026-12-29, p0_smoke, dev measurement;
     runs `data/runs/dev_step_program/b2_*`). Steady ms/step, cards/s,
     examples graded/s: runway ~12-14, ~72k, ~48k; program one_dojo eager
     25, ~40k, ~27k; one_dojo graph 529 (every bank graded; not a use
     case); mixed eager 74, ~14k, ~8.4k; mixed graph 33, ~32k, ~19k.
     Mixed graph host timers: composing 19.3 ms (overlapped with the
     replay), waiting on the GPU 9.1. Serving gave 21.5% of mixed steps'
     graded examples; examples per card 0.59 mixed vs 0.67 runway. The
     runway reached a subset of the 115 dojos in 300 steps, mixed steps
     all. Parity (validation loss against wall time) is an experiment,
     not run.
   Found on the first GPU run (2026-12-28, p0_smoke at `run: engine:
   program`, 18 head shapes): every step graded all 18 banks at B
   lessons each, about 5% of the lesson slots real, 0.53 s/step against
   the runway's 0.017 (backward ~0.6 s of it). Eager now grades only the
   step's banks (`run(inputs, manifest.lesson_dojos())`). Graph mode must
   grade every bank (`dojos=None`), so it needs block budgets from the
   composer's shares (summing near B), not B per shape: graph mode and
   `ReservedShares` land together. Timing reruns wait for step 5.

## Open questions

None open.

Decided (2026-12-25 to 12-27), folded into the components above: S1
(answers travel with the step); lesson budgets in the composer's config;
eager scoring; masks placed by the adding feed; only drawn examples
count toward exhaustion, with a per-card serve cap; a non-finite step is
skipped whole and blamed per dojo; attention in packed 256-card bins;
card embeddings are the only model output; two graphs sharing one pool
(the spike, 2026-12-27: go).
