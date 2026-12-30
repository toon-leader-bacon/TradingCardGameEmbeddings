# Compose ahead: the runway carries step program steps

Status: **on hold** (2026-12-30): the step-0 spike found the mixed graph step close to GPU-bound (graph ~23.6 ms of a 26.6 ms step), so composing ahead saves at most ~3 ms, under the 1.3x decision rule; the capture and GIL questions are answered (thread_local captures on ROCm; replay releases the GIL). See the parity notebook, 2026-12-30. Revisit once the step's GPU time is cut. Engineering, on
`chunk_refactor`. This is the deferred item of
`plans/archive/step_program.md` ("Runways: `InlineRunway` and
`ThreadedRunway` stay, with the new payload. Their bays become ring
slots of `StepInput`"; build step 4b: "the threaded runway moves to
`StepInput` with graph mode, step 5"). Measurements go to
`experiments/2026-12-29_step_program_parity` (open notebook).

## Goal

A mixed graph step (B 1,024) takes ~27 ms on the training thread, one
part after the other (that notebook, "Profile read"): composing ~12 ms
(43%), `CUDAGraph.replay` ~10 ms (37%), the ledger ~2 ms after its
vectorization, finish and copy ~1.5 ms. The runway already plans steps
ahead on a thread of its own for the old engine. Giving it the step
program's steps moves composing off the training thread: a step then
costs about max(compose, replay + ledger + take), **≤ 17 ms (≥ 1.6x)**,
with the steps bitwise those of the inline engine.

Requirements:
- **One runway for both engines.** `ThreadedRunway` and `InlineRunway`
  stay the only runways; what differs between the engines is a Strategy
  they are given. No second plan-ahead mechanism.
- **Steps stay exactly the same.** A planned-ahead step equals the
  inline one for the same request, whatever the depth or timing (the
  runway's existing guarantee, carried over).
- **One trainer loop.** Mixed and one-dojo steps go through the same
  request-ahead loop; the mixed loop and its "a mixing engine requests
  nothing ahead" rule go away.
- **Delete what the runway replaces.** The feeder's own slot, copy and
  slot-wait code, and `StepInput.copy_to`, go; nothing is kept "for the
  inline case" (depth 0 is `InlineRunway`).

Out of scope: a planner process (`plans/process_runway.md`, superseded;
the Strategy below is the boundary it would sit behind); deciding
windows on the planning side (`step_program.md` S1, so steps planned
ahead survive a window change; today's cancel and rewind stay); cheaper
composing itself.

## Current contracts this builds on (cited)

From `src/training/resident/runway.py`, `threaded_runway.py`,
`inline_runway.py`, `step_copies.py`, `training_cursors.py`,
`step_feeder.py`, `program_engine.py`, `resident_trainer.py`:

- `Runway` protocol: `request(StepRequest)`, `take(step) -> RunwayStep`,
  `release(step, landed: CopyEvent | None)`, `cancel_pending()` (drop
  every queued request and rewind each dojo's cursor to its earliest
  dropped plan's start), `send_views(views, window)` (refused while a
  request is queued), `read_counts() -> RunwayCounts` (taken, starved,
  ready plans), `stop()`. `RunwayFault` for the runway's own failures; a
  plan's exception is raised by its take.
- `StepRequest(phase_index, step, dojo: str, window)`, `place`;
  `training_seeds(seed, phase_index, step)`.
- `ThreadedRunway(parts, dojos, seed, depth, pinned)`: depth + 1 bays
  (`DojoStepPlanner` each), states free -> filling -> ready -> taken ->
  in flight; plans in request order from `TrainingCursors`; before each
  plan it records the dojo's `CursorState` (`position_of`) for the
  rewind; sets `PLANNER_SWITCH_INTERVAL_S` (5 ms) while its thread runs.
  `InlineRunway` plans at take into one bay.
- `TrainingCursors`: `send(views, window)`, `position_of(request) ->
  CursorState`, `planned(request, planner) -> PlannedStep`,
  `rewind(dojo, state)`.
- `StepCopies` Strategy: `copied(bay: StepBuffers) -> CopiedStep(step:
  DeviceStep, landed: CopyEvent)`, `finished(copied)`.
  `InlineStepCopies` (one set, blocking copy on the compute stream),
  `SideStepCopies` (`SIDE_COPY_SETS` = 2 sets, side stream; the compute
  stream waits for the landed event; a set is copied into only after
  `finished`); `step_copies_for(limits, vector_mods, device)`.
- `TrainingStep._copied(dojo, taken)` (`resident_step.py`): checks the
  taken request is the dojo's, copies, and releases the bay in a
  `finally` right after the copy (with the copy's landed event, or None
  when the check or the copy raised); `finished` comes after the run.
- `ExampleCursor.position() -> CursorState`, `rewind(state)`.
- `StepFeeder.train_step(compose, learning_rates) -> StepManifest | None`:
  the slot wait, build, finish, every distinct feed advanced, the
  side-stream copy into its one device set; `scoring_step(split, draw)`;
  `on_window(FeedWindow)`.
- `ProgramEngine.depth == 0`, `request` a no-op, `take` inline through
  `train_step`. `RunwayEngine._runway_of(planning, dojos, planner_runway,
  seed, device)`: inline at 0, else threaded.
- Trainer: `_steps_until_window_change` requests each step and the next
  `engine.depth` (`_requested_ahead`, never past the schedule, so
  nothing is queued at round end), and a window change cancels the rest
  (`leave_window` -> `cancel_pending`). The mixed path
  (`_mixed_steps_until_window_change`) requests nothing; the trainer's
  validation refuses `engine.mixes and engine.depth != 0`.

## Components

### 1. The runway, over a bay planner (Strategy)

What `ThreadedRunway` and `InlineRunway` do that is about *this* payload
is five calls, all on `TrainingCursors` and `DojoStepPlanner` today:
make a bay, record where a request's plan starts, plan it into a bay,
rewind dropped plans, start a window's cursors. They become one
protocol, `BayPlanner`, that both runways are given; everything else in
them (the queue, the bay states, the lock and thread, counts, faults,
the copy-event rule, the switch interval) is unchanged and shared.

- The old engine's bay planner is `TrainingCursors` (bays are
  `DojoStepPlanner`s; marks are `(dojo, CursorState)`), so its code
  barely moves: `ThreadedRunway._rewind_cursors`' "earliest dropped mark
  per dojo" becomes its `rewind`.
- The step program's bay planner is the `StepFeeder` (component 2).

**One take-copy-release helper.** The old engine's `_copied` rule
(check the order, copy, release the bay at once with the landed event,
or with None when either raised) becomes one function in
`step_copies.py`, `copied_and_released(runway, copies, taken, order,
bay_of)`, used by `TrainingStep` and `ProgramEngine`. The bay goes back
to the planner before the step runs, so the planner has every bay but
the one in flight while the training thread is in replay.

The preconditions every caller already keeps are written into the
`BayPlanner` and `Runway` docstrings: `send_views`, a phase's composer
`open_phase`, runner creation and anything else that changes what a
plan reads happen only with nothing queued and the planner idle
(`cancel_pending` waits out a plan in progress); `new_bay` is called in
the runway's constructor, on the training thread (no pinned allocation
on the planner thread).

`RunwayStep` becomes generic in the plan it carries. The two runways'
constructors take the bay planner (and depth), not `parts, dojos, seed,
pinned`; `runway_of(planner, depth)` moves from `RunwayEngine` to
`runway.py`, shared by both engines.

### 2. StepFeeder plans step program steps into bays

The feeder already holds everything a step program plan reads: the
feeds, the host `StepPlanner`, the split's `VisibleCards`. It gains the
composer and the run's seed and satisfies `BayPlanner`:

- **bay:** one host `StepInput` of the training shape (pinned on a GPU).
- **mark:** each distinct feed's position (a feed gains `position() ->
  FeedPosition` and `rewind(FeedPosition)`, opaque to the feeder, since
  an `ExampleFeed` may serve several dojos; a `DrafterFeed`'s is its
  cursor's `CursorState`). A feed's `rewind` also drops its pending
  draw, so a plan that raised after `finish` leaves no feed stuck on a
  finished builder. The distinct feeds are computed once, in the
  feeder's constructor (today `on_window` and `_distinct_feeds` each
  dedupe by `id`).
- **plan:** a TRAIN builder over the bay, `composer.compose(order,
  builder, training_seeds(seed, phase_index, step))`, `finish`, every
  distinct feed advanced by the manifest: a `FedStep(manifest, inputs)`
  (manifest None when nothing fit; its take releases the bay with no
  copy).
  Cursors move at plan time, so the next plan starts after this one, as
  `TrainingCursors.planned` does.
- **rewind:** the first dropped mark (it holds every feed) back into
  the feeds.
- **send_views:** today's `on_window`.

The learning rates leave the plan: the step's schedule is the trainer's,
known at take. `StepBuilder.finish()` stops writing them, and the
engine writes them into the taken bay (`StepInput.with_rates`, inside
the take's copy helper, so a failure still releases the bay); a scoring
step writes `(0.0, 0.0)` the same way.

What the feeder no longer does: `_StepSlots`, the slot wait in `_built`,
`_copy`, `train_step`, `device_set` and `scoring_set` (the engine owns
the device sets, component 3). `scoring_step` keeps its own host slot
(never a runway bay) and returns it with the manifest
(`ScoringStep(manifest, inputs)`); it copies nothing. `ProgramScoring`
copies it through the engine's scoring copies (component 3) and scores
the copied set.

Composer state touched by a plan that may be dropped: `ReservedShares`
counts and warns about underfilled steps at compose time, from the
builder's room after the draws and before serving. That fact stays
where it is measured: `StepComposer.compose` returns a
`Composed(added: int, underfill: Underfill | None)` instead of an int
(`Underfill`: the lesson blocks that filled while cards were left, and
the cards left), `FedStep` carries it, and the engine counts it and
warns at powers of two, with the same detail, at take. `ReservedShares` loses `_underfilled` and
`underfilled_steps`; a cancelled plan is not counted.

### 3. StepCopies, over either payload

The engine allocates the device sets: one training `StepInput` (and a
scoring one when the scoring shape differs), passed both to its copies
and to `_runner_of` / `StepProgram` (which read `feeder.device_set` and
`scoring_set` today). `step_copies_for` takes the allocated sets, so
both engines build their copies the same way.

The program's copy is `SideStepCopies` with one device set: graph
replay reads fixed addresses, and on this GPU side streams never
overlap compute, so a second set would buy nothing. `StepCopies`,
`InlineStepCopies` and `SideStepCopies` become generic in the bay and
device-set types (`StepBuffers -> DeviceStep`, `StepInput ->
StepInput`), with the set count a constructor argument (2 for the old
engine, 1 for the program). `StepInput` gains `copy_from(bay,
non_blocking)` and `copied_arrays_of(bay)`, mirroring `DeviceStep`, so
`_require_pinned` stays one function over the set's `copied_arrays_of`; its
`copy_to(device_set, stream)` (only the feeder's `_copy` uses it) goes.

On a CPU the copy is `InlineStepCopies`' blocking copy into a separate
device set, so no thread ever writes what a step reads, and the CPU
needs no special case (today the CPU slot *is* the device set).

Scoring goes through the same copy rule as training, so the device
set's ordering stays in one place: `copied`, the score, `finished`
(which records the set's released event after the scoring kernels, so
the next training copy waits for them), then `landed.wait()` before the
scoring slot is built again. Its copies are the training ones when the
shapes are equal, else a `StepCopies` over its own set. `ProgramScoring`
is given those copies by the engine instead of reading
`feeder.scoring_set`.

### 4. ProgramEngine takes from the runway

Like `RunwayEngine`, it holds a runway (`runway_of(feeder,
planner_runway)`) and forwards `request`, `leave_window`
(`cancel_pending`), `enter_window` (`send_views`), `read_counts` and
`stop`; `depth` is `planner_runway`. `take`:

```
take(order, step, rates, ledger):
    taken = runway.take(step)                  # FedStep, planned ahead or now
    fed = taken.planned
    copied = copied_and_released(runway, copies, taken, order,
                                 ready_bay=lambda f: f.inputs.with_rates(rates)
                                 if f.manifest is not None else None)
    if copied is None:                         # nothing fit: released, no copy
        return {}
    try:
        count underfill, fills and served (ledger)
        runner.run(fed.manifest.lesson_dojos())   # the planner composes ahead meanwhile
    finally:
        copies.finished(copied)
    record ledger rows
    return fed.manifest.drawn()
```

`read_counts` becomes the runway's, which counts a take where nothing
fit (today's engine does not): intended, a take is a take; the log's
"nothing fit" debug line stays.

The planner thread composes while the training thread is in replay
only if replay releases the GIL (step 0).

**Graph warm-up and capture with a planner running.** `torch.cuda.graph`
captures in the global error mode by default, where another thread's
unsafe CUDA call breaks the capture; the planner thread's only CUDA
calls are queries and waits on bays' landed events. `StepGraph`
captures with `capture_error_mode="thread_local"`, which leaves other
threads alone, if step 0 shows the capture holds on ROCm (HIP's capture
modes are the open risk) with the planner polling. Otherwise, while the
phase's runner has not captured, the engine forwards only the request
of the step being taken and holds the rest back, forwarding them once
the capture is done: nothing planned is thrown away, and no cancel or
rewind is needed.

### 5. One trainer loop

`StepRequest.dojo: str` becomes `order: StepOrder` (`DojoOrder` or
`MixOrder`). `_steps_until_window_change` takes a sequence of orders: a
drawn round schedule's dojos as `DojoOrder`s, or `[MixOrder(active)] *
remaining` for a mixing engine. `_mixed_steps_until_window_change` and
the mixing-engine depth rule go. The trainer's rule that nothing is
queued past the schedule then covers mixed steps too: round-end
validation, sweeps and unit moves never run beside a plan, as today.
`_requested_ahead` takes the orders instead of names; nothing else in
it changes. `TrainingCursors` and `resident_step` accept only
`DojoOrder` requests (the old engine never mixes).

### Configuration

`planner_runway` (existing; `RunwayEngine`'s depth) now sets the
program engine's too. The program's default stays 0 until the golden
test and the measurement pass, then `DEFAULT_PLANNER_RUNWAY` (2). Each
bay is one pinned host `StepInput` of the training shape: log its size
at assembly (host RAM is tight on this machine).

## Contract manifest

```python
# src/training/resident/runway.py
PlanT = TypeVar("PlanT")
BayT = TypeVar("BayT")
MarkT = TypeVar("MarkT")

@dataclass(frozen=True)
class StepRequest:
    phase_index: int
    step: int
    order: StepOrder           # was dojo: str
    window: int

@dataclass(frozen=True, eq=False)
class RunwayStep(Generic[PlanT]):
    request: StepRequest
    planned: PlanT

class BayPlanner(Protocol[BayT, PlanT, MarkT]):
    """Strategy: what a runway plans, into what, from which cursors.
    Called by one planner thread (or the training thread, inline), never
    two at once; send_views only while nothing is queued or planning."""
    def new_bay(self) -> BayT: ...
    def mark(self, request: StepRequest) -> MarkT:
        """Where request's plan starts (its cursors' states), for rewind."""
    def planned(self, request: StepRequest, bay: BayT) -> PlanT:
        """request planned into bay; moves its cursors past the plan."""
    def rewind(self, marks: Sequence[MarkT]) -> None:
        """Dropped plans' marks, in request order: every cursor back to its
        earliest mark."""
    def send_views(self, views: Mapping[str, DrafterView], window: int) -> None: ...

class Runway(Protocol[PlanT]):       # methods unchanged; take returns RunwayStep[PlanT]
    def take(self, step: int) -> RunwayStep[PlanT]: ...

def runway_of(planner: BayPlanner[Any, PlanT, Any], depth: int) -> Runway[PlanT]:
    """InlineRunway at depth 0, else ThreadedRunway(planner, depth)."""

# src/training/resident/threaded_runway.py, inline_runway.py
class ThreadedRunway(Generic[BayT, PlanT, MarkT]):
    def __init__(self, planner: BayPlanner[BayT, PlanT, MarkT], depth: int) -> None: ...
class InlineRunway(Generic[BayT, PlanT, MarkT]):
    def __init__(self, planner: BayPlanner[BayT, PlanT, MarkT]) -> None: ...

# src/training/resident/training_cursors.py: satisfies
# BayPlanner[DojoStepPlanner, PlannedStep, tuple[str, CursorState]]
class TrainingCursors:
    def __init__(self, parts: PlanningParts, dojos: Mapping[str, PlannedDojo[Any, Any]],
                 seed: int, pinned: bool) -> None: ...

# src/training/resident/step_feeder.py
@dataclass(frozen=True, eq=False)
class ScoringStep:
    manifest: StepManifest
    inputs: StepInput          # the feeder's scoring host slot
# StepFeeder.scoring_step(split, draw) -> ScoringStep | None  (copies nothing)
# and satisfies
# BayPlanner[StepInput, FedStep, FeedMarks]
@dataclass(frozen=True, eq=False)
class FedStep:
    """A planned step program step: its manifest (None: nothing fit) and
    the bay it was written into."""
    manifest: StepManifest | None
    inputs: StepInput
    underfill: Underfill | None

FeedMarks = tuple[FeedPosition, ...]     # one per distinct feed, in feed order

# src/dojos/resident/example_feed.py: ExampleFeed gains
class FeedPosition(Protocol):
    """Opaque: only the feed that gave it reads it."""
# DrafterFeed's: DrafterFeedPosition(cursor: CursorState), frozen
def position(self) -> FeedPosition: ...
def rewind(self, position: FeedPosition) -> None:
    """Back to position; any pending draw is dropped."""

# src/training/resident/step_composers.py
@dataclass(frozen=True)
class Underfill:
    full_blocks: tuple[GraderName, ...]   # lesson blocks the draws filled
    cards_left: int                        # the step's cards still free
class Composed(NamedTuple):
    added: int                 # examples and lessons added (0: nothing fit)
    underfill: Underfill | None   # set when a block filled before the cards
# StepComposer.compose(order, builder, seeds) -> Composed  (was int)

# src/training/resident/step_copies.py
class DeviceSet(Protocol[BayT]):
    def copy_from(self, bay: BayT, non_blocking: bool) -> None: ...
    def copied_arrays_of(self, bay: BayT) -> Sequence[torch.Tensor]:
        """bay's arrays this set copies (for the pinned check)."""
class StepCopies(Protocol[BayT, SetT]):
    def copied(self, bay: BayT) -> CopiedStep[SetT]: ...
    def finished(self, copied: CopiedStep[SetT]) -> None: ...
class InlineStepCopies(Generic[BayT, SetT]):
    def __init__(self, device_set: SetT) -> None: ...
class SideStepCopies(Generic[BayT, SetT]):
    def __init__(self, sets: Sequence[SetT], device: torch.device) -> None: ...
def step_copies_for(sets: Sequence[SetT], device: torch.device) -> StepCopies[Any, SetT]:
    """SideStepCopies on a CUDA device, else InlineStepCopies(sets[0])."""
def copied_and_released(
    runway: Runway[PlanT], copies: StepCopies[BayT, SetT], taken: RunwayStep[PlanT],
    order: StepOrder, ready_bay: Callable[[PlanT], BayT | None],
) -> CopiedStep[SetT] | None:
    """Check taken was planned for order, ready its bay (ready_bay: the bay
    with anything the take adds written, e.g. the rates; None when there is
    nothing to copy), copy it; the bay released to the runway in a finally,
    with the copy's landed event (None when nothing was copied or any part
    raised). Output: the CopiedStep, or None for nothing to copy.
    Exceptions: ValueError for another order; ready_bay's and the copy's."""

# src/utils/step_planning/step_input.py: StepInput gains
def copy_from(self, bay: "StepInput", non_blocking: bool) -> None: ...
def with_rates(self, rates: tuple[float, float]) -> "StepInput":
    """Write rates into this StepInput's learning-rate array; returns self."""
def copied_arrays_of(self, bay: "StepInput") -> Sequence[torch.Tensor]: ...
# and loses copy_to; StepBuilder.finish() no longer takes the rates
# (SingleDojoComposer.composed and the golden mirror follow)
```

`StepEngine`, `RunwayCounts`, `RunwayFault` and `CopyEvent` are
unchanged.

## Step 0: spike (~1 h, before the skeleton)

A throwaway script in the notebook's `analysis/`, predictions logged
first, on the pilot's mixed graph config:

1. **Does `CUDAGraph.replay` release the GIL?** A counting Python thread
   during replay against idle. Prediction: yes, near full rate. If it is
   held, stop: no thread can compose during replay, and this plan gives
   way to a planner-process plan behind the same `BayPlanner` boundary.
2. **What is the 10 ms in replay?** CUDA events around it against the
   host's time in the call. Launch work rather than a wait would shrink
   the gain.
3. **Capture beside a polling thread:** capture the step with
   `capture_error_mode="thread_local"` while a thread queries and waits
   on CUDA events. Decides component 4's capture rule.

The planner-thread cost itself is already measured
(`experiments/2026-12-22_planner_contention`: ~1.9 ms a step on the
training thread, mostly the GIL hand-off; any switch interval ≥ 1 ms is
as good as any other).

## Tests the build needs

- **Golden:** a mixed run and a one-dojo run, depth 2 against depth 0,
  equal bitwise (every step's StepInput arrays, final weights, ledger
  counters), on the CPU (threaded) and on the GPU in graph mode.
- **Runway suites run for both bay planners:** the existing
  `ThreadedRunway`/`InlineRunway` tests parametrized over
  `TrainingCursors` and a `StepFeeder`, incl. cancel-and-rewind
  (mixed feeds rewound to the earliest dropped plan) and send_views
  refusals.
- **Window change mid-round:** the queued mixed plans are cancelled,
  feeds rewound, and the run still equals depth 0.
- **Copies:** the generic `SideStepCopies` over one and two sets; the
  CPU copy into a separate set.
- **Underfill:** counted once per taken step, not per plan.
- **Scoring between rounds:** the first training copy after scoring
  waits for the scoring kernels (the set's released event re-recorded
  by scoring's `finished`); tested with a fake copies that records the
  order, since on this GPU side streams never overlap compute and the
  golden test cannot see it.
- **Release:** a take whose order check, rates write or copy raises
  still releases
  its bay (the next take does not fault); the bay is released before
  the step runs.
- **Capture:** the capture rule step 0 picks (thread_local, or requests
  held back until captured).

## Measure after the build

In the notebook: ms/step, cards/s, examples graded/s and diet loss
against `mixed_ledger_fix` (bar ≥ 1.3x, the same loss within the seed
drift), the runway's starved takes and mean ready plans, the bays' host
RAM, and a runway-engine arm to confirm the old path is unchanged.
