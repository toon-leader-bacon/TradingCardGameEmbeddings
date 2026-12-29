# Process runway: planning in planner processes

Status: **superseded 2026-12-25** by `plans/archive/step_program.md` (graph capture removes most of the contention this targeted; kept for reference). Was: draft for discussion (2026-12-24). Step 3 of `plans/throughput_roadmap.md`;
step 4 (graph capture) builds on it.

## Goal

A third `Runway` (`src/training/resident/runway.py`) whose planning runs
in one or more **planner processes**. A process shares no GIL with the
training thread. The planner-only twin
(`experiments/2026-12-22_planner_contention`, step 4) suggests this removes
about two thirds of the 1.87 ms per step that a planner thread costs
the training thread today. Several processes can plan at once, which a
thread can't. Graph capture will shrink the training thread's step
toward the planner's ~4.7 ms per plan, and then one planner is the limit.

Requirements:
- **Plans stay exactly the same.** Every plan is bitwise equal to the
  `InlineRunway`'s, whatever the worker count, depth or timing (today's
  `ThreadedRunway` guarantee).
- **No GPU in a planner process.** It creates no CUDA (HIP) context and
  launches no GPU work. The twin's +1.14 ms GPU time per step came with
  a second context.
- **Little extra RAM.** Large read-only planning arrays are shared, not
  copied per process. Each process logs the RAM it uses.
- **Windows.** Processes start with `spawn` (no `fork`). Nothing that
  only works with `fork` is used.
- **Trainer unchanged.** The trainer sees only the `Runway` protocol.
  `InlineRunway` and `ThreadedRunway` stay as they are, and the planner
  process is a run-config choice.

Out of scope:
- device-side planning;
- a cheaper per-row planning path (its own TODO);
- scoring, whose `DojoStepPlanner` stays on the training thread;
- graph capture.

## Current contracts this builds on (cited)

- **The `Runway` protocol** (`runway.py`): `request(StepRequest)`,
  `take(step) -> RunwayStep`, `release(step, landed: CopyEvent | None)`,
  `cancel_pending()`, `send_views(views: Mapping[str, DrafterView],
  window)`, `read_counts() -> RunwayCounts`, `stop()`. Faults raise
  `RunwayFault`. A plan's own exception is raised by `take`.
- **`TrainingCursors(parts, dojos, seed)`**: every dojo's drafter and
  TRAIN cursor; `send`, `position_of`, `planned(request, planner)`,
  `rewind(dojo, state)`. A step's seeds are `SeedSequence((seed,
  phase_index, step))`.
- **`DojoStepPlanner(parts, pinned)`**: one bay (`StepBuffers`);
  `planned(drafter, cursor, seeds) -> PlannedStep | None`.
- **`PlannedStep(fill: StepFill, step: StepBuffers, draft: object)`**.
- **`PlanningParts`**: chains, planner, limits, max_segments,
  vector_mods, assembler. The assembler reads X on the device.
- **`StepBuffers`**: CPU torch tensors, pinned when asked.
  `allocate(limits, max_segments, pinned, vector_mods)`; `fill` writes
  through numpy views.
- **Drafters** (`ContrastiveDrafter`, `MetricDrafter`) hold host tables
  and views. `MetricDrafter` reaches `DeckTable`s through `GameView`.
  A `DeckTable` holds device tensors beside its host arrays
  (`host_offsets`, `host_copies`, and `host_card_rows`, a view of its
  pinned copy).
- **Construction site**: `resident_trainer._runway_of`, chosen by
  `run.planner_runway` (0: inline, otherwise threaded at that depth).

## Components

### 1. Shared arrays (`src/utils/shared_arrays.py`): generic, no training imports

One `multiprocessing.shared_memory` block (a **SharedArena**) holds
read-only arrays for other processes.

A custom pickler sends an object graph with its large arrays by
reference:
- `pickle.Pickler.persistent_id` turns every numpy array and every CPU
  torch tensor over a size threshold into an `ArenaSlice` (offset,
  shape, dtype, kind).
- The arena is sized after one pass, and the arrays are then copied in.
- The receiver's `persistent_load` maps each slice to a read-only view
  of the arena.

Drafters and the step planner then pickle **unchanged**, as long as
they hold no device tensors, open connections or locks. Cursors are
never shipped: the child builds its own. Rules:
- **One slice per array object.** A memo keyed by object identity
  stores each distinct array once, so a deck table shared by several
  dojos is stored once.
- **Views go in with their base.** A view of an array already in the
  arena becomes a slice of it (offset and strides). Otherwise the view
  is copied by itself.
- **Small and odd arrays stay inline.** Arrays under the threshold, and
  object-dtype arrays, are pickled inline.
- **Alignment.** Every slice starts on a 64-byte boundary.
- **Refusal at start-up.** A device tensor is refused with a
  `TypeError` naming its type and shape, so a planner state that would
  reach the GPU fails at start-up, not in the child.
- **Read-only views.** The receiver's views are read-only, so planning
  code that writes into its own large arrays fails loudly; spike S2
  audits for this.

On Windows a shared block lives until its last handle closes, so a
crashed process leaks nothing. The arena is created and closed by its
owner, the training process.

The same module gives **shared bays** their memory: one more block
holds every planner process's bays (below).

### 2. Host planning state (refactor of existing code in `src/training/resident/`)

What a planner process is built from: host-only and picklable.

- **`HostPlanningParts`**: `PlanningParts` without the assembler.
  `PlanningParts.host` returns it. `DojoStepPlanner` takes a
  `HostPlanningParts` plus a bay, rather than `PlanningParts` and
  `pinned`. Its callers (`inline_runway.py`, `threaded_runway.py`,
  `scoring.py`) then allocate their own bays with `StepBuffers.allocate`.
- **`TrainingCursors.from_drafters(drafters, seed)`** sits beside today's
  constructor, so a process builds cursors from shipped drafters
  without the dojos.
- **Drafters read only host arrays.** `StepDrafter` already promises
  "host data only; never a device tensor" (`planned_dojo.py`), and
  `MetricDrafter` breaks that today: it reaches whole `DeckTable`s
  through `GameView.deck_tables`, yet reads only `host_offsets`,
  `host_visible_counts`, `host_card_rows` and `host_copies`
  (`example_inputs.py`). The fix lives with the table, not in training
  code: `DeckTable.host_part() -> HostDeckTable` (a frozen type of those
  four, with `host_card_rows` captured once), and `GameView.deck_tables`
  typed by `HostDeckTable`. Spike S2 lists any other holder.
- **Planning state is frozen after the runway is built.** Drafters and
  the step planner never change after construction; only views change,
  through `send_views`. Inline and threaded runways share live objects,
  while a planner process holds a copy from start-up. So any later
  change that mutates planning state (a table rebuild, StageManager
  re-slicing a drafter's tables) must go through a runway message.
  This rule goes into the `Runway` docstring.
- **No order from hashing.** Spawned children get a new string-hash
  seed, while threads share the parent's. So the parent sets a fixed
  `PYTHONHASHSEED` for the child (below), and S2 also looks for planning
  code that orders by iterating a set.

### 3. Planner worker (`src/training/resident/planner_worker.py`): the child side

A module-level entry function, importable under `spawn`.

**The child's environment is set by the parent.** Under spawn, the child
imports `planner_worker`, and with it torch, before any of its own code
runs. So the parent puts these into `os.environ` around
`Process.start()` and then restores them:
- `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` hide the GPU. S1
  checks which value hides it under ROCm on Windows.
- `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.
- a fixed `PYTHONHASHSEED`.

The child then calls `torch.set_num_threads(1)` and ignores SIGINT.
Ctrl+C reaches every process in the console, so without that the
children would die before the parent's `stop`.

It loads the `PlannerState` from the arena and builds its own
`TrainingCursors` over the drafters of **the dojos it owns**. It wraps
each of its `depth` shared bays in a `DojoStepPlanner`. Then it reads its
`Connection` in FIFO order:
- **`PlanOrder`**: plan into the named bay and report `PlanReport` or
  `PlanFailure`. It records the plan's starting cursor state **keyed by
  bay**. The parent frees a shared bay only once that bay's plan is
  taken or cancelled, so a new order for the bay replaces the record,
  and the bookkeeping stays at `depth` entries.
- **`ViewsOrder`**: `send` the views of its own dojos (drops the others),
  then `Ack`.
- **`CancelOrder`** (which names only dropped plans): every order ahead
  of it has already been planned, since the pipe is FIFO. A cancel
  therefore waits out at most `depth` plans per worker, which is still
  correct. The worker rewinds each dojo to the start state of its
  earliest dropped plan, clears those bay records, then sends `Ack`.
- **`StopOrder`**, or the pipe closing (parent gone): exit.

**Plan errors.** A plan's exception is round-tripped through pickle in
the child before it is sent. If the round trip fails, a
`RuntimeError` carrying its type, text and traceback goes instead. Any
error outside a plan sends `WorkerFatal` with its traceback, then exits.

The child does nothing on a timer and has no thread of its own.

### 4. ProcessRunway (`src/training/resident/process_runway.py`): satisfies `Runway`

It lives in the training process, and only the training thread calls
it, as with the other runways. It owns:
- **The queue** of requested steps, in request order, and every
  protocol check (place order, take/release pairing, faults), with the
  same messages as `ThreadedRunway`.
- **Dojo-to-worker assignment.** Each dojo is planned by exactly one
  worker, for the whole run. A dojo's steps are planned in its cursor's
  order on one worker, and seeds are per step, so plans equal the
  inline runway's at any worker count. v1 assigns round-robin over the
  sorted dojo names.
- **Dispatch.** On every protocol call it drains worker reports without
  blocking. It then walks the unordered requests oldest first and sends
  a `PlanOrder` for each one whose worker has a free shared bay. A
  request whose worker is full is skipped, and a later request for
  another worker may go ahead of it; this is safe because each dojo's
  order lives on one worker. At most `depth` plans are ordered or ready
  ahead of the taken step. Each worker has `depth` shared bays
  (`workers × depth` in all), because requests can bunch on one worker.
- **Landing bays.** `take` copies the shared bay into one of two pinned
  landing bays (a host memcpy of ~0.35 MB, about 0.03 ms) and frees the
  shared bay at once. Shared bays therefore never carry a GPU copy, and
  no CUDA event crosses a process. Landing bays use the existing
  in-flight rule: `release(step, landed)` records the event, and a
  landing bay is reused only once its event is done.
  `PlannedStep.step` is the landing bay.
- **`cancel_pending`**: drop the queue, send a `CancelOrder` to every
  worker with its dropped places, and wait for each `Ack`. Places are
  reused after a cancel, as in `ThreadedRunway`, so the parent
  **discards every report a worker sent before its `Ack`**, `PlanReport`
  and `PlanFailure` alike. The dropped plans' shared bays are freed only
  after the `Ack`.
- **`send_views`**: refused while a request is queued, as today. The
  parent checks the names against every dojo (`KeyError` for an unknown
  one) before it broadcasts, since workers drop names they don't own.
  It then broadcasts a `ViewsOrder` and waits for every `Ack`.
- **`read_counts`**: taken, starved (`take` had to block for its
  report) and ready plans, as today.
- **Faults.** These make this call and every later one raise
  `RunwayFault`, with the worker's traceback chained:
  - a dead worker (`exitcode` set, or its pipe at EOF);
  - a `WorkerFatal`;
  - no reply within a timeout while waiting for a report, an `Ack` or
    `Ready`.

  `Ready` gets its own, longer start-up timeout: spawn plus a ROCm torch
  import on Windows can take tens of seconds.
- **`stop`**: idempotent. Send `StopOrder`, join each worker with a
  timeout and terminate any still running, wait out in-flight landing
  bays, then close the arenas.

Startup happens in the constructor:
- build the `PlannerState`;
- pickle it into the state arena;
- allocate the bays arena;
- spawn the workers;
- wait for each one's `Ready`, which carries its PID and RSS. These go
  into the run log next to the arena sizes.

### 5. Trainer wiring

- **New key `run.planner_processes: int = 0`.** At 0, runs behave as
  today. At ≥ 1, `_runway_of` builds a `ProcessRunway` with that many
  workers at depth `run.planner_runway`; depth 0 with processes is
  refused. Old configs are untouched.
- **The default stays 0** until the acceptance benchmark (below)
  passes. Then `scale_full.yaml` switches.
- **Entry points.** Under `spawn`, any script that builds a trainer
  must keep its work under `if __name__ == "__main__":`. Check
  `scripts/` and the experiment harnesses, and add the guard where it's
  missing.

## Contract manifest

```python
# src/utils/shared_arrays.py
@dataclass(frozen=True)
class ArenaSlice:
    offset: int; shape: tuple[int, ...]; dtype: str; kind: Literal["numpy", "torch"]

class SharedArena:
    """A named shared-memory block of read-only arrays (owner creates/closes)."""
    @classmethod
    def create(cls, nbytes: int) -> "SharedArena": ...
    @classmethod
    def attach(cls, name: str) -> "SharedArena": ...
    @property
    def name(self) -> str: ...
    @property
    def nbytes(self) -> int: ...
    def view(self, piece: ArenaSlice) -> np.ndarray: ...   # read-only unless writable=True
    def close(self) -> None: ...                           # idempotent

@dataclass(frozen=True)
class SharedPayload:
    pickled: bytes; arena: SharedArena

def dumps_shared(obj: object, min_shared_bytes: int = 1 << 16) -> SharedPayload: ...
    # TypeError for a tensor not on the CPU
def loads_shared(pickled: bytes, arena: SharedArena) -> object: ...

# src/training/resident/dojo_planning.py (changed)
@dataclass(frozen=True, eq=False)
class HostPlanningParts:
    planner: StepPlanner; limits: StepLimits; max_segments: int; vector_mods: int
    def bay_bytes(self) -> int: ...                        # one StepBuffers' bytes
# PlanningParts.host -> HostPlanningParts
# DojoStepPlanner(host: HostPlanningParts, bay: StepBuffers)
# StepBuffers.allocate(...) unchanged; new:
#   StepBuffers.in_block(block: memoryview, limits, max_segments, vector_mods) -> StepBuffers  # 64-byte aligned
#   StepBuffers.copy_from(other: StepBuffers) -> None     # same limits; host copy

# src/dojos/tensor_tables/deck_table.py (added)
@dataclass(frozen=True, eq=False)
class HostDeckTable:
    host_offsets: np.ndarray; host_visible_counts: Mapping[Split, np.ndarray]
    host_card_rows: np.ndarray; host_copies: np.ndarray
# DeckTable.host_part() -> HostDeckTable;  GameView.deck_tables: Mapping[str, HostDeckTable]

# src/training/resident/training_cursors.py (added)
# TrainingCursors.from_drafters(drafters: Mapping[str, StepDrafter], seed: int) -> TrainingCursors

# src/training/resident/planner_worker.py: the process boundary
@dataclass(frozen=True)
class PlannerState:
    host: HostPlanningParts; drafters: Mapping[str, StepDrafter[Any, Any]]; seed: int

@dataclass(frozen=True)
class WorkerSetup:
    state_arena: str; state_pickled: bytes; bays_arena: str
    bay_offsets: tuple[int, ...]; dojos: frozenset[str]

@dataclass(frozen=True)
class PlanOrder:   request: StepRequest; bay: int
@dataclass(frozen=True)
class ViewsOrder:  views: Mapping[str, DrafterView]; window: int
@dataclass(frozen=True)
class CancelOrder: places: tuple[tuple[int, int], ...]
@dataclass(frozen=True)
class StopOrder:   pass
WorkerOrder = PlanOrder | ViewsOrder | CancelOrder | StopOrder

@dataclass(frozen=True)
class Ready:        pid: int; rss_bytes: int
@dataclass(frozen=True)
class PlanReport:   place: tuple[int, int]; bay: int; fill: StepFill; draft: object; plan_seconds: float
@dataclass(frozen=True)
class PlanFailure:  place: tuple[int, int]; bay: int; error: Exception   # unpicklable -> RuntimeError(text)
@dataclass(frozen=True)
class Ack:          order: Literal["views", "cancel"]
@dataclass(frozen=True)
class WorkerFatal:  traceback: str
WorkerReport = Ready | PlanReport | PlanFailure | Ack | WorkerFatal

def run_planner_worker(connection: Connection, setup: WorkerSetup) -> None: ...

# src/training/resident/process_runway.py
class ProcessRunway:  # satisfies Runway
    def __init__(
        self,
        parts: PlanningParts,
        dojos: Mapping[str, PlannedDojo[Any, Any]],
        seed: int,
        depth: int,          # >= 1: plans ordered or ready ahead of the taken step
        workers: int = 1,    # >= 1 planner processes
        pinned: bool = False,  # landing bays page-locked
        report_timeout_s: float = 60.0,
    ) -> None: ...
    # plus every Runway method, same contracts
```

## Build order

1. **Spikes, scratchpad only, minutes each:**
   - **S1:** spawn a child with the GPU hidden that imports torch and
     the planning modules. Measure its RSS and confirm it sees no device
     (`torch.cuda.device_count() == 0`).
   - **S2:** run `dumps_shared` on a real `PlannerState` from the shake-out
     config. Find:
     - what it refuses (device tensors, connections, lambdas);
     - how many bytes the arena holds;
     - any in-place writes to large planning arrays;
     - any planning order taken from iterating a set.
   - **S3**, optional: `hipHostRegister` on a shared block under ROCm
     Windows (see open question 2).
2. **Shared arrays** (component 1) and its tests: round trip, views
   read-only, device tensors refused, closing.
3. **Host planning state** (component 2): the refactor, with today's
   tests passing unchanged and the host table views S2 calls for.
4. **Planner worker and ProcessRunway** (components 3 and 4). The tests
   reuse the inline/threaded runway cases in `tests/training/resident/
   test_dojo_planning.py`, as one case set run against all three
   runways. Added tests:
   - plans bitwise equal to inline at 1 and 2 workers;
   - cancel and rewind across workers;
   - a killed worker becomes a `RunwayFault`;
   - `stop` with no workers alive;
   - the parent exiting ends the child.
5. **Wiring and the acceptance benchmark** (component 5). The benchmark
   is engineering, not an experiment, and it reuses the shake-out
   harness. Arms: thread, process ×1 and process ×2, at P 16k and 24k,
   4,000 steps each, with sparse probes. Bars, from the twin's
   pre-registered line:
   - the training thread's host time within 0.47 ms of inline;
   - starved takes at or below the thread's;
   - GPU ms per step within noise of the thread's;
   - RSS logged.

## Open questions for discussion

1. **The second copy of the tables.** The training process keeps its
   own host tables (scoring and tier moves read them), so the arena is a
   second copy of whatever planning reads. MTG's deck card rows alone
   are 177M × int32 ≈ 0.7 GB.
   - v1 accepts the copy and logs it.
   - v2 builds those tables in the arena and has the training process
     use it as its pinned copy (S3).
   - Is v1's copy acceptable under the conservative-RAM rule, and what
     is the cap?
2. **Pinning a shared block (S3).** If `hipHostRegister` works on a shared
   block, landing bays and their memcpy go away: the GPU copies straight
   from the shared bay. The cost is CUDA events crossing processes, or
   the parent keeping the in-flight state. v1 keeps the memcpy (simple,
   ~0.03 ms).
3. **Balancing workers.** Round-robin by name ignores each dojo's step
   share, and a StageManager window can train only a few dojos, leaving
   one worker idle. Is a share-weighted assignment, or reassignment per
   window, worth building in v1?
4. **Drafts and views by pickle.** Drafts are 0.01–0.03 MB and are
   pickled through the pipe; the training thread unpickles each one
   (tens of µs). Each window's `ViewsOrder` sends every dojo's resident
   id arrays to every worker, which may be MBs for MTG, but only at
   window rate. Both are fine for v1. Writing drafts into shared memory
   would need a per-dojo draft layout, so it is not planned.
5. **Thread runway after this.** Keep `ThreadedRunway` for runs without
   spawn-safe entry points and for comparisons. Or retire it once the
   process runway is the default?
