# Compose ahead: build step n+1 while step n replays

Status: **draft for review** (2026-12-29; revised after an
architecture-critic pass the same day). Engineering, on `chunk_refactor`.
Measurements go to `experiments/2026-12-29_step_program_parity` (kept
open as the speed work's notebook).

## Goal

A mixed graph step (B 1,024, the parity pilot's config) takes ~27 ms. Its
host time, profiled (that notebook, "Profile read"):

| part | share | ~ms |
|---|---|---|
| composing (`StepComposer.compose`: the feeds' draws, the host planner, chunk mods, the builder) | 43% | 12 |
| `CUDAGraph.replay` (the host sits in it for about the step's GPU time) | 37% | 10 |
| the ledger (since vectorized, ~1-1.5 ms saved) | 11% | 3 |
| finish and copy | 5% | 1.5 |

Today these run one after the other on the training thread. Composing
step n+1 while step n replays makes a step cost about
max(compose, replay + the training thread's own work): **target ≤ 17 ms
a step (≥ 1.6x), bitwise the same steps.**

Requirements:
- **Steps stay exactly the same.** A step composed ahead is bitwise equal
  to the one composed inline for the same (phase, step, window, order):
  same seeds (`training_seeds(seed, phase_index, step)`), same cursors,
  same arrays. Timing never changes what is trained.
- **One trainer call added, nothing else in the trainer.** The trainer
  gains one `StepEngine` call at the end of each round (`settle`, below);
  everything else is the `ProgramEngine`'s and the `StepFeeder`'s
  business, behind a run-config switch.
- **One compose in flight, at most one step ahead.** The window, the
  tracker's ACTIVE set and the cursors can change after any step; a
  deeper queue would only be discarded more often.
- **Graph mode on a GPU only.** The compose thread works on host memory
  (the pinned slot, the feeds, the planner) and waits on CUDA events
  only; the training thread alone launches kernels, copies and the
  graph. Eager mode is refused: on a CPU the host slot *is* the device
  set (`_StepSlots.allocate`), so composing alongside would write what
  the running step reads, and on a GPU an eager step is Python launching
  kernels, which would fight the compose thread for the GIL
  (`experiments/2026-12-22_planner_contention`).

Out of scope: a compose *process* (only if the spike says a thread
cannot work; `plans/process_runway.md` is the reference for that shape);
cheaper composing itself (a later plan); eager mode.

## Step 0: spike (decides thread vs process, ~1 h, before any skeleton)

One throwaway script in the notebook's `analysis/` (not `src/`), on the
pilot's mixed graph config, with predictions logged first:

1. **Does `CUDAGraph.replay` release the GIL?** A Python thread counting
   in a loop while the training thread replays: its rate during replay
   against idle. Prediction: released, near full rate.
2. **What is the 10 ms in replay?** CUDA events around the replay on the
   compute stream against the host's time in the call. If it is launch
   work (ROCm graphs may launch node by node from the host) rather than a
   wait, the GPU idles part of it and overlap gains less.
3. **A hack prototype:** monkeypatch `ProgramEngine.take` to compose step
   n+1 on a one-worker `ThreadPoolExecutor` right before `runner.run(n)`
   (builder left unfinished), claim it at take(n+1). 3 rounds: ms/step and
   training wall per round against `mixed_ledger_fix`. Prediction:
   15-17 ms. With py-spy: the training thread's wait for the GIL after
   replay returns, at the default 5 ms switch interval and at 1 ms
   (`ThreadedRunway` sets `PLANNER_SWITCH_INTERVAL_S` while its planner
   runs; the planner_contention experiment found ≥ 1 ms recovers most of
   the hand-off cost).

Decision rule (written now): ≥ 1.3x faster → build this plan. 1.0-1.3x →
build it and plan cheaper composing next. No gain, or the GIL is held in
replay → stop; a compose-process plan replaces this one.

## Components

### StepFeeder: a pending step, and the one compose in flight

Cited, current (`src/training/resident/step_feeder.py`):
`train_step(compose: Callable[[StepBuilder], int], learning_rates:
tuple[float, float]) -> StepManifest | None` waits for the host slot's
last copy, builds into it, finishes (`StepBuilder.finish(learning_rates)`
writes the rates), advances every feed by the manifest, and queues the
copy to the device set on a side stream. `scoring_step` builds into the
scoring slots (the training ones when the shapes are equal). `on_window`
replaces the feeds' cursors.

The split, along the line the feeds already support: an **unfinished**
builder can be dropped (a feed forgets a pending draw whose builder is
not finished: `DrafterFeed._drawable_cursor`), a finished one cannot.

- **compose** (host half, either thread): wait for the training slot's
  last copy, a builder over it, the composer's draw. The builder is left
  **unfinished**: a `PendingStep`.
- **launch** (training thread): `finish(learning_rates)`, advance every
  feed, queue the copy. `finish` stays on the training thread (~1 ms of
  the 1.5 ms "finish and copy").
- **discard**: drop the pending step's builder (nothing finished, no
  cursor moved, nothing copied).

The feeder owns the in-flight compose (a `ComposeAhead`, below), since
it owns everything a compose touches: the feeds, the training slot, the
planner. So the feeder's own entry points settle it first: `train_step`,
`scoring_step` (scoring may share the training slot) and `on_window` all
wait for and discard any compose in flight before they touch the feeds
or the slots. No list of engine entry points to keep complete.

Composer state touched by a compose that may be discarded: today
`ReservedShares.compose` counts underfilled steps and warns at compose
time (`step_composers.py`), so a discarded speculation would count
twice. That count and its warning move to launch (the composer reports
the underfill on its result; the engine counts it when the step is
launched). `TemperatureDietSampler`'s `TrainCountCache`, filled lazily,
may be filled from the worker thread: one writer at a time (a compose
never runs beside another draw), so it is safe; the skeleton states it.

### ComposeAhead: one compose in flight

A small class in `src/training/resident/compose_ahead.py` (owned by the
`StepFeeder`): a one-worker executor and at most one in-flight compose,
keyed by `StepKey(phase_index, step, window)` and the `StepOrder` it was
composed for. The window in the key makes a missed settle show up as a
miss, not as a wrong step.

- `start(key, order, compose)` submits it; refuses while one is in flight.
- `claimed(key, order)` returns the in-flight result when key and order
  match (waiting for it, re-raising its exception); otherwise it discards
  it and returns `MISSED`.
- `settled()` waits for and discards any compose in flight.
- `close()` settles and shuts the worker down.

While a compose is in flight the switch interval is set to the spike's
chosen value and restored after, as `ThreadedRunway` does.

A discarded compose's exception is logged at debug and dropped: its step
is composed again inline, and raises again if it must.

### ProgramEngine.take, with compose ahead

Cited, current: `take(order, step, rates, ledger) -> Mapping[str, int]`
composes inline through `feeder.train_step`, records fills and served
examples, runs the runner over the manifest's lesson dojos, records the
ledger rows (`program_engine.py`).

New flow (pseudocode):

```
take(order, step, rates, ledger):
    key = StepKey(phase_index, step, window)
    pending = feeder.claimed(key, order)              # MISSED without ahead
    if pending is MISSED:
        pending = feeder.compose(compose_fn(order, key))   # inline, as today
    if pending is None: return {}                      # nothing fit
    manifest = feeder.launch(pending, rates)           # finish, advance, copy
    count the composer's underfill; record fills and served (ledger)
    if ahead and isinstance(order, MixOrder) and runner.composes_alongside:
        feeder.start_ahead(StepKey(phase_index, step + 1, window), order,
                           compose_fn(order, next key))
    runner.run(manifest.lesson_dojos())                # replay: the compose thread runs now
    record ledger rows
    return manifest.drawn()
```

Speculation, not requests: the next step is composed for the *same*
order. In a mixed phase the order (`MixOrder(active)`, a frozen value) is
the same step after step until a window change
(`_mixed_steps_until_window_change` keeps one order until then), so the
guess almost always holds; a miss costs one discarded compose and an
inline one, today's cost. One-dojo steps (`DojoOrder`) never start one.

**Round ends settle.** The trainer's rule for the runway is that "sweeps,
scoring and unit moves never run beside a plan" (resident README,
ResidentTrainer). Round-end work can move units before any feeder entry
point runs (a phase that ends at `judge_round` opens the next phase's
StageManager window first; a sweep may move units before its first
scoring step). So the trainer calls `engine.settle()` at the end of
`_train_round`, before validation: `StepEngine` gains `settle()`, a no-op
for `RunwayEngine`, `feeder.settled()` for `ProgramEngine`. `stop` settles
and closes too.

**No speculation across graph warm-up and capture.** `torch.cuda.graph`
captures in the global error mode, where a CUDA call from another thread
(the compose thread's event wait) breaks the capture. `composes_alongside`
is True only for a `StepGraph` in the CAPTURED state; the first step of
each phase is composed inline.

### Configuration

`step: compose_ahead: true | false` (`step_parsing.py`; `StepSettings`
gains it). Default **false** until the spike and the golden test pass,
then true. Refused with `mode: eager` and with `engine: runway`.

## Contract manifest

```python
# src/training/resident/step_feeder.py
@dataclass(frozen=True, eq=False)
class PendingStep:
    """A composed TRAIN step in the training slot, its builder not yet
    finished: launch it, or discard it."""
    builder: StepBuilder
    added: int                      # examples and lessons the compose added (> 0)

class StepFeeder:
    def compose(self, compose: Callable[[StepBuilder], int]) -> PendingStep | None:
        """Host half of a TRAIN step: wait for the training slot's last copy,
        a builder over it, compose; None when nothing was added (the builder
        dropped). Thread contract: may run on ComposeAhead's worker while the
        training thread touches neither the feeds nor the training slot.
        Side effects: writes the host slot; the feeds hold pending draws."""

    def launch(
        self, pending: PendingStep, learning_rates: tuple[float, float]
    ) -> StepManifest:
        """Training-thread half: finish, advance every feed, queue the copy
        (as train_step's copy). Exceptions: ValueError for a pending step
        other than the slot's current one."""

    def discard(self, pending: PendingStep) -> None:
        """Drop an unfinished pending step (the feeds forget its draws)."""

    def start_ahead(
        self, key: StepKey, order: StepOrder,
        compose: Callable[[StepBuilder], int],
    ) -> None:
        """Compose (key, order) on the worker (ComposeAhead.start)."""

    def claimed(self, key: StepKey, order: StepOrder) -> PendingStep | None | Missed:
        """ComposeAhead.claimed; MISSED when nothing ahead matches."""

    def settled(self) -> None:
        """Wait for and discard any compose in flight. train_step,
        scoring_step and on_window call it first."""

    def train_step(
        self,
        compose: Callable[[StepBuilder], int],
        learning_rates: tuple[float, float],
    ) -> StepManifest | None:
        """Unchanged behaviour: settled, then launch(compose(...)) or None."""

# src/training/resident/compose_ahead.py
class StepKey(NamedTuple):
    phase_index: int
    step: int
    window: int

class Missed(enum.Enum):
    MISSED = enum.auto()
MISSED = Missed.MISSED

class ComposeAhead:
    def start(
        self, key: StepKey, order: StepOrder,
        compose: Callable[[], PendingStep | None],
    ) -> None: ...
    def claimed(self, key: StepKey, order: StepOrder) -> PendingStep | None | Missed: ...
    def settled(self, discard: Callable[[PendingStep], None]) -> None: ...
    def close(self, discard: Callable[[PendingStep], None]) -> None: ...

# src/training/resident/step_engines.py (StepEngine protocol gains)
def settle(self) -> None:
    """Finish any work the engine runs ahead of the trainer, so nothing
    runs beside round-end work (validation, sweeps, scoring, unit moves).
    Called by the trainer at the end of every training round."""

# src/training/resident/step_graph.py (StepRunner gains)
@property
def composes_alongside(self) -> bool:
    """Whether another thread may compose while this runner runs: True only
    for a StepGraph that has captured; False for EagerRunner."""

# src/training/resident/step_composers.py
# ReservedShares reports a step's underfill on its result instead of
# counting it at compose time (the engine counts it at launch).
```

`StepRequest`, the runway and the rest of the trainer are unchanged.

## Tests the build needs

- **Golden (GPU, graph mode):** a mixed run of N steps with compose ahead
  equals the same run inline, bitwise: every step's StepInput arrays,
  the final weights, the ledger's counters and `underfilled_steps`.
- **Mechanism (CPU):** `ComposeAhead` and the feeder's split over a test
  feeder whose training slot has its own device set (copied at launch),
  and a fake runner with `composes_alongside` True: the same equality.
- **Misses:** an order change and a window change discard the
  speculation, move no cursor, and the cursor's next peek after a
  discarded peek returns the same examples (`ExampleCursor.advance` is
  relative to the last peek); the run equals the inline one.
- **Settles:** `train_step`, `scoring_step`, `on_window` and
  `engine.settle` each wait for and discard a compose in flight (one that
  blocks on an event the test controls).
- **Errors:** a compose that raises is re-raised at its take (counted as
  that step's failure, as inline); a discarded one's error is dropped.
- **Capture:** no compose starts before the graph has captured; eager
  mode and the runway engine refuse `compose_ahead`.

## Measure after the build

In the notebook: ms/step, cards/s, examples graded/s and diet loss
against `mixed_ledger_fix` and `mixed_graph` (bar ≥ 1.3x, the same loss
within the seed drift); speculation misses per round (expected ~1 per
window change); the training thread's GIL wait (py-spy).
