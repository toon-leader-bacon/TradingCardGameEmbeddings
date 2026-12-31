# Resume a resident run from latest/

**Status:** draft (2026-12-31), scope awaiting the user's decision.

A long mixed-graph run must survive a crash, a low-memory stop or a
reboot: `scripts/run_resident_training.py <run_directory> --resume`
continues the run in its own run directory from `latest/`, at the round
after the one `latest/` saved. No trainer resumes today
(src/training/TODO.md, "Decide about resume"), so this sets the pattern.

## Scope: warm resume (recommended)

Restored exactly: the model's weights, the encoder optimizer, the head
banks and BankAdamW (program engine) or the dojo heads and their
optimizers (runway engine), the phase and round reached, the step count
the learning-rate schedule reads, every decision the next round depends
on (saturation tracker, previous statuses, quarantined dojos, the
StageManager's open phase, the schedule RNG), the phase's best and the
checkpointer's record of it, and the run's record files continued.

Not restored, by design: positions in the data streams and the
generators' states. On resume, each dojo's TRAIN cursor starts a fresh
pass, and the runway engine's training generator, the vector edits'
generator and the default CUDA generator (dropout) are reseeded, all
from (run seed, phase index, resumed round). The step's mod seeds are
already a function of (seed, phase, step) (`runway.training_seeds`), so
they continue unchanged. A resumed run therefore sees a different TRAIN
order and different random draws from an uninterrupted one. That costs
no reproducibility the project has: two runs at one seed already differ
(parity pilot, 12-29).

Exact resume (every cursor's pass and offset, every drafter's and
composer's RNG, the StepFeeder's queue, the generators' states) is left
out: it touches every drafter and composer, and would be bit-exact only
on top of runs that are not deterministic anyway.

Out of scope: resuming from a `<phase>_roundNNNN/` best (only `latest/`
has state.pt); a changed config (refused); mid-round resume (a round is
~40 s of training at B 2,048).

## Changes to the round's end

Today `_run_phase` runs, per round: `_notify`, then the checkpoints
(best, then latest), then `_reset_heads`, then `_send_candidates`. A
resume from that `latest/` would lose the round's head resets and its
window decision. New order: `_notify`, the best (before resets: it
saves the heads that earned it), `_reset_heads`, `_send_candidates`,
then `latest/`. `latest/` is then the whole end-of-round state, and the
resumed run starts at the next round's first step with nothing to
replay.

A crash between the best and `latest/` leaves a best newer than
`latest/`. On resume, a `<phase>_roundNNNN/` past `latest/`'s round is
deleted (its round will be trained again) and logged.

## Components

- **TrainerState** (new, private module beside `resident_trainer.py`):
  the trainer's own bookkeeping at a round's end, the Memento it saves
  and restores; typed fields only (manifest below).
- **StageManager** gains `phase_state() -> StagedPhase` and
  `reopen_phase(phase, held_out, state) -> TrainingWindow`: the open
  phase's current window, candidates, drawn and pending sets, and its
  policy's own bookkeeping (a policy method pair:
  `state() -> PolicyState` / `restored(state)`). `reopen_phase` enters
  the saved window (moving its units) instead of the policy's first, so
  the trainer opens a resumed phase through it in place of
  `open_phase`, then numbers the window and sends it to the engine as
  usual.
- **SaturationTracker** gains `state() -> TrackerState` and
  `restore(state)`.
- **PhaseFaults:** its resumable state is the quarantined set
  (`frozenset[str]`); the ledger's counters are per round.
- **The samplers** are stateless: nothing saved.
- **StepEngine** gains `load_head_state(state)` beside `head_state()`.
  Program engine: the head banks' `load_state_dict` and BankAdamW's
  `load_state_dict` (into its flat state in place, so the graph's
  tensors stay the same objects). Runway engine: the heads and
  HeadOptimizers, each tensor kept on the tier the StageManager has it
  on. Called after `engine.open_phase` and the saved window's entry,
  before the first `take` (step_graph.py: no optimizer may swap tensors
  while the phase is open and captured; capture happens at the first
  step).
- **The checkpointer** writes `TrainerState` into `latest/state.pt`
  under `"trainer"`, gains `load_latest() -> LatestState | None`, and
  `adopt_best(phase, record)` to seed its `PhaseBests` (so the next
  best deletes the old one).
- **The trainer:** `run(resumed)` skips the phases before the saved one,
  opens the saved phase through `reopen_phase`, restores the tracker,
  statuses, quarantines, schedule RNG, step attempts and window number,
  loads the encoder optimizer and the head state, reseeds the
  generators, offsets `started` by the saved training seconds, and
  starts the round loop at the saved round + 1.
- **Listeners:** `CsvRunListener`, `RoundScoresCsvListener` and the
  checkpoint record (`rounds_checkpoints.csv`) already append; each
  gains a truncation to rows at or before the saved (phase, round)
  (round indexes restart per phase). `run.log` gets a resume marker
  line.
- **The run script:** `--resume` reads the run directory's
  `run_config.yaml` (the document after `--overrides`) as the config,
  skips `require_new_run_directory`, keeps the VRAM probe file, rebuilds
  the run as usual (X, the feature cache), then hands `LatestState` to
  `run`.

## Contract manifest

```python
@dataclass(frozen=True)
class TrainerState:
    phase_index: int
    round_index: int                        # the round latest/ saved (resume at +1)
    step_attempts: int
    window_number: int
    training_seconds: float
    schedule_rng: tuple[Any, ...]           # random.Random.getstate()
    previous_statuses: Mapping[str, DojoStatus]
    tracker: TrackerState
    quarantined: frozenset[str]
    stage: StagedPhase
    best: PhaseBest | None

class LatestState(NamedTuple):
    directory: Path                         # the run's latest/
    trainer: TrainerState
    encoder_optimizer: Mapping[str, Any] | None
    head_state: Mapping[str, Any]           # StepEngine.head_state()'s entries

class ResidentCheckpointer(Protocol):
    def save_latest(self, model, head_state, optimizer, plan, report,
                    trainer: TrainerState) -> CheckpointRecord: ...
    def load_latest(self) -> LatestState | None: ...
    def adopt_best(self, phase: str, record: CheckpointRecord) -> None: ...

class StageManager:
    def phase_state(self) -> StagedPhase: ...
    def reopen_phase(self, phase: Phase, held_out: frozenset[str],
                     state: StagedPhase) -> TrainingWindow: ...   # entered

class StepEngine(Protocol):
    def load_head_state(self, state: Mapping[str, Any]) -> None: ...

class ResidentTrainer:
    def run(self, resumed: LatestState | None = None) -> TrainingResult: ...
```

Refusals, before any training: a `latest/` whose state.pt has no
`"trainer"` (saved before this change); a run directory with no
`latest/`; a rebuilt run whose dojo set, bank shapes or phase names
differ from the saved state's.

## Tests

- Round trip per part: restore(state()) reproduces the part's next
  decision (tracker statuses, the policy's next window, BankAdamW's
  next update bit for bit, the quarantined set).
- Round end order: `latest/` holds the post-reset heads and the next
  round's window.
- Trainer, CPU, tiny config: run 4 rounds; run 2, stop, resume to 4.
  The resumed rounds 2-3 have the same step counts, learning rates,
  statuses, windows and quarantines.
- Records after a resume: one row per (phase, round) in each CSV; a
  best newer than `latest/` is deleted; the next best deletes the
  adopted one.
- Refusals as above.
