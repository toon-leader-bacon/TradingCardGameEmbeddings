"""The StepEngine seam (plans/archive/step_program.md, build step 4d): what a
training step is, behind one Strategy, so ResidentTrainer's phases,
rounds, faults, validation, checkpoints and logs are shared.

RunwayEngine (runway_engine.py) is today's path: the runway plans each
requested dojo step, TrainingStep runs it, PlannedScoring scores. The
ProgramEngine (program_engine.py) is the step program's: the StepFeeder
builds each step, one StepProgram per phase trains it over the run's
head banks, ProgramScoring scores. The trainer calls, in order: at a phase's
start, enter_window (its first window) then open_phase; each round,
train_heads; per step, request (the step and the ones ahead, up to
depth) then take; around a decided window, leave_window, the
StageManager's move, enter_window; at round end, read_counts, the
scorer, reset_head; after a raising step, clear_gradients; at the end,
stop. has_head answers the trainer's checks at construction; head_state
is read at each latest/ save.

What a step trains is its StepOrder (step_orders.py, build step 5a): a
DojoOrder from the round schedule for an engine that does not mix, a
MixOrder over the window's active dojos for one that does (depth 0).
"""

from typing import Any, Mapping, NamedTuple, Protocol

import torch

from src.dojos.resident.planned_dojo import DrafterView
from src.training.plan import Phase
from src.training.resident.runway import RunwayCounts, StepRequest
from src.training.resident.scoring import SplitScorer
from src.training.resident.step_ledger import StepLedger
from src.training.resident.step_orders import StepOrder


class LearningRates(NamedTuple):
    """One step's learning rates: the encoder's and the heads' (the
    phase's, times the schedule's multiplier)."""

    encoder: float
    heads: float


class StepEngine(Protocol):
    """Takes a run's training steps and scores its dojos."""

    @property
    def mixes(self) -> bool:
        """Whether take wants a MixOrder (True; depth is then 0) or a
        DojoOrder. Inputs: none. Output: bool. Side effects: none.
        Exceptions: none."""
        ...

    @property
    def depth(self) -> int:
        """Steps requested ahead of the one taken (0: each is built when
        taken). Inputs: none. Output: int >= 0. Side effects: none.
        Exceptions: none."""
        ...

    @property
    def scorer(self) -> SplitScorer:
        """The run's scorer (round validation and sweeps score through
        it). Inputs: none. Output: SplitScorer. Side effects: none.
        Exceptions: none."""
        ...

    def open_phase(
        self, phase: Phase, phase_index: int, encoder: torch.optim.Optimizer | None
    ) -> None:
        """Start phase: its encoder optimizer (None: the encoder is
        frozen; the trainer set requires_grad), clip and step seeds.
        Inputs: phase, phase_index (the plan's), encoder.
        Output: none. Side effects: the engine's phase state.
        Exceptions: ValueError as the engine's step builder (an encoder
        optimizer over other parameters)."""
        ...

    def has_head(self, dojo: str) -> bool:
        """Whether dojo has trained head weights (False: a headless dojo,
        which trains only the encoder). Inputs: dojo. Output: bool.
        Side effects: none. Exceptions: KeyError for an unknown dojo."""
        ...

    def train_heads(self) -> None:
        """Put the trained heads in train mode (round validation puts them
        in eval). Inputs: none. Output: none. Side effects: module modes.
        Exceptions: none."""
        ...

    def head_state(self) -> Mapping[str, Any]:
        """The heads' training state for a checkpoint's state.pt (weights
        and optimizer state; any keys but "encoder_optimizer").
        Inputs: none. Output: name -> state (tensors may be on the device:
        the checkpointer synchronizes). Side effects: none.
        Exceptions: none."""
        ...

    def load_head_state(self, state: Mapping[str, Any]) -> None:
        """Put back a head_state() (a resume). Call after open_phase and
        the window's entry, before the phase's first take (a captured
        graph's tensors must not be swapped once it runs).
        Inputs: state. Output: none. Side effects: writes the heads and
        their optimizer state in place. Exceptions: ValueError when state
        does not fit the engine's heads, or the engine cannot resume."""
        ...

    def request(self, request: StepRequest) -> None:
        """Queue a step to take later, in place order. Inputs: request.
        Output: none. Side effects: the queue (none for an inline engine).
        Exceptions: RunwayFault for a place out of order or a stopped
        engine."""
        ...

    def take(
        self, order: StepOrder, step: int, rates: LearningRates, ledger: StepLedger
    ) -> Mapping[str, int]:
        """Take step step for order (requested ahead when a DojoOrder):
        train on it (weights move unless it is non-finite) and count its
        dojos in ledger.
        Inputs: order (a MixOrder exactly when mixes), step (the phase's
        step index), rates, ledger.
        Output: kept examples per dojo that drew (what the StageManager
        counts; empty for a step that drew nothing).
        Side effects: weights, optimizer state, the ledger, the engine's
        cursors. Exceptions: TypeError for the other order kind;
        RunwayFault (the engine itself failed: the run stops); anything
        else is the step's own failure (the trainer counts it for every
        dojo of the order and calls clear_gradients)."""
        ...

    def clear_gradients(self) -> None:
        """Drop every gradient a raising step left. Inputs: none.
        Output: none. Side effects: gradients set to None.
        Exceptions: none."""
        ...

    def leave_window(self) -> None:
        """Before the trainer enters a window it decided: drop the steps
        requested for the old one (their examples are drawn again).
        Inputs: none. Output: none. Side effects: the queue and cursors.
        Exceptions: none."""
        ...

    def enter_window(self, window: int, views: Mapping[str, DrafterView]) -> None:
        """The window just entered (its run-wide number) and the views of
        the dojos it trains: their TRAIN cursors start over them (may
        come before open_phase). Inputs: window, views. Output: none.
        Side effects: the cursors. Exceptions: the engine's (a view of a
        dojo it cannot draw)."""
        ...

    def read_counts(self) -> RunwayCounts:
        """The planning counts since the last read (then reset; an inline
        engine never starves). Inputs: none. Output: RunwayCounts.
        Side effects: resets them. Exceptions: none."""
        ...

    def reset_head(self, dojo: str) -> bool:
        """Redraw dojo's head and clear its optimizer state.
        Inputs: dojo. Output: False when dojo has no head (nothing reset).
        Side effects: the head's weights and optimizer state.
        Exceptions: KeyError for an unknown dojo."""
        ...

    def stop(self) -> None:
        """End the run's planning (idempotent). Inputs: none. Output: none.
        Side effects: stops planner threads. Exceptions: none."""
        ...
