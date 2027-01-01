"""How a phase's StepProgram runs its TRAIN steps (plans/archive/step_program.md,
build step 5b; `step: mode:`): the StepRunner Strategy.

EagerRunner calls the program on each step, grading only the step's
lesson dojos' banks. StepGraph captures one step and replays it: every
bank graded (the fixed shape), the host's per-step work gone.

StepGraph's first run:
- warm-up: WARMUPS eager runs of the real step on a side stream (the side
  stream waits for the current one, which waits for the feeder's copy;
  the current one waits for the side stream after), every bank graded, each run held (the
  optimizers skip as for a non-finite step: weights, moments and step
  counts unchanged). Holding covers the optimizers only, so the vector
  edits' generator and the default CUDA generator (dropout) are
  snapshotted before the warm-up and restored after it: graph step 1
  draws what eager step 1 would;
- capture of one run (every bank graded), the vector edits' generator
  registered with the graph, then the first replay. Every later run
  replays.

The graph reads the feeder's one device set at fixed addresses (each
step is written there before its replay; a scoring step between replays
may rewrite it too, as the next TRAIN step is written over it); the
program's tallies are the graph's outputs, rewritten by each replay. The
model's mode is the phase's at capture (train, or eval for a frozen
encoder): eager scoring's eval() never reaches a replay. Nothing may
swap a tensor the graph reads while the phase is open (a parameter or
buffer reassigned, module.to, an optimizer's load_state_dict): the
replay would keep reading the old one. Gradients are set to None inside the graph, as eager
runs do: they live in the graph's private pool between backward and the
optimizers. A warm-up or capture that raises leaves the graph broken:
CaptureFault, a RunwayFault, so the run stops rather than counting a
dojo's failure (a failed capture can leave the stream unusable on ROCm).
"""

import enum
import logging
import time
from typing import Collection, Protocol

import torch

from src.training.resident.runway import RunwayFault
from src.training.resident.step_program import StepProgram
from src.utils.step_planning.step_input import StepInput

_LOGGER = logging.getLogger(__name__)

# Eager runs before capture (the allocator, kernels' workspaces, lazy state)
WARMUPS = 3


class CaptureFault(RunwayFault):
    """A StepGraph's warm-up or capture raised (the cause chained), or a
    broken or released graph was run: no later step can be replayed."""


class _GraphState(enum.Enum):
    """A StepGraph's life: FRESH (not yet captured), CAPTURED (replays),
    BROKEN (its warm-up or capture raised), RELEASED (its phase ended)."""

    FRESH = "fresh"
    CAPTURED = "captured"
    BROKEN = "broken (its warm-up or capture raised)"
    RELEASED = "released"


class StepRunner(Protocol):
    """Runs a phase's TRAIN steps over the feeder's device set."""

    def run(self, lessons: Collection[str]) -> None:
        """One TRAIN step of the device set as it stands.

        Inputs: lessons (the step's lesson dojos, its manifest's).
        Output: none. Side effects: as StepProgram.run.
        Exceptions: the program's; CaptureFault for a graph.
        """
        ...

    def release(self) -> None:
        """Free what the runner holds (the phase ended). Inputs: none.
        Output: none. Side effects: as the runner's. Exceptions: none."""
        ...


class EagerRunner:
    """Satisfies StepRunner: the program called on each step."""

    def __init__(self, program: StepProgram, inputs: StepInput) -> None:
        """Inputs: program (the phase's), inputs (the feeder's device set).
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> runner = EagerRunner(program, feeder.device_set)
        """
        self._program = program
        self._inputs = inputs

    def run(self, lessons: Collection[str]) -> None:
        """See StepRunner: StepProgram.run over the lessons' banks.

        Example:
            >>> runner.run(manifest.lesson_dojos())
        """
        self._program.run(self._inputs, lessons)

    def release(self) -> None:
        """See StepRunner: nothing to free."""


class StepGraph:
    """Satisfies StepRunner: one phase's captured TRAIN step (module
    docstring)."""

    def __init__(
        self, program: StepProgram, inputs: StepInput, warmups: int = WARMUPS
    ) -> None:
        """Inputs: program (the phase's, in train mode when it first runs),
            inputs (the feeder's device set, on a GPU, of the program's
            shape), warmups (>= 1).
        Output: none. Side effects: none (capture waits for the first run).
        Exceptions: ValueError for warmups < 1 or inputs off a GPU.

        Example:
            >>> graph = StepGraph(program, feeder.device_set)
        """
        if warmups < 1:
            raise ValueError(f"a graph warms up at least once, got {warmups}")
        if inputs.batch.chunk_ids.device.type != "cuda":
            raise ValueError("graph mode captures on a GPU only")
        self._program = program
        self._inputs = inputs
        self._warmups = warmups
        self._graph: torch.cuda.CUDAGraph | None = None
        self._state = _GraphState.FRESH

    def run(self, lessons: Collection[str]) -> None:
        """See StepRunner: the first run warms up, captures and replays;
        later ones replay. Every bank is graded (lessons unused).

        Exceptions: CaptureFault when the warm-up or capture raises (the
            graph is then broken), or for a broken or released graph.

        Example:
            >>> graph.run(manifest.lesson_dojos())
        """
        if self._state is _GraphState.FRESH:
            self.capture()
        if self._state is not _GraphState.CAPTURED or self._graph is None:
            raise CaptureFault(f"the step graph is {self._state.value}")
        self._graph.replay()

    def capture(self) -> None:
        """Warm up and capture the step without replaying it: the graph's
        pool is held and nothing has stepped (the warm-up runs are held),
        what the VRAM probe measures beside a scoring step.

        Inputs: none. Output: none.
        Side effects: as _warm_up and _captured; the graph is captured.
        Exceptions: CaptureFault when the warm-up or capture raises (the
            graph is then broken), or for a graph not fresh.

        Example:
            >>> graph.capture()
        """
        if self._state is not _GraphState.FRESH:
            raise CaptureFault(f"the step graph is {self._state.value}, not fresh")
        try:
            self._warm_up()
            self._graph = self._captured()
        except Exception as failure:
            self._state = _GraphState.BROKEN
            raise CaptureFault(
                "the step graph's warm-up or capture failed"
            ) from failure
        self._state = _GraphState.CAPTURED

    def release(self) -> None:
        """See StepRunner: drop the graph (its pool goes once nothing it
        allocated is referenced: the program's tallies and the encoder's
        found_inf go with the phase's program); later runs raise."""
        self._graph = None
        self._state = _GraphState.RELEASED

    def _warm_up(self) -> None:
        """warmups eager runs of the step on a side stream, every bank
        graded, held (the optimizers skip), the encoder's AdamW made
        capturable first (nothing for a frozen encoder); both generators
        restored after (module docstring).

        Private helper - single consumer is capture.
        Inputs: none. Output: none.
        Side effects: allocations, kernels' workspaces, the optimizers'
            lazy state; the encoder's param groups' capturable.
        Exceptions: whatever the program raises.
        """
        program = self._program
        program.make_capturable()
        device = self._inputs.batch.chunk_ids.device
        edits = program.generator.get_state()
        dropout = torch.cuda.get_rng_state(device)
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(self._warmups):
                program.run(self._inputs, None, held=True)
        torch.cuda.current_stream(device).wait_stream(side)
        program.generator.set_state(edits)
        torch.cuda.set_rng_state(dropout, device)

    def _captured(self) -> torch.cuda.CUDAGraph:
        """One run of the step captured (every bank graded), the vector
        edits' generator registered.

        Private helper - single consumer is capture.
        Inputs: none. Output: CUDAGraph (not yet replayed).
        Side effects: the graph's pool; logs the capture's time.
        Exceptions: whatever capture raises.
        """
        result = torch.cuda.CUDAGraph()
        result.register_generator_state(self._program.generator)
        started = time.perf_counter()
        with torch.cuda.graph(result):
            self._program.run(self._inputs, None)
        _LOGGER.info("step graph captured in %.2f s", time.perf_counter() - started)
        return result
