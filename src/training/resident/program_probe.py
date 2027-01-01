"""The step program's VRAM probe step (vram_probe.py measures it, through
ProgramEngine.probe_step): the heaviest a TRAIN step and a scoring step
hold at once, at the run's step shapes.

The probe step: the feeder's device sets hold an empty step each (every
card padding, every lesson block padding). The shapes are fixed, so the
memory a step takes does not depend on what it holds: a captured graph
replays every step at one allocation, and the step program, being
capture-safe, has no data-dependent shapes (boolean masking, nonzero)
on the device in eager mode either, a StepProgram
over the run's banks and BankAdamW with a fused AdamW of its own over
every model parameter (a phase that trains the encoder, the heaviest),
then by mode:
- graph: the phase's StepGraph warmed up (held runs) and captured, never
  replayed, so its pool is held and nothing has stepped;
- eager: PROBE_STEPS held runs, every bank graded (the second beside the
  optimizers' lazy state).
Then, the graph's pool still held, one scoring step in eval mode over
the scoring set: the validation and scoring passes a round runs while
the phase's graph is held (the spill the runway probe missed).

Nothing of the run changes: held runs skip both optimizers (weights,
moments and step counts), the model's state dict is restored
(ModelSnapshot), the graph is released and the probe's optimizer
dropped, the CPU and device RNG states are restored, and the assembly
draws from a generator of the probe's own. Every gradient must be None
before, and is after (vram_probe.probe_session, the frame both probes
share).
"""

from typing import TYPE_CHECKING, Callable

import torch

from src.dojos.resident.head_banks import HeadBanks
from src.training.loss_weighting import LossWeighting
from src.training.resident.bank_optimizers import BankAdamW
from src.training.resident.step_graph import StepGraph
from src.training.resident.step_program import (
    ProgramAssembly,
    ProgramLearning,
    ProgramLoss,
    StepProgram,
)
from src.training.resident.step_spec import StepMode
from src.training.resident.vram_probe import PROBE_SEED, PROBE_STEPS, probe_session

if TYPE_CHECKING:  # program_engine imports this module
    from src.training.resident.program_engine import ProgramParts

# The clip norm of the probe's runs (held: it changes no memory)
PROBE_MAX_GRAD_NORM = 1.0


def probe_program_step(
    parts: "ProgramParts",
    bank_optimizer: BankAdamW,
    weighting: LossWeighting | None,
) -> None:
    """The step program's probe step at parts' shapes (module docstring),
    leaving the run as it was.

    Inputs: parts (the engine's; its model on the assembler's device,
        every gradient None), bank_optimizer (the run's, over parts'
        banks), weighting (the plan's loss weighting).
    Output: none.
    Side effects: device work; writes the feeder's host slots and device
        sets (an empty step each); allocates and frees the probe's
        activations, gradients, optimizer state and graph pool. The
        model's parameters, buffers, requires_grad flags and mode, the
        banks and their optimizer state, and the RNG states are as
        before.
    Exceptions: ValueError if a model parameter holds a gradient; as
        StepProgram and StepGraph (CaptureFault); torch.OutOfMemoryError
        when the step does not fit at all.

    Example:
        >>> probe_program_step(engine_parts, bank_optimizer, plan.loss_weighting)
    """
    model = parts.model
    device = parts.assembly.assembler.device
    feeder = parts.feeder
    feeder.write_empty_steps()

    # Inside the probe's frame; the banks' gradients cleared however it ends
    release: Callable[[], None] = _nothing
    with probe_session(model, device):
        try:
            program = _probe_program(parts, bank_optimizer, weighting)

            # The TRAIN step at its heaviest, then a scoring step beside it
            release = _held_train_step(program, parts)
            model.train(False)
            generator = torch.Generator(device=device)
            generator.manual_seed(PROBE_SEED)
            program.score(feeder.scoring_set, generator)
        finally:
            release()
            bank_optimizer.zero_grad()


def _probe_program(
    parts: "ProgramParts",
    bank_optimizer: BankAdamW,
    weighting: LossWeighting | None,
) -> StepProgram:
    """A StepProgram over parts' banks and shapes, its own fused AdamW over
    every model parameter, the run's BankAdamW, and an assembly drawing
    from a generator of its own.

    Private helper - single consumer is probe_program_step.
    Inputs: parts (every model parameter wanting grad), bank_optimizer,
        weighting. Output: StepProgram.
    Side effects: builds the AdamW (its state waits for a step).
    Exceptions: as StepProgram.
    """
    device = parts.assembly.assembler.device
    generator = torch.Generator(device=device)
    generator.manual_seed(PROBE_SEED)
    encoder = torch.optim.AdamW(parts.model.parameters(), fused=True)

    def banks_of(banks: HeadBanks) -> BankAdamW:
        """ProgramLearning's factory: the run's BankAdamW, whatever banks.
        Inputs: banks (parts'). Output: BankAdamW. Side effects: none.
        Exceptions: none."""
        return bank_optimizer

    learning = ProgramLearning(
        encoder, ProgramLoss.of(weighting, PROBE_MAX_GRAD_NORM), banks_of
    )
    feeder = parts.feeder
    return StepProgram(
        parts.model,
        ProgramAssembly(parts.assembly.assembler, generator),
        parts.banks,
        feeder.device_set.shape,
        learning,
        feeder.scoring_set.shape,
    )


def _held_train_step(program: StepProgram, parts: "ProgramParts") -> Callable[[], None]:
    """The probe's TRAIN step by parts' mode (module docstring): what frees
    what it holds (the graph's release; nothing for eager).

    Private helper - single consumer is probe_program_step.
    Inputs: program, parts. Output: a release callable.
    Side effects: device work; a graph's pool (held until released).
    Exceptions: as StepGraph.capture and StepProgram.run.
    """
    inputs = parts.feeder.device_set
    if parts.mode is StepMode.GRAPH:
        graph = StepGraph(program, inputs)
        graph.capture()
        return graph.release
    for _ in range(PROBE_STEPS):
        program.run(inputs, None, held=True)
    return _nothing


def _nothing() -> None:
    """Nothing to release (an eager probe). Private helper - consumers are
    probe_program_step and _held_train_step. Inputs: none. Output: none.
    Side effects: none. Exceptions: none."""
