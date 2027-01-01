"""The VRAM probe (plans/archive/packed_slots.md, "Built: the VRAM probe
and slot use"): one training step at full shapes at assembly, its peak device
memory measured, and the run refused when that peak plus what the run
adds later passes the device's memory. It runs inside assembly, so
scripts/run_resident_training.py --check-only refuses too.

The probe step: a DeviceStep with every slot and every card real
(B_max cards sharing P_max slots, each slot weight 1, every vector mod
entry selected everywhere, chunk id 0: a throwaway row), assembled,
through the model in train mode, a stand-in loss (the embeddings' mean
square), backward, and a step of a fused AdamW of its own over every
model parameter: the encoder's work in a phase that trains it, the
heaviest a phase does. The step runs PROBE_STEPS (2) times with the same
optimizer: AdamW makes its state in its first step, so only the second
forward and backward run beside it, as every training step after a
phase's first does. Group ids are singletons: GroupAttention runs
the batch as one [B, B] sequence whatever the groups, so they set no
shape. P_max below B_max leaves some cards no slot (assembly does not
refuse it; such a card costs a row, no slot). The slots are spread
evenly over the cards: the worst case for
a reader whose cost is linear in P (today's); a reader whose cost grows
with each card's width squared needs another spread.

What the probe leaves out is covered by a margin of the declared
activation reserve (run.activation_reserve_mib) on top of the peak: the
dojo heads and losses ([B]-row work), allocator fragmentation beyond
the peak's reserved bytes, and round scoring and canonical reading
(forward only, after a step's activations are freed, and checked
against the reserve at assembly).

Nothing of the run changes: the model's state dict (parameters and
buffers) is cloned to the host before and loaded back after (in place,
so every optimizer keeps its parameters), the probe's optimizer is
dropped, every parameter's requires_grad and the model's mode are put
back, the CPU and device RNG states are restored (dropout draws from
the device's), and the assembler draws from a generator of the probe's
own. Every gradient must be None before (as at assembly), and is after.
Off CUDA there is no peak to measure: the probe is skipped.

probe_step is the runway's step. With run: engine: program, measured_vram
measures the step program's instead (program_probe.py, through
ProgramEngine.probe_step): its graders, its captured graph's pool and a
scoring step beside it, which grow with B (at B 4,096 a mixed graph run
reserved 17.2 GiB against a 15.2 GiB runway-probe worst case,
experiments/2026-12-29_step_program_parity). The trainer also checks
the device itself (require_within_device, at every log window and round
end): torch reserving more than the device holds can only be served
from shared system memory (silently, and several times slower, on
Windows), so the run stops with DeviceMemoryOverrun then.
"""

from contextlib import contextmanager
from typing import Callable, Iterator, NamedTuple

import torch

from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.resident.dojo_planning import PlanningParts
from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.step_planning.step_limits import StepLimits

# The probe's own generator seed: its draws never touch the run's
PROBE_SEED = 0
# Steps the probe takes: the second runs beside the optimizer's state
PROBE_STEPS = 2
_MIB = 2**20


class VramProbeReading(NamedTuple):
    """What the probe measured and what it is checked against, in bytes.

    allocated_before: allocated when the probe started (X, the model, the frozen
        stages, the scoring sets). peak_allocated, peak_reserved: the
        most allocated and reserved by torch during the probe step.
    room_bytes: what the run adds later: the most units the StageManager
        may hold (its budget less its fixed part) and the trainer's
        device step sets (one more than the run holds beside the probe's
        own set: about a megabyte, harmless).
    margin_bytes: the activation reserve (module docstring).
    available: the device memory this process can have (free plus what
        torch's allocator already holds). device_total: the device's.
    """

    allocated_before: int
    peak_allocated: int
    peak_reserved: int
    room_bytes: int
    margin_bytes: int
    available: int
    device_total: int

    @property
    def worst_bytes(self) -> int:
        """The run's worst device memory: the peak reserved, the room and
        the margin. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return self.peak_reserved + self.room_bytes + self.margin_bytes

    @property
    def fits(self) -> bool:
        """Whether worst_bytes stays within available.
        Inputs: none. Output: bool. Side effects: none. Exceptions: none."""
        return self.worst_bytes <= self.available

    def as_record(self) -> dict[str, int | bool]:
        """Every field, worst_bytes and fits, for a run's record file.

        Inputs: none. Output: dict. Side effects: none. Exceptions: none.

        Example:
            >>> json.dumps(reading.as_record())
        """
        return {**self._asdict(), "worst_bytes": self.worst_bytes, "fits": self.fits}


class VramProbeError(ValueError):
    """The run's worst device memory passes the device's (a ValueError: an
    assembly refusal like the others)."""


class DeviceMemoryOverrun(RuntimeError):
    """Torch reserved more than the device's memory during training: the
    excess is served from shared system memory, so the run stops."""


def require_within_device(device: torch.device, where: str) -> None:
    """Stop a run whose peak reserved device memory (since the last peak
    reset) passes the device's total memory (module docstring).

    Inputs: device (a CUDA device), where (named in the error, e.g.
        "[resident] round 3").
    Output: none. Side effects: none (reads the allocator's stats and the
        device's memory info, no synchronization).
    Exceptions: DeviceMemoryOverrun naming the peak and the device's
        memory, and what to lower.

    Example:
        >>> require_within_device(torch.device("cuda"), "[resident] round 0")
    """
    reserved = torch.cuda.max_memory_reserved(device)
    _, total = torch.cuda.mem_get_info(device)
    if reserved <= total:
        return
    raise DeviceMemoryOverrun(
        f"{where}: torch reserved {_mib(reserved)} MiB at its peak, past the "
        f"device's {_mib(total)} MiB (the excess spills to shared system memory); "
        "lower run.step_budget or run.slot_budget (the VRAM probe missed it: "
        "report the config)"
    )


def probe_step(model: ChunkedCardModel, planning: PlanningParts) -> None:
    """PROBE_STEPS full-shape training steps on throwaway rows, leaving
    the run as it was (module docstring). Runs on any device (measured_vram measures
    the memory).

    Inputs: model (on the assembler's device, every gradient None),
        planning (the run's: its assembler, limits and vector mod count).
    Output: none.
    Side effects: device work; allocates and frees the probe's step,
        activations, gradients and optimizer state. The model's
        parameters, buffers, requires_grad flags and mode, and the RNG
        states, are as before.
    Exceptions: ValueError if a parameter holds a gradient; whatever the
        assembler or model raises (the run's state restored first);
        torch.OutOfMemoryError when the step does not fit at all.

    Example:
        >>> probe_step(parts.model, parts.planning)
    """
    assembler = planning.assembler
    device = assembler.device
    step = full_device_step(planning.limits, planning.vector_mods, device)
    generator = torch.Generator(device=device)
    generator.manual_seed(PROBE_SEED)

    with probe_session(model, device):
        optimizer = torch.optim.AdamW(model.parameters(), fused=True)

        # Forward, backward and an optimizer step at full shapes, the
        # last beside the optimizer's state
        for _ in range(PROBE_STEPS):
            planned = assembler.assembled(step, generator)
            embeddings = model(planned.batch, planned.groups)
            embeddings.square().mean().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            del planned, embeddings


@contextmanager
def probe_session(model: ChunkedCardModel, device: torch.device) -> Iterator[None]:
    """A probe step's frame (this probe's and program_probe.py's): every
    gradient None first; the model's state snapshot (ModelSnapshot) and
    the CPU and device RNG states forked; inside, the model in train
    mode with every parameter wanting grad; after, however the body
    ends, every gradient cleared and the model restored.

    Inputs: model (every gradient None), device (the model's).
    Output: a context manager yielding nothing.
    Side effects: device-to-host copies of the state; the restore.
    Exceptions: ValueError if a parameter holds a gradient (before the
        body); whatever the body raises (after the restore).

    Example:
        >>> with probe_session(model, device):
        ...     model(batch, groups).square().mean().backward()
    """
    held = [name for name, p in model.named_parameters() if p.grad is not None]
    if held:
        raise ValueError(f"the probe needs every gradient None; {held[:3]} hold one")
    saved = ModelSnapshot.taken(model)
    with torch.random.fork_rng(devices=rng_devices(device)):
        try:
            model.train(True)
            model.requires_grad_(True)
            yield
        finally:
            model.zero_grad(set_to_none=True)
            saved.restore(model)


def measured_vram(
    model: ChunkedCardModel,
    planning: PlanningParts,
    room_bytes: int,
    margin_bytes: int,
    step: Callable[[], None] | None = None,
) -> VramProbeReading:
    """The probe step's peak on a CUDA device, beside what the run adds
    later and what the device has. A probe step that raises leaves the
    peak stats and the cache as they are (assembly fails then).

    Inputs: as probe_step (the assembler's device a CUDA one), room_bytes
        and margin_bytes (>= 0; VramProbeReading's), step (the probe step
        to measure, leaving the run as it was: the step program's,
        ProgramEngine.probe_step; None: probe_step over model and
        planning, the runway's).
    Output: VramProbeReading.
    Side effects: as probe_step; synchronizes; resets the device's peak
        memory stats before and after (the rounds' peaks measure
        training); empties the allocator's cache after.
    Exceptions: ValueError for a device that is not CUDA or a negative
        room or margin; as probe_step.

    Example:
        >>> reading = measured_vram(model, planning, room, reserve)
        >>> reading.fits
        True
    """
    device = planning.assembler.device
    # Validate inputs
    if device.type != "cuda":
        raise ValueError(f"the VRAM probe needs a CUDA device, got {device}")
    if room_bytes < 0 or margin_bytes < 0:
        raise ValueError(
            f"room and margin must be >= 0, got {room_bytes} and {margin_bytes}"
        )

    # The peak from here on is the probe's
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    if step is None:
        probe_step(model, planning)
    else:
        step()
    torch.cuda.synchronize(device)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)

    # What the device could give this process, then a clean slate
    free, total = torch.cuda.mem_get_info(device)
    available = free + torch.cuda.memory_reserved(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return VramProbeReading(
        before,
        peak_allocated,
        peak_reserved,
        room_bytes,
        margin_bytes,
        available,
        total,
    )


def require_fits(reading: VramProbeReading) -> None:
    """Refuse a run whose worst device memory passes the device's.

    Inputs: reading. Output: none. Side effects: none.
    Exceptions: VramProbeError naming the peak, the room, the margin and
        the device's memory, and what to lower.

    Example:
        >>> require_fits(reading)
    """
    if reading.fits:
        return
    raise VramProbeError(
        f"a full step peaks at {_mib(reading.peak_reserved)} MiB reserved; with "
        f"{_mib(reading.room_bytes)} MiB of room for the StageManager's units and "
        f"step sets and a {_mib(reading.margin_bytes)} MiB margin (the activation "
        f"reserve) the run may need {_mib(reading.worst_bytes)} MiB, past the "
        f"{_mib(reading.available)} MiB the device has: lower run.slot_budget, "
        "run.step_budget or run.vram_budget_mib"
    )


def full_device_step(
    limits: StepLimits, vector_mods: int, device: torch.device
) -> DeviceStep:
    """A DeviceStep with every card and slot real: card i owns slots
    [i * P // B, (i + 1) * P // B) (P >= B gives every card a slot),
    every weight 1, chunk id 0, every vector mod entry selected on every
    slot, singleton groups, copies 1.

    Inputs: limits, vector_mods (>= 0), device.
    Output: DeviceStep. Side effects: allocates on device.
    Exceptions: ValueError for vector_mods < 0 (DeviceStep.allocate).

    Example:
        >>> full_device_step(StepLimits(2, 5), 1, cpu).card_offsets
        tensor([0, 2, 5], dtype=torch.int32)
    """
    result = DeviceStep.allocate(limits, vector_mods, device)
    cards, slots = limits.max_cards, limits.max_slots
    offsets = torch.arange(cards + 1, dtype=torch.int64, device=device) * slots
    result.card_offsets.copy_(offsets // cards)
    result.chunk_ids.zero_()
    result.weights.fill_(1.0)
    result.vector_selections.fill_(True)
    result.group_ids.copy_(torch.arange(cards, device=device))
    result.copies.fill_(1.0)
    return result


class ModelSnapshot(NamedTuple):
    """What a probe step changes on the model: its state dict cloned to
    the host, every parameter's requires_grad, its mode (this probe's and
    program_probe.py's)."""

    state: dict[str, torch.Tensor]
    requires_grad: tuple[bool, ...]
    training: bool

    @classmethod
    def taken(cls, model: ChunkedCardModel) -> "ModelSnapshot":
        """model's state, cloned to the host (a copy even on a CPU model,
        where .cpu() would alias).

        Inputs: model. Output: ModelSnapshot. Side effects: device-to-host
            copies. Exceptions: none.

        Example:
            >>> saved = ModelSnapshot.taken(model)
        """
        state = {
            name: tensor.detach().to("cpu", copy=True)
            for name, tensor in model.state_dict().items()
        }
        flags = tuple(p.requires_grad for p in model.parameters())
        return cls(state, flags, model.training)

    def restore(self, model: ChunkedCardModel) -> None:
        """Load the state dict back in place and put the flags and mode
        back.

        Inputs: model (the one taken). Output: none.
        Side effects: overwrites model's parameters and buffers in place.
        Exceptions: none.

        Example:
            >>> saved.restore(model)
        """
        model.load_state_dict(self.state)
        for parameter, flag in zip(model.parameters(), self.requires_grad):
            parameter.requires_grad_(flag)
        model.train(self.training)


def rng_devices(device: torch.device) -> list[torch.device]:
    """The devices fork_rng saves: device when it is CUDA, none else.

    Inputs: device. Output: list. Side effects: none. Exceptions: none.

    Example:
        >>> rng_devices(torch.device("cpu"))
        []
    """
    return [device] if device.type == "cuda" else []


def _mib(count: int) -> int:
    """count bytes in whole MiB, rounded up.

    Private helper - consumers are require_fits and require_within_device.
    Inputs: count. Output: int. Side effects: none. Exceptions: none.
    """
    return -(-count // _MIB)
