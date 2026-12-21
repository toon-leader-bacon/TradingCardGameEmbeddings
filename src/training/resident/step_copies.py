"""How a training step's bay reaches the device, and how the bay and the
device set learn the copy is over (Strategy; plans/step_planner.md,
"From a ready plan to the device").

Per step the training thread calls copied(bay), runs the step on the
returned device set, then finished(copied) after the step's last kernel
(also when the step raised). The returned CopiedStep's landed event
tells the runway when the bay may be refilled (Runway.release).

- InlineStepCopies (a CPU run, or any synchronous use): one device set,
  copied on the compute stream with a blocking copy. Stream order keeps
  the next copy behind every kernel reading the set, and the copy is
  over when copied returns (COPY_DONE).
- SideStepCopies (a GPU run): SIDE_COPY_SETS device sets used in turn
  (ping-pong). Each copy runs on a side stream, non-blocking from the
  pinned bay: the side stream first waits (on the GPU) for the set's
  released event, recorded by finished two steps before; it records a
  landed event, which the compute stream waits for (on the GPU) before
  the step's first kernel. So step n's copy overlaps step n - 1's
  kernels, the host never waits, and a set is never overwritten while a
  step still reads it.

The device sets live for the run (allocated once, never freed while a
copy may touch them), so no record_stream is needed.
"""

from dataclasses import dataclass
from typing import Protocol

import torch

from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits

# Device sets SideStepCopies uses in turn: a copy waits only for the step
# two before it, so it overlaps the step before
SIDE_COPY_SETS = 2


class CopyEvent(Protocol):
    """Whether a bay's copy to the device is over (safe from any
    thread)."""

    def done(self) -> bool:
        """The copy is over (non-blocking). Inputs: none. Output: bool.
        Side effects: none. Exceptions: RuntimeError on a device error."""
        ...

    def wait(self) -> None:
        """Block the calling thread until the copy is over. Inputs: none.
        Output: none. Side effects: waits.
        Exceptions: RuntimeError on a device error."""
        ...


class _CopyDone:
    """A copy already over (a synchronous copy, or none made)."""

    def done(self) -> bool:
        """See CopyEvent: always."""
        return True

    def wait(self) -> None:
        """See CopyEvent: returns at once."""


# The event of every copy that is over when copied returns
COPY_DONE: CopyEvent = _CopyDone()


class _StreamCopyEvent:
    """A copy on a side stream, over once its recorded event is."""

    def __init__(self, event: torch.cuda.Event) -> None:
        """Inputs: event (recorded after the copy). Output: none.
        Side effects: none. Exceptions: none."""
        self._event = event

    def done(self) -> bool:
        """See CopyEvent: the event's query."""
        return bool(self._event.query())

    def wait(self) -> None:
        """See CopyEvent: the event's synchronize (releases the GIL)."""
        self._event.synchronize()


@dataclass(frozen=True, eq=False)
class CopiedStep:
    """A bay copied (or being copied) to the device: step (the device
    set; read it only on the compute stream, until finished), landed
    (when the bay may be refilled)."""

    step: DeviceStep
    landed: CopyEvent


class StepCopies(Protocol):
    """Strategy: how a training step's bay reaches the device."""

    def copied(self, bay: StepBuffers) -> CopiedStep:
        """bay's arrays into the next device set; the compute stream's
        next kernels see them.

        Inputs: bay (filled; unwritten until the returned landed event is
            done).
        Output: CopiedStep. Side effects: host-to-device copies; stream
            waits and events.
        Exceptions: ValueError for a bay of other shapes, an unpinned bay
            where the copy is non-blocking, or a set whose last copy was
            not finished; any failure re-raised only once no copy from bay
            can still be running.

        Example:
            >>> copied = copies.copied(taken.planned.step)
        """
        ...

    def finished(self, copied: CopiedStep) -> None:
        """The step reading copied's set has queued its last kernel: the
        set may be copied into again after it.

        Inputs: copied (this object's, the latest of its set).
        Output: none. Side effects: records the set's released event.
        Exceptions: ValueError for a CopiedStep of another set or object.

        Example:
            >>> copies.finished(copied)
        """
        ...


class InlineStepCopies:
    """Satisfies StepCopies with one set, copied synchronously on the
    compute stream."""

    def __init__(
        self, limits: StepLimits, vector_mods: int, device: torch.device
    ) -> None:
        """Inputs: limits, vector_mods, device (the run's).
        Output: none. Side effects: allocates one DeviceStep.
        Exceptions: as DeviceStep.allocate.

        Example:
            >>> copies = InlineStepCopies(parts.limits, parts.vector_mods, device)
        """
        self._set = DeviceStep.allocate(limits, vector_mods, device)

    def copied(self, bay: StepBuffers) -> CopiedStep:
        """See StepCopies: a blocking copy; COPY_DONE.

        Example:
            >>> copies.copied(bay).landed.done()
            True
        """
        self._set.copy_from(bay, non_blocking=False)
        return CopiedStep(self._set, COPY_DONE)

    def finished(self, copied: CopiedStep) -> None:
        """See StepCopies: nothing to record (stream order suffices).

        Example:
            >>> copies.finished(copied)
        """
        if copied.step is not self._set:
            raise ValueError("a copied step of another StepCopies is finished")


class SideStepCopies:
    """Satisfies StepCopies with SIDE_COPY_SETS sets copied on a side
    stream."""

    def __init__(
        self, limits: StepLimits, vector_mods: int, device: torch.device
    ) -> None:
        """Inputs: limits, vector_mods, device (a CUDA device).
        Output: none. Side effects: allocates the DeviceSteps; creates the
            side stream and one released event per set.
        Exceptions: ValueError for a device that is not CUDA; as
            DeviceStep.allocate.

        Example:
            >>> copies = SideStepCopies(parts.limits, parts.vector_mods, device)
        """
        if device.type != "cuda":
            raise ValueError(f"side step copies need a CUDA device, got {device}")
        self._device = device
        self._sets = tuple(
            DeviceStep.allocate(limits, vector_mods, device)
            for _ in range(SIDE_COPY_SETS)
        )
        self._stream = torch.cuda.Stream(device)
        # Never recorded until finished: waiting on one is a no-op
        self._released = tuple(torch.cuda.Event() for _ in range(SIDE_COPY_SETS))
        self._next_index = 0
        self._unfinished: set[int] = set()

    def copied(self, bay: StepBuffers) -> CopiedStep:
        """See StepCopies: into the set after the last one, behind its
        released event.

        Example:
            >>> copied = copies.copied(pinned_bay)
        """
        # Validate inputs: a pinned bay, a set finished since its last copy
        index = self._next_index
        _require_pinned(bay)
        self._require_finished(index)

        # On the side stream: wait for the set's last step, copy, record;
        # the compute stream reads the set only after the copy
        landed = self._landed_copy(self._sets[index], self._released[index], bay)
        self._next_index = (index + 1) % SIDE_COPY_SETS
        self._unfinished.add(index)
        return CopiedStep(self._sets[index], _StreamCopyEvent(landed))

    def finished(self, copied: CopiedStep) -> None:
        """See StepCopies: the set's released event, recorded on the
        compute stream.

        Example:
            >>> copies.finished(copied)
        """
        index = next(
            (i for i, held in enumerate(self._sets) if held is copied.step), None
        )
        if index is None:
            raise ValueError("a copied step of another StepCopies is finished")
        self._released[index].record(torch.cuda.current_stream(self._device))
        self._unfinished.discard(index)

    def _require_finished(self, index: int) -> None:
        """Refuse a set whose last copy was not finished (its released
        event would be stale).

        Private helper - single consumer is copied. Inputs: index.
        Output: none. Side effects: none. Exceptions: ValueError.
        """
        if index in self._unfinished:
            raise ValueError(
                f"device step set {index} is copied into before its last step "
                "was finished"
            )

    def _landed_copy(
        self, target: DeviceStep, released: torch.cuda.Event, bay: StepBuffers
    ) -> torch.cuda.Event:
        """On the side stream: wait for released, copy bay into target
        non-blocking, record the landed event; then the compute stream
        waits for it. On any failure in between, the side stream is
        synchronized before re-raising, so no copy from bay is still
        running when the runway frees it.

        Private helper - single consumer is copied.
        Inputs: target, released (target's), bay (pinned).
        Output: the landed event. Side effects: stream waits, copies,
            events; may synchronize the side stream.
        Exceptions: the failure's, re-raised.
        """
        try:
            with torch.cuda.stream(self._stream):
                self._stream.wait_event(released)
                target.copy_from(bay, non_blocking=True)
                result = torch.cuda.Event()
                result.record(self._stream)
            torch.cuda.current_stream(self._device).wait_event(result)
            return result
        except BaseException:
            # No copy from bay may outlive the failure: the runway frees it
            self._stream.synchronize()
            raise


def _require_pinned(bay: StepBuffers) -> None:
    """Refuse a bay with any pageable field a DeviceStep copies (a
    non-blocking copy from it would be staged, silently losing the
    overlap); an empty field is exempt. A host-side check: no device read.

    Private helper - single consumer is SideStepCopies.copied.
    Inputs: bay. Output: none. Side effects: none. Exceptions: ValueError.
    """
    held = (
        bay.chunk_ids,
        bay.weights,
        bay.vector_selections,
        bay.group_ids,
        bay.copies,
    )
    # An empty field (no vector mods) copies nothing and is never pinned
    if not all(array.numel() == 0 or array.is_pinned() for array in held):
        raise ValueError("a non-blocking step copy needs a pinned bay")


def step_copies_for(
    limits: StepLimits, vector_mods: int, device: torch.device
) -> StepCopies:
    """The run's step copies: SideStepCopies on a CUDA device, else
    InlineStepCopies; the runway's bays are pinned exactly when
    SideStepCopies is chosen (bays_pinned_for).

    Inputs: limits, vector_mods, device (the run's).
    Output: StepCopies. Side effects: allocates its device sets.
    Exceptions: as the chosen class.

    Example:
        >>> copies = step_copies_for(parts.limits, parts.vector_mods, device)
    """
    if bays_pinned_for(device):
        return SideStepCopies(limits, vector_mods, device)
    return InlineStepCopies(limits, vector_mods, device)


def bays_pinned_for(device: torch.device) -> bool:
    """Whether the runway's bays are pinned for device: exactly when
    step_copies_for copies them non-blocking (a CUDA device).

    Inputs: device. Output: bool. Side effects: none. Exceptions: none.

    Example:
        >>> bays_pinned_for(torch.device("cpu"))
        False
    """
    return device.type == "cuda"
