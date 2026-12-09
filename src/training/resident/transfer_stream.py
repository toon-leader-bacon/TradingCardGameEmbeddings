"""Where the StageManager's host-to-device copies run, and how long each
batch of them took (Strategy).

On a GPU, copies run on a side stream so the next window can be staged
while the current one trains (SideStream). Two rules keep that safe
without record_stream:
- A batch's side stream first waits for the compute stream's queued
  work, so a block a dropped table frees (allocated on the side stream)
  is never reused before the compute stream is done reading it.
- A BOUNDARY batch, the only kind that reads device memory (benching
  copies device tables and head optimizer state, owned by the compute
  stream, to the host), makes the compute stream wait for it on exit,
  even when a move raises, before any further compute work is queued:
  so the compute stream cannot reuse a freed block the side stream is
  still reading. An AHEAD batch only copies host to device and never
  benches; the next BOUNDARY's wait covers it (the side stream runs in
  order).
Each batch is timed with stream events, and a boundary's stall (how long
the compute stream waited for it) with compute-stream events, read only
when the timings are drained (a synchronization the caller places where
one already happens, such as round end). On the CPU, copies run inline
(InlineStream), timed by the host clock, with no stall.
"""

import time
from contextlib import AbstractContextManager, contextmanager
from enum import StrEnum
from typing import Iterator, NamedTuple, Protocol

import torch


class TransferKind(StrEnum):
    """BOUNDARY: entering a window (benches and loads; the compute stream
    waits for it). AHEAD: staging the expected next window (loads only;
    not waited for until the next boundary)."""

    BOUNDARY = "boundary"
    AHEAD = "ahead"


class TransferTiming(NamedTuple):
    """One batch of copies: kind, planned_bytes (the units it loads, from
    shapes; benched units' copies back to the host are not counted),
    seconds (on its stream), stall_seconds (how long the compute stream
    waited for it: a boundary's, on a GPU; 0 otherwise)."""

    kind: TransferKind
    planned_bytes: int
    seconds: float
    stall_seconds: float


class TransferStream(Protocol):
    """Strategy: where copies run and how they are timed."""

    def copying(
        self, kind: TransferKind, planned_bytes: int
    ) -> AbstractContextManager[None]:
        """A context in which every copy runs on this stream, timed as one
        batch of kind; a BOUNDARY batch makes the compute stream wait for
        it on exit (also when the body raises).

        Inputs: kind, planned_bytes (>= 0, recorded with the timing).
        Output: context manager.
        Side effects: on entry, the stream waits for the compute stream's
            queued work; on exit, the batch is recorded (also when the
            body raised: its copies so far were made), a BOUNDARY joined.
        Exceptions: none of its own; the body's propagate.

        Example:
            >>> with stream.copying(TransferKind.BOUNDARY, 2**20):
            ...     dojo.move_to(StageTier.DEVICE, parts)
        """
        ...

    def timings(self) -> list[TransferTiming]:
        """The batches recorded since the last call, oldest first; reading
        them waits for their copies to finish.

        Inputs: none. Output: list of TransferTiming.
        Side effects: drains the recorded batches; may synchronize.
        Exceptions: none.

        Example:
            >>> stream.timings()[0].kind
            <TransferKind.BOUNDARY: 'boundary'>
        """
        ...


class InlineStream:
    """Copies on the current stream of a CPU run, timed by the host
    clock (no stall: nothing runs beside them)."""

    def __init__(self) -> None:
        """Inputs: none. Output: none (constructor). Side effects: none.
        Exceptions: none."""
        self._recorded: list[TransferTiming] = []

    @contextmanager
    def copying(self, kind: TransferKind, planned_bytes: int) -> Iterator[None]:
        """See TransferStream: the host clock around the batch.

        Example:
            >>> with InlineStream().copying(TransferKind.AHEAD, 0):
            ...     pass
        """
        started = time.perf_counter()
        try:
            yield
        finally:
            seconds = time.perf_counter() - started
            self._recorded.append(TransferTiming(kind, planned_bytes, seconds, 0.0))

    def timings(self) -> list[TransferTiming]:
        """See TransferStream.

        Example:
            >>> InlineStream().timings()
            []
        """
        result, self._recorded = self._recorded, []
        return result


class _PendingBatch(NamedTuple):
    """A batch recorded on the GPU, its events not yet read (stall events
    None for an AHEAD batch)."""

    kind: TransferKind
    planned_bytes: int
    copy_events: tuple[torch.cuda.Event, torch.cuda.Event]
    stall_events: tuple[torch.cuda.Event, torch.cuda.Event] | None


class SideStream:
    """Copies on a side CUDA (HIP) stream of device, timed with events."""

    def __init__(self, device: torch.device) -> None:
        """Inputs: device (a CUDA device).
        Output: none (constructor). Side effects: creates the stream.
        Exceptions: ValueError if device is not a CUDA device.

        Example:
            >>> SideStream(torch.device("cuda"))
        """
        if device.type != "cuda":
            raise ValueError(f"a side stream needs a CUDA device, got {device}")
        self._device = device
        self._side = torch.cuda.Stream(device=device)
        self._pending: list[_PendingBatch] = []

    @contextmanager
    def copying(self, kind: TransferKind, planned_bytes: int) -> Iterator[None]:
        """See TransferStream: the side stream waits for the compute
        stream, then runs the batch between two timing events; a
        BOUNDARY's compute-stream wait is timed too.

        Example:
            >>> with side.copying(TransferKind.BOUNDARY, 2**20):
            ...     dojo.move_to(StageTier.DEVICE, parts)
        """
        compute = torch.cuda.current_stream(self._device)
        copy_events = _timing_events()
        self._side.wait_stream(compute)
        try:
            with torch.cuda.stream(self._side):
                copy_events[0].record(self._side)
                try:
                    yield
                finally:
                    copy_events[1].record(self._side)
        finally:
            stall_events = None
            if kind is TransferKind.BOUNDARY:
                stall_events = self._join_timed(compute)
            self._pending.append(
                _PendingBatch(kind, planned_bytes, copy_events, stall_events)
            )

    def timings(self) -> list[TransferTiming]:
        """See TransferStream: each batch's events synchronized, their
        elapsed times read.

        Example:
            >>> side.timings()[0].seconds > 0
            True
        """
        result = [_timing_of(batch) for batch in self._pending]
        self._pending = []
        return result

    def _join_timed(
        self, compute: torch.cuda.Stream
    ) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        """Make compute wait for the side stream, between two compute-stream
        events (their gap: the stall).

        Private helper - single caller is copying.
        Inputs: compute (the current stream). Output: the stall's events.
        Side effects: records events; a stream wait. Exceptions: none.
        """
        result = _timing_events()
        result[0].record(compute)
        compute.wait_stream(self._side)
        result[1].record(compute)
        return result


def transfer_stream_for(device: torch.device) -> TransferStream:
    """The run's transfer stream: SideStream on a CUDA device, InlineStream
    otherwise.

    Inputs: device. Output: TransferStream. Side effects: may create a
    stream. Exceptions: none.

    Example:
        >>> isinstance(transfer_stream_for(torch.device("cpu")), InlineStream)
        True
    """
    if device.type == "cuda":
        return SideStream(device)
    return InlineStream()


def _timing_events() -> tuple[torch.cuda.Event, torch.cuda.Event]:
    """A start and end event that record timing.

    Private helper - consumers are SideStream.copying and _join_timed.
    Inputs: none. Output: two events. Side effects: none.
    Exceptions: none.
    """
    return (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )


def _timing_of(batch: _PendingBatch) -> TransferTiming:
    """batch's timing: its events waited for, their elapsed times read
    (milliseconds to seconds).

    Private helper - single caller is SideStream.timings.
    Inputs: batch. Output: TransferTiming. Side effects: synchronizes the
    batch's end events. Exceptions: none.
    """
    start, end = batch.copy_events
    end.synchronize()
    seconds = start.elapsed_time(end) / 1000
    stall = 0.0
    if batch.stall_events is not None:
        stall_start, stall_end = batch.stall_events
        stall_end.synchronize()
        stall = stall_start.elapsed_time(stall_end) / 1000
    return TransferTiming(batch.kind, batch.planned_bytes, seconds, stall)
