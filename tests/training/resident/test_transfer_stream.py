"""Tests for the transfer streams: InlineStream's host-clock batches
(recorded also when the body raises, drained once), the device choice,
and SideStream's event timings and joins on a GPU."""

import pytest
import torch

from src.training.resident.transfer_stream import (
    InlineStream,
    SideStream,
    TransferKind,
    transfer_stream_for,
)

ON_GPU = torch.cuda.is_available()


class TestInlineStream:
    def test_each_batch_is_recorded_then_drained(self) -> None:
        stream = InlineStream()
        with stream.copying(TransferKind.BOUNDARY, 64):
            pass
        with stream.copying(TransferKind.AHEAD, 8):
            pass

        timings = stream.timings()

        assert [(t.kind, t.planned_bytes) for t in timings] == [
            (TransferKind.BOUNDARY, 64),
            (TransferKind.AHEAD, 8),
        ]
        assert all(t.seconds >= 0 and t.stall_seconds == 0 for t in timings)
        assert stream.timings() == []

    def test_a_raising_batch_is_still_recorded(self) -> None:
        stream = InlineStream()
        with pytest.raises(RuntimeError, match="boom"):
            with stream.copying(TransferKind.BOUNDARY, 1):
                raise RuntimeError("boom")
        assert [t.kind for t in stream.timings()] == [TransferKind.BOUNDARY]


class TestTransferStreamFor:
    def test_the_cpu_copies_inline(self) -> None:
        assert isinstance(transfer_stream_for(torch.device("cpu")), InlineStream)

    def test_a_side_stream_needs_a_cuda_device(self) -> None:
        with pytest.raises(ValueError, match="needs a CUDA device"):
            SideStream(torch.device("cpu"))


@pytest.mark.skipif(not ON_GPU, reason="needs a CUDA (HIP) device")
class TestSideStream:
    def test_a_boundary_copy_lands_before_compute_reads_it(self) -> None:
        device = torch.device("cuda")
        stream = transfer_stream_for(device)
        host = torch.arange(1 << 20, dtype=torch.float32).pin_memory()

        with stream.copying(TransferKind.BOUNDARY, host.nbytes):
            copied = host.to(device, non_blocking=True)

        # The compute stream joined: its read sees the whole copy
        assert torch.equal(copied.cpu(), host)
        (timing,) = stream.timings()
        assert timing.kind is TransferKind.BOUNDARY
        assert timing.seconds >= 0 and timing.stall_seconds >= 0

    def test_compute_waits_for_a_slow_boundary(self) -> None:
        stream = transfer_stream_for(torch.device("cuda"))
        with stream.copying(TransferKind.BOUNDARY, 0):
            torch.cuda._sleep(50_000_000)
        (timing,) = stream.timings()
        assert timing.stall_seconds > 0

    def test_a_raising_boundary_still_joins(self) -> None:
        stream = transfer_stream_for(torch.device("cuda"))
        with pytest.raises(RuntimeError, match="boom"):
            with stream.copying(TransferKind.BOUNDARY, 0):
                torch.cuda._sleep(50_000_000)
                raise RuntimeError("boom")
        (timing,) = stream.timings()
        assert timing.stall_seconds > 0

    def test_an_ahead_batch_has_no_stall(self) -> None:
        stream = transfer_stream_for(torch.device("cuda"))
        with stream.copying(TransferKind.AHEAD, 4):
            torch.ones(1).to("cuda", non_blocking=True)
        (timing,) = stream.timings()
        assert timing.kind is TransferKind.AHEAD and timing.stall_seconds == 0
