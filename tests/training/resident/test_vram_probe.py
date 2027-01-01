"""Tests for the VRAM probe: the full-shape step, the run left as it
was, the measured reading (on a GPU) and the refusal."""

from pathlib import Path
from typing import NamedTuple

import pytest
import torch

from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.resident import vram_probe
from src.training.resident.dojo_planning import PlanningParts
from src.training.resident.vram_probe import (
    DeviceMemoryOverrun,
    VramProbeError,
    VramProbeReading,
    full_device_step,
    measured_vram,
    probe_step,
    require_fits,
    require_within_device,
)
from src.utils.step_planning.step_limits import StepLimits
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.resident_fakes import (
    FakeDojo,
    chunked_model,
    planning_of,
    run_tables,
    typed,
)

_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
_MIB = 2**20


class _Run(NamedTuple):
    model: ChunkedCardModel
    planning: PlanningParts


def _run(root: Path, device: torch.device = CPU) -> _Run:
    tables = run_tables(root, device)
    model = chunked_model(tables)
    dojos = {"a": FakeDojo("a", model.output_dim, device=device)}
    return _Run(model, planning_of(root, tables, typed(dojos), 6))


def _state_of(model: ChunkedCardModel) -> dict[str, torch.Tensor]:
    return {name: t.detach().clone() for name, t in model.state_dict().items()}


def _reading(**changes: int) -> VramProbeReading:
    fields = {
        "allocated_before": 100 * _MIB,
        "peak_allocated": 900 * _MIB,
        "peak_reserved": 1000 * _MIB,
        "room_bytes": 2000 * _MIB,
        "margin_bytes": 500 * _MIB,
        "available": 4000 * _MIB,
        "device_total": 4096 * _MIB,
    }
    fields.update(changes)
    return VramProbeReading(**fields)


class TestFullDeviceStep:
    def test_every_card_and_slot_is_real(self) -> None:
        step = full_device_step(StepLimits(2, 5), 1, CPU)

        assert step.card_offsets.tolist() == [0, 2, 5]
        assert step.weights.tolist() == [1.0] * 5
        assert step.chunk_ids.tolist() == [0] * 5
        assert bool(step.vector_selections.all())
        assert step.group_ids.tolist() == [0, 1]
        assert step.copies.tolist() == [1.0, 1.0]

    def test_the_slots_spread_evenly_over_many_cards(self) -> None:
        offsets = full_device_step(StepLimits(4, 10), 0, CPU).card_offsets

        assert offsets.tolist() == [0, 2, 5, 7, 10]


class TestProbeStep:
    def test_the_model_is_as_before(self, tmp_path: Path) -> None:
        run = _run(tmp_path)
        before = _state_of(run.model)

        probe_step(run.model, run.planning)

        after = run.model.state_dict()
        assert all(torch.equal(before[name], after[name]) for name in before)
        assert all(p.grad is None for p in run.model.parameters())

    def test_the_step_would_train_without_the_restore(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The probe takes real optimizer steps: its restore is what keeps
        # the weights, not steps that changed nothing
        run = _run(tmp_path)
        before = _state_of(run.model)
        monkeypatch.setattr(vram_probe.ModelSnapshot, "restore", lambda *args: None)

        probe_step(run.model, run.planning)

        after = run.model.state_dict()
        assert not all(torch.equal(before[name], after[name]) for name in before)

    def test_mode_flags_and_rng_are_put_back(self, tmp_path: Path) -> None:
        run = _run(tmp_path)
        run.model.eval()
        first = next(run.model.parameters())
        first.requires_grad_(False)
        flags = [p.requires_grad for p in run.model.parameters()]
        rng = torch.get_rng_state()

        probe_step(run.model, run.planning)

        assert not run.model.training
        assert [p.requires_grad for p in run.model.parameters()] == flags
        assert torch.equal(torch.get_rng_state(), rng)

    def test_a_raising_step_still_restores(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = _run(tmp_path)
        run.model.eval()

        def broken(*args: object) -> None:
            raise RuntimeError("boom")

        before = _state_of(run.model)
        flags = [p.requires_grad for p in run.model.parameters()]
        monkeypatch.setattr(run.planning.assembler, "assembled", broken)
        with pytest.raises(RuntimeError, match="boom"):
            probe_step(run.model, run.planning)

        assert not run.model.training
        assert [p.requires_grad for p in run.model.parameters()] == flags
        assert all(p.grad is None for p in run.model.parameters())
        after = run.model.state_dict()
        assert all(torch.equal(before[name], after[name]) for name in before)

    def test_a_held_gradient_is_refused(self, tmp_path: Path) -> None:
        run = _run(tmp_path)
        first = next(run.model.parameters())
        first.grad = torch.zeros_like(first)

        with pytest.raises(ValueError, match="every gradient None"):
            probe_step(run.model, run.planning)


class TestReading:
    def test_worst_adds_the_room_and_margin_to_the_reserved_peak(self) -> None:
        reading = _reading()

        assert reading.worst_bytes == 3500 * _MIB
        assert reading.fits

    def test_a_worst_past_the_device_does_not_fit(self) -> None:
        assert not _reading(available=3499 * _MIB).fits
        assert _reading(available=3500 * _MIB).fits

    def test_the_record_holds_every_field_and_the_verdict(self) -> None:
        record = _reading().as_record()

        assert record["peak_reserved"] == 1000 * _MIB
        assert record["worst_bytes"] == 3500 * _MIB
        assert record["fits"] is True

    def test_require_fits_refuses_naming_what_to_lower(self) -> None:
        with pytest.raises(VramProbeError, match="lower run.slot_budget"):
            require_fits(_reading(available=1000 * _MIB))

    def test_a_refusal_is_a_value_error(self) -> None:
        with pytest.raises(ValueError, match="3500 MiB"):
            require_fits(_reading(available=1000 * _MIB))

    def test_require_fits_passes_a_fitting_run(self) -> None:
        require_fits(_reading())


def test_measuring_needs_a_cuda_device(tmp_path: Path) -> None:
    run = _run(tmp_path)

    with pytest.raises(ValueError, match="CUDA"):
        measured_vram(run.model, run.planning, 0, 0)


@_GPU
class TestMeasuredVram:
    def test_the_peak_covers_the_step(self, tmp_path: Path) -> None:
        run = _run(tmp_path, torch.device("cuda"))
        before = _state_of(run.model)

        reading = measured_vram(run.model, run.planning, 7, 11)

        assert reading.peak_allocated > reading.allocated_before > 0
        assert reading.peak_reserved >= reading.peak_allocated
        assert (reading.room_bytes, reading.margin_bytes) == (7, 11)
        assert 0 < reading.available <= reading.device_total
        assert reading.fits
        after = run.model.state_dict()
        assert all(torch.equal(before[name], after[name]) for name in before)

    def test_the_peak_holds_the_optimizer_state_beside_a_step(
        self, tmp_path: Path
    ) -> None:
        # The second step's backward runs with AdamW's two states per
        # parameter resident, besides the parameters' gradients
        run = _run(tmp_path, torch.device("cuda"))
        parameter_bytes = sum(
            p.numel() * p.element_size() for p in run.model.parameters()
        )

        reading = measured_vram(run.model, run.planning, 0, 0)

        assert reading.peak_allocated >= reading.allocated_before + 3 * parameter_bytes

    def test_the_device_rng_is_put_back(self, tmp_path: Path) -> None:
        device = torch.device("cuda")
        run = _run(tmp_path, device)
        rng = torch.cuda.get_rng_state(device)

        measured_vram(run.model, run.planning, 0, 0)

        assert torch.equal(torch.cuda.get_rng_state(device), rng)

    def test_a_negative_room_is_refused(self, tmp_path: Path) -> None:
        run = _run(tmp_path, torch.device("cuda"))

        with pytest.raises(ValueError, match=">= 0"):
            measured_vram(run.model, run.planning, -1, 0)


class TestRequireWithinDevice:
    """The trainer's check (the allocator's peak against the device's
    memory), with both readings stubbed so it runs anywhere."""

    def _stubbed(
        self, monkeypatch: pytest.MonkeyPatch, reserved: int, total: int
    ) -> None:
        monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: reserved)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, total))

    def test_a_peak_within_the_device_passes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._stubbed(monkeypatch, 16 * _MIB, 16 * _MIB)

        require_within_device(torch.device("cuda"), "[p] round 0")

    def test_a_peak_past_the_device_stops_the_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._stubbed(monkeypatch, 16 * _MIB + 1, 16 * _MIB)

        with pytest.raises(
            DeviceMemoryOverrun, match=r"\[p\] round 0: .* 17 MiB .* 16 MiB"
        ):
            require_within_device(torch.device("cuda"), "[p] round 0")

    @_GPU
    def test_a_real_device_is_within_itself(self) -> None:
        require_within_device(torch.device("cuda"), "[p] round 0")
