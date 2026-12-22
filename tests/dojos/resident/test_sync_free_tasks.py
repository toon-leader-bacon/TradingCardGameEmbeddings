"""Step-path conventions for every dojo kind: a task staged through a
PinnedTaskStager, its loss and its backward never wait for the GPU
(plans/step_planner.md, "Profiled (2026-12-22)"), and the metric card
reduction's slice equals the mask it replaced.

The no-sync cases time device_task, task_loss and backward, not a whole
PlannedRunner.loss_of: the runner's other work (the bay's assembly and
the encoder) is the same for every kind, measured sync-free with pinned
tasks in the 2026-12-21 step path profile and run under sync debug in
tests/training/resident/test_resident_step.py. The timed draft keeps a
different example count than the warm one, so a per-shape cache filled
on the step path is timed too."""

import dataclasses
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.dojos.resident.metric.metric_drafting import _require_rows_are_units
from src.dojos.resident.metric.metric_reductions import CardReduction
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.resident_dojo_parsing import parse_dojo_specs
from src.training.resident.dojo_catalog import RESIDENT_DOJO_KINDS
from src.utils.task_staging import PinnedTaskStager, task_slot_bytes
from tests.dojos.resident.contrastive.contrastive_fakes import (
    EMBEDDING_DIM,
    build_context,
    contrastive_draft,
    contrastive_step,
    drafter_of,
)
from tests.dojos.resident.contrastive.teacher_fakes import (
    FakeTeacherShelf,
    teacher_of,
    views_of,
)
from tests.dojos.resident.metric.metric_dojo_fakes import (
    DRAFTED_LIMITS,
    MetricFixture,
    card_dojo,
    drafted,
    embeddings,
    metric_draft,
)
from tests.utils.gpu_sleep import SLEEP_MS, GpuSleep

CUDA = torch.device("cuda")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
_MAX_CARDS = 32
_FULL_BAY = 64

# One entry per contrastive kind and style over the fake MTG decks
_CONTRASTIVE_KINDS = [
    {"kind": "decks.single_card", "per_group": 2},
    {"kind": "self_pairs.single_card", "variants": "jitter"},
    {"kind": "decks.missing_card", "per_group": 3},
    {"kind": "decks.odd_one_out", "per_group": 3},
    {"kind": "decks.cross_slice", "per_group": 4},
    {"kind": "decks.slice_match", "per_group": 4},
    {"kind": "decks.card_in_contexts", "per_group": 3},
    {"kind": "teacher_neighbours.single_card", "teacher": "ppmi", "loss": "kl"},
    {"kind": "misfits.single_card", "variants": "jitter"},
]


def _contrastive_dojo(
    tmp_path: Path, entry: dict[str, Any], device: torch.device
) -> Any:
    """entry's dojo on MTG, built in a context on device with a teacher
    named ppmi and MTG rows 3 and 9 covered (for the misfits)."""
    fields = {"name": "d", "game": "mtg", "temperature": 0.1, **entry}
    (spec,) = parse_dojo_specs([ConfigSection(fields, "dojos[0]")], RESIDENT_DOJO_KINDS)
    context = build_context(tmp_path, device)
    covered = np.zeros(13, dtype=bool)
    covered[[3, 9]] = True
    context = dataclasses.replace(
        context,
        teachers=FakeTeacherShelf(
            {"ppmi": views_of(teacher_of(context.card_snapshots[GameId.MTG]))}
        ),
        covered_rows={GameId.MTG: {split: covered for split in Split}},
    )
    return spec.built(context)


def _waits_for_the_gpu(dojo: Any, warm_draft: Any, draft: Any, rows: int) -> bool:
    """Whether draft's staged task, its loss and backward, queued behind a
    GPU sleep, take the host more than half the sleep's measured length
    (warm_draft first, untimed: first pinned use and kernel loads)."""
    stager = PinnedTaskStager(CUDA, task_slot_bytes(rows), 3)
    for warm, step_draft in ((True, warm_draft), (False, draft)):
        inputs = torch.randn(rows, EMBEDDING_DIM, device=CUDA, requires_grad=True)
        torch.cuda.synchronize()
        sleep = None if warm else GpuSleep(SLEEP_MS)
        started = time.perf_counter()
        with stager.step() as copier:
            task = dojo.device_task(step_draft, copier)
        dojo.task_loss(inputs, task).value.backward()
        host_ms = (time.perf_counter() - started) * 1e3
        torch.cuda.synchronize()
    assert sleep is not None and sleep.measured_ms() > 10
    return host_ms > sleep.measured_ms() / 2


@needs_gpu
class TestSyncFreeTasks:
    @pytest.mark.parametrize("entry", _CONTRASTIVE_KINDS, ids=lambda e: e["kind"])
    def test_a_contrastive_task_never_waits(
        self, tmp_path: Path, entry: dict[str, Any]
    ) -> None:
        dojo = _contrastive_dojo(tmp_path, entry, CUDA)
        dojo.move_to(StageTier.DEVICE, frozenset(DojoPart))
        _, warm = contrastive_draft(dojo, Split.TRAIN, 2, _MAX_CARDS)
        _, draft = contrastive_draft(dojo, Split.TRAIN, 3, _MAX_CARDS, seed=1)
        assert not _waits_for_the_gpu(dojo, warm, draft, _MAX_CARDS)

    def test_a_metric_task_never_waits(self, tmp_path: Path) -> None:
        dojo = card_dojo(MetricFixture(tmp_path, CUDA))
        dojo.move_to(StageTier.DEVICE, frozenset(DojoPart))
        _, warm = metric_draft(dojo, Split.TRAIN, 4)
        _, draft = metric_draft(dojo, Split.TRAIN, 5, seed=1)
        rows = DRAFTED_LIMITS.max_cards
        assert not _waits_for_the_gpu(dojo, warm, draft, rows)


class TestCardReduction:
    def test_a_singleton_draft_with_a_gap_is_refused(self) -> None:
        _require_rows_are_units(np.array([0, 1, -1, -1]), 2)
        with pytest.raises(ValueError, match="unit r on bay row r"):
            _require_rows_are_units(np.array([0, 2, -1, -1]), 2)

    def test_the_slice_equals_the_mask(self, tmp_path: Path) -> None:
        step = drafted(card_dojo(MetricFixture(tmp_path)), Split.TRAIN, 4)
        rows = embeddings(DRAFTED_LIMITS.max_cards)
        assert int((step.task.units >= 0).sum()) < DRAFTED_LIMITS.max_cards  # padding
        reduced = CardReduction(EMBEDDING_DIM)(rows, step.task)
        assert torch.equal(reduced, rows[step.task.units >= 0])


class TestSlotSizing:
    @pytest.mark.parametrize("entry", _CONTRASTIVE_KINDS, ids=lambda e: e["kind"])
    def test_a_full_bay_task_fits_a_slot(
        self, tmp_path: Path, entry: dict[str, Any]
    ) -> None:
        dojo = _contrastive_dojo(tmp_path, entry, torch.device("cpu"))
        # As many examples as fill a bay of _FULL_BAY cards
        examples = _FULL_BAY // drafter_of(dojo).max_rows_per_example
        order = contrastive_step(dojo, Split.TRAIN, examples, _FULL_BAY).draft.order
        used = sum(
            _nbytes(part) for part in (order.rows, order.weights, order.intruders)
        )
        assert used <= task_slot_bytes(_FULL_BAY)

    def test_a_full_bay_metric_task_fits_a_slot(self, tmp_path: Path) -> None:
        step = drafted(card_dojo(MetricFixture(tmp_path)), Split.TRAIN, 4)
        draft = step.draft
        parts = [draft.units, draft.unit_examples, draft.unit_roles, draft.example_ids]
        used = sum(part.astype("int64").nbytes + 64 for part in parts)
        assert used <= task_slot_bytes(DRAFTED_LIMITS.max_cards)


def _nbytes(part: Any) -> int:
    """A staged part's bytes, alignment padding included (0 for None)."""
    if part is None:
        return 0
    if hasattr(part, "places"):
        return part.places.nbytes + part.valid.astype("float32").nbytes + 128
    return int(part.nbytes) + 64
