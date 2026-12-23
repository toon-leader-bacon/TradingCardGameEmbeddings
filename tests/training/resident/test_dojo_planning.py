"""Tests for planned metric dojos on the training thread: the run's chain
table and planning parts, the inline runway, a planned training step,
and dojo scoring through the planner."""

from pathlib import Path
from typing import Any

import sys
import threading

import numpy as np
import pytest
import torch

from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    ContrastiveStyleKind,
    DeckPositivesSpec,
)
from src.dojos.resident.head_reset_policy import NeverReset
from src.schema.game_id import GameId
from src.dojos.resident.metric.masked_fields import MaskedFields
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.schema.splits import Split
from src.training.plan import FaultPolicy, TrainingPlan
from src.training.resident.chunked_model_spec import (
    ResidualMlpHeadSpec,
    build_chunked_model,
)
from src.training.resident.dojo_planning import PlannedRunner, PlanningParts
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.inline_runway import InlineRunway
from src.training.resident.threaded_runway import (
    PLANNER_SWITCH_INTERVAL_S,
    ThreadedRunway,
)
from src.training.resident.training_cursors import TrainingCursors
from src.training.resident.resident_trainer import (
    ResidentTrainer,
    TrainerParts,
    TrainerSettings,
)
from src.training.resident.resident_step import (
    PlannedTraining,
    StepOptimizers,
    TrainingStep,
)
from src.training.resident.run_assembly import RunTables, planning_parts_of
from src.utils.step_planning.step_limits import StepLimits
from src.training.resident.run_chains import run_chains_of
from src.training.resident.runway import RunwayFault, RunwayStep, StepRequest
from src.training.resident.scoring import PlannedScoring, ScoringDraws, SplitScorer
from src.training.resident.step_copies import InlineStepCopies
from src.training.resident.step_ledger import StepLedger
from src.training.resident.stage_manager import StageManager
from src.training.resident.staging_spec import FixedWindowSpec, SweepSpec
from src.utils.task_staging import DirectTaskCopier
from tests.dojos.resident.contrastive.contrastive_fakes import EMBEDDING_DIM
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MTG,
    MetricFixture,
    card_dojo,
    deck_dojo,
    pair_dojo,
    two_game_dojo,
)
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.training.resident.model_fakes import model_spec
from tests.training.resident.resident_fakes import (
    DEFAULT_POLICY,
    phase,
    roomy_limits,
)
from tests.utils.chunk_inputs.chunk_input_fakes import two_games

BUDGET = 64


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


class _Run:
    """A model and the planning parts over fixture's X."""

    def __init__(self, fixture: MetricFixture, dojos: dict[str, Any]) -> None:
        tables = fixture.context.tables
        snapshots = {g: f.chunk_snapshot for g, f in two_games(fixture.root).items()}
        run_tables = RunTables(
            fixture.context.card_snapshots, snapshots, frozen_encoder(), tables
        )
        torch.manual_seed(0)
        spec = model_spec(head=ResidualMlpHeadSpec(EMBEDDING_DIM, 6, 1))
        self.model: ChunkedCardModel = build_chunked_model(
            spec, frozen_encoder(), tables.registry, None, CPU
        ).eval()
        parts = planning_parts_of(
            dojos, run_tables, roomy_limits(BUDGET), DEFAULT_POLICY
        )
        self.parts: PlanningParts = parts
        self.dojos = dojos
        self.planned_runner = PlannedRunner(
            self.model, parts.assembler, DirectTaskCopier(CPU)
        )


def _draws(seed: int = 0) -> ScoringDraws:
    """Seeded CPU scoring draws."""
    return ScoringDraws(
        np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    )


def _named(dojo: Any) -> dict[str, Any]:
    return {dojo.name: dojo}


def _decks_dojo(
    fixture: MetricFixture, style: ContrastiveStyleKind, per_group: int = 2
) -> ContrastiveDojo[Any]:
    """A planned contrastive dojo over the fixture's MTG decks."""
    spec = ContrastiveDojoSpec(
        name=f"decks.{style.value}",
        game=GameId.MTG,
        augmentation=None,
        head_reset=NeverReset(),
        positives=DeckPositivesSpec(),
        per_group=per_group,
        style=style,
    )
    dojo = spec.built(fixture.context)
    assert isinstance(dojo, ContrastiveDojo)
    return dojo


# Every contrastive style, with a k it accepts
CONTRASTIVE_STYLES = [
    (ContrastiveStyleKind.SINGLE_CARD, 2),
    (ContrastiveStyleKind.MISSING_CARD, 3),
    (ContrastiveStyleKind.ODD_ONE_OUT, 2),
    (ContrastiveStyleKind.CROSS_SLICE, 2),
    (ContrastiveStyleKind.SLICE_MATCH, 2),
    (ContrastiveStyleKind.CARD_IN_CONTEXTS, 3),
]


class TestRunChains:
    def test_each_chain_object_is_one_entry(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)

        run_chains = run_chains_of(_named(dojo))

        entries = run_chains.indices[dojo.name]
        assert len(run_chains.chains) == len({id(c) for c in run_chains.chains})
        assert entries[MTG, Split.VALIDATION] == entries[MTG, Split.TEST]
        assert run_chains.chains[entries[MTG, Split.TRAIN]] is dojo.chains().chain_for(
            MTG, Split.TRAIN
        )

    def test_no_dojo_is_refused(self, fixture: MetricFixture) -> None:
        tables = fixture.context.tables
        run_tables = RunTables({}, {}, frozen_encoder(), tables)

        with pytest.raises(ValueError, match="at least one dojo"):
            planning_parts_of({}, run_tables, roomy_limits(4), DEFAULT_POLICY)

    def test_an_example_wider_than_the_budget_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        dojo = deck_dojo(fixture)
        tables = fixture.context.tables
        snapshots = {g: f.chunk_snapshot for g, f in two_games(fixture.root).items()}
        run_tables = RunTables({}, snapshots, frozen_encoder(), tables)
        with pytest.raises(ValueError, match="card rows, more than run.step_budget"):
            planning_parts_of(_named(dojo), run_tables, roomy_limits(2), DEFAULT_POLICY)

    def test_a_step_wider_than_the_slot_budget_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        # One card per example, and every fake card is wider than 2 slots
        dojo = card_dojo(fixture)
        tables = fixture.context.tables
        snapshots = {g: f.chunk_snapshot for g, f in two_games(fixture.root).items()}
        run_tables = RunTables({}, snapshots, frozen_encoder(), tables)

        with pytest.raises(ValueError, match="dojo .card_value.mtg.*run.slot_budget"):
            planning_parts_of(
                _named(dojo), run_tables, StepLimits(BUDGET, 2), DEFAULT_POLICY
            )

    def test_a_masked_field_is_counted_in_the_widest_card(
        self, fixture: MetricFixture
    ) -> None:
        # Filling a missing rarity adds a chunk to the widest card
        masked = MaskedFields.of_paths({MTG: [("rarity",)]})
        tables = fixture.context.tables
        snapshots = {g: f.chunk_snapshot for g, f in two_games(fixture.root).items()}
        run_tables = RunTables({}, snapshots, frozen_encoder(), tables)

        def widest(dojo: MetricDojo) -> int:
            parts = planning_parts_of(
                _named(dojo), run_tables, roomy_limits(BUDGET), DEFAULT_POLICY
            )
            (indices,) = parts.chains.values()
            return max(parts.planner.widest_card(i) for i in indices.values())

        assert widest(card_dojo(fixture, masked)) == widest(card_dojo(fixture)) + 1


class TestInlineRunway:
    def _runway(self, fixture: MetricFixture) -> tuple[InlineRunway, MetricDojo]:
        dojo = card_dojo(fixture)
        run = _Run(fixture, _named(dojo))
        runway = InlineRunway(run.parts, run.dojos, 0)
        runway.send_views({dojo.name: dojo.drafter_view()}, 1)
        return runway, dojo

    def test_a_requested_step_is_taken(self, fixture: MetricFixture) -> None:
        runway, dojo = self._runway(fixture)

        runway.request(StepRequest(0, 5, dojo.name, 1))
        taken = _taken(runway, 5)

        assert taken.request.step == 5
        assert taken.planned.fill.examples_kept == BUDGET

    def test_steps_are_seeded_by_phase_and_step(self, fixture: MetricFixture) -> None:
        runway, dojo = self._runway(fixture)
        again, _ = self._runway(fixture)
        ids = []
        for each in (runway, again):
            each.request(StepRequest(0, 5, dojo.name, 1))
            ids.append(_taken(each, 5).planned.draft.example_ids.tolist())

        assert ids[0] == ids[1]

    def test_another_step_or_window_is_refused(self, fixture: MetricFixture) -> None:
        runway, dojo = self._runway(fixture)

        runway.request(StepRequest(0, 5, dojo.name, 1))
        with pytest.raises(RunwayFault, match="step 6 is taken but 5"):
            _taken(runway, 6)
        runway.request(StepRequest(0, 6, dojo.name, 2))
        with pytest.raises(ValueError, match="window 2"):
            _taken(runway, 6)

    def test_a_place_before_the_last_taken_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        runway, dojo = self._runway(fixture)
        runway.request(StepRequest(1, 3, dojo.name, 1))
        _taken(runway, 3)

        with pytest.raises(RunwayFault, match="requested after"):
            runway.request(StepRequest(0, 9, dojo.name, 1))

    def test_a_take_waits_out_the_last_copy(self, fixture: MetricFixture) -> None:
        runway, dojo = self._runway(fixture)
        held = _HeldCopy()
        held.land()
        runway.request(StepRequest(0, 0, dojo.name, 1))
        runway.take(0)
        runway.release(0, held)

        runway.request(StepRequest(0, 1, dojo.name, 1))
        _taken(runway, 1)

        assert held.waited.is_set()

    def test_a_take_before_the_last_release_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        runway, dojo = self._runway(fixture)
        runway.request(StepRequest(0, 0, dojo.name, 1))
        runway.take(0)
        runway.request(StepRequest(0, 1, dojo.name, 1))

        with pytest.raises(RunwayFault, match="not released"):
            runway.take(1)
        with pytest.raises(RunwayFault, match="released but 0"):
            runway.release(1, None)

    def test_views_wait_for_the_requested_step(self, fixture: MetricFixture) -> None:
        runway, dojo = self._runway(fixture)
        runway.request(StepRequest(0, 0, dojo.name, 1))

        with pytest.raises(ValueError, match="while a step is requested"):
            runway.send_views({dojo.name: dojo.drafter_view()}, 2)

    def test_a_dojo_the_window_does_not_train_has_no_cursor(
        self, fixture: MetricFixture
    ) -> None:
        runway, dojo = self._runway(fixture)
        runway.send_views({}, 2)

        runway.request(StepRequest(0, 0, dojo.name, 2))
        with pytest.raises(ValueError, match="no TRAIN cursor"):
            _taken(runway, 0)


def _taken(runway: Any, step: int) -> RunwayStep:
    """step taken, its bay released at once (no copy made)."""
    result: RunwayStep = runway.take(step)
    runway.release(step, None)
    return result


def _inline_copies(parts: PlanningParts) -> InlineStepCopies:
    """Synchronous step copies on parts' device."""
    return InlineStepCopies(parts.limits, parts.vector_mods, parts.assembler.device)


def _planned_ids(runway: Any, requests: list[StepRequest]) -> list[list[int]]:
    """Each request's kept example ids, requested one at a time."""
    result = []
    for request in requests:
        runway.request(request)
        result.append(_taken(runway, request.step).planned.draft.example_ids.tolist())
    return result


def _wait_ready(runway: ThreadedRunway, plans: int) -> None:
    """Block until plans queued steps are planned (white box: the runway's
    lock and count), so a cancel after it drops planned steps."""
    with runway._lock:
        assert runway._lock.wait_for(lambda: runway._ready_count() >= plans, 10)


class _PlannerBroke(BaseException):
    """A failure outside any plan (not an Exception)."""


class _HeldCopy:
    """Satisfies CopyEvent: a copy the test lands by hand; waited is set
    once a thread waits on it."""

    def __init__(self) -> None:
        self._landed = threading.Event()
        self.waited = threading.Event()

    def land(self) -> None:
        self._landed.set()

    def done(self) -> bool:
        return self._landed.is_set()

    def wait(self) -> None:
        self.waited.set()
        assert self._landed.wait(10)


class TestThreadedRunway:
    def _runways(
        self, fixture: MetricFixture, depth: int = 2
    ) -> tuple[ThreadedRunway, InlineRunway, MetricDojo]:
        dojo = card_dojo(fixture)
        run = _Run(fixture, _named(dojo))
        threaded = ThreadedRunway(run.parts, run.dojos, 0, depth)
        inline = InlineRunway(run.parts, run.dojos, 0)
        for runway in (threaded, inline):
            runway.send_views({dojo.name: dojo.drafter_view()}, 1)
        return threaded, inline, dojo

    def test_plans_ahead_equal_the_inline_plans(self, fixture: MetricFixture) -> None:
        threaded, inline, dojo = self._runways(fixture)
        requests = [StepRequest(0, step, dojo.name, 1) for step in range(5)]
        try:
            # Everything requested before the first take
            for request in requests:
                threaded.request(request)
            ahead = [
                _taken(threaded, r.step).planned.draft.example_ids.tolist()
                for r in requests
            ]
        finally:
            threaded.stop()

        assert ahead == _planned_ids(inline, requests)
        assert len({tuple(ids) for ids in ahead}) == 5

    def test_takes_are_counted(self, fixture: MetricFixture) -> None:
        threaded, _, dojo = self._runways(fixture)
        try:
            for step in range(3):
                threaded.request(StepRequest(0, step, dojo.name, 1))
            for step in range(3):
                _taken(threaded, step)
            counts = threaded.read_counts()
        finally:
            threaded.stop()

        assert counts.taken == 3
        assert 0 <= counts.starved <= 3
        assert threaded.read_counts().taken == 0

    def test_places_are_ordered_by_phase_then_step(
        self, fixture: MetricFixture
    ) -> None:
        threaded, _, dojo = self._runways(fixture)
        try:
            threaded.request(StepRequest(0, 5, dojo.name, 1))
            threaded.request(StepRequest(1, 0, dojo.name, 1))
            with pytest.raises(RunwayFault, match=r"\(1, 0\)"):
                threaded.request(StepRequest(1, 0, dojo.name, 1))
            with pytest.raises(RunwayFault, match="step 0 is taken but 5"):
                _taken(threaded, 0)
        finally:
            threaded.stop()

    def test_a_failed_plan_is_raised_by_its_take_only(
        self, fixture: MetricFixture
    ) -> None:
        threaded, inline, dojo = self._runways(fixture)
        try:
            threaded.request(StepRequest(0, 0, dojo.name, 2))
            threaded.request(StepRequest(0, 1, dojo.name, 1))
            with pytest.raises(ValueError, match="window 2"):
                _taken(threaded, 0)
            after = _taken(threaded, 1).planned.draft.example_ids.tolist()
        finally:
            threaded.stop()

        assert [after] == _planned_ids(inline, [StepRequest(0, 1, dojo.name, 1)])

    def test_cancelled_steps_are_planned_again_alike(
        self, fixture: MetricFixture
    ) -> None:
        threaded, inline, dojo = self._runways(fixture)
        requests = [StepRequest(0, step, dojo.name, 1) for step in range(4)]
        try:
            # Step 0 taken, steps 1-3 planned ahead, then dropped
            for request in requests:
                threaded.request(request)
            taken = [_taken(threaded, 0).planned.draft.example_ids.tolist()]
            _wait_ready(threaded, 2)
            threaded.cancel_pending()
            with pytest.raises(RunwayFault, match="none is requested"):
                _taken(threaded, 1)
            taken += _planned_ids(threaded, requests[1:])
        finally:
            threaded.stop()

        assert taken == _planned_ids(inline, requests)

    def test_each_dojo_rewinds_to_its_earliest_dropped_plan(
        self, fixture: MetricFixture
    ) -> None:
        one, other = card_dojo(fixture), two_game_dojo(fixture)
        assert one.name != other.name
        dojos = {one.name: one, other.name: other}
        run = _Run(fixture, dojos)
        views = {name: dojo.drafter_view() for name, dojo in dojos.items()}
        threaded = ThreadedRunway(run.parts, dojos, 0, 3)
        inline = InlineRunway(run.parts, dojos, 0)
        for runway in (threaded, inline):
            runway.send_views(views, 1)
        names = [one.name, other.name, one.name, other.name]
        requests = [StepRequest(0, step, name, 1) for step, name in enumerate(names)]
        try:
            # Every step planned, then all dropped and planned again
            for request in requests:
                threaded.request(request)
            _wait_ready(threaded, 3)
            threaded.cancel_pending()
            again = _planned_ids(threaded, requests)
        finally:
            threaded.stop()

        assert again == _planned_ids(inline, requests)

    def test_a_failed_earliest_plan_rewinds_alike(self, fixture: MetricFixture) -> None:
        threaded, inline, dojo = self._runways(fixture)
        try:
            # Step 0 fails (another window), step 1 plans; both dropped
            threaded.request(StepRequest(0, 0, dojo.name, 2))
            threaded.request(StepRequest(0, 1, dojo.name, 1))
            _wait_ready(threaded, 2)
            threaded.cancel_pending()
            again = _planned_ids(threaded, [StepRequest(0, 1, dojo.name, 1)])
        finally:
            threaded.stop()

        assert again == _planned_ids(inline, [StepRequest(0, 1, dojo.name, 1)])

    def test_cancelling_discards_a_failed_plan(self, fixture: MetricFixture) -> None:
        threaded, _, dojo = self._runways(fixture)
        try:
            threaded.request(StepRequest(0, 0, dojo.name, 2))
            threaded.cancel_pending()
            threaded.request(StepRequest(0, 0, dojo.name, 1))
            kept = _taken(threaded, 0).planned.fill.examples_kept
        finally:
            threaded.stop()

        assert kept == BUDGET

    def test_views_wait_for_the_queue(self, fixture: MetricFixture) -> None:
        threaded, _, dojo = self._runways(fixture)
        try:
            threaded.request(StepRequest(0, 0, dojo.name, 1))
            with pytest.raises(ValueError, match="while a step is requested"):
                threaded.send_views({dojo.name: dojo.drafter_view()}, 2)
            threaded.cancel_pending()
            threaded.send_views({dojo.name: dojo.drafter_view()}, 2)
        finally:
            threaded.stop()

    def test_stop_ends_it_and_restores_the_switch_interval(
        self, fixture: MetricFixture
    ) -> None:
        original = sys.getswitchinterval()
        before = PLANNER_SWITCH_INTERVAL_S * 3
        sys.setswitchinterval(before)
        try:
            threaded, _, dojo = self._runways(fixture)
            threaded.request(StepRequest(0, 0, dojo.name, 1))
            while_running = sys.getswitchinterval()
            threaded.stop()
            threaded.stop()
            after = sys.getswitchinterval()
        finally:
            sys.setswitchinterval(original)

        assert while_running == pytest.approx(PLANNER_SWITCH_INTERVAL_S)
        assert after == pytest.approx(before)
        with pytest.raises(RunwayFault, match="stopped"):
            threaded.request(StepRequest(0, 1, dojo.name, 1))
        with pytest.raises(RunwayFault, match="stopped"):
            _taken(threaded, 0)

    def test_a_dead_planner_halts_the_runway(
        self, fixture: MetricFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        threaded, _, dojo = self._runways(fixture)

        def broken(self: ThreadedRunway, request: StepRequest, bay: Any) -> Any:
            raise _PlannerBroke()

        monkeypatch.setattr(ThreadedRunway, "_outcome_of", broken)
        try:
            threaded.request(StepRequest(0, 0, dojo.name, 1))
            with pytest.raises(RunwayFault, match="planner thread failed") as raised:
                _taken(threaded, 0)
            threaded.cancel_pending()
        finally:
            threaded.stop()

        assert isinstance(raised.value.__cause__, _PlannerBroke)

    def test_a_bay_in_flight_is_refilled_once_its_copy_lands(
        self, fixture: MetricFixture
    ) -> None:
        threaded, _, dojo = self._runways(fixture, depth=1)
        held = _HeldCopy()
        try:
            for step in (0, 1):
                threaded.request(StepRequest(0, step, dojo.name, 1))
            _wait_ready(threaded, 2)
            threaded.take(0)
            threaded.release(0, held)

            # Both bays busy (one ready, one in flight): the planner waits
            threaded.request(StepRequest(0, 2, dojo.name, 1))
            assert held.waited.wait(10)
            with threaded._lock:
                assert threaded._queue[-1].outcome is None

            held.land()
            _wait_ready(threaded, 2)
        finally:
            threaded.stop()

    def test_a_take_before_the_last_release_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        threaded, _, dojo = self._runways(fixture)
        try:
            for step in (0, 1):
                threaded.request(StepRequest(0, step, dojo.name, 1))
            threaded.take(0)

            with pytest.raises(RunwayFault, match="not released"):
                threaded.take(1)
            threaded.release(0, None)
            assert _taken(threaded, 1).request.step == 1
        finally:
            threaded.stop()

    def test_a_release_of_another_step_is_refused(self, fixture: MetricFixture) -> None:
        threaded, _, dojo = self._runways(fixture)
        try:
            threaded.request(StepRequest(0, 0, dojo.name, 1))
            threaded.take(0)

            with pytest.raises(RunwayFault, match="released but 0"):
                threaded.release(1, None)
        finally:
            threaded.release(0, None)
            threaded.stop()

    def test_stop_waits_out_copies_in_flight(self, fixture: MetricFixture) -> None:
        threaded, _, dojo = self._runways(fixture)
        held = _HeldCopy()
        threaded.request(StepRequest(0, 0, dojo.name, 1))
        threaded.take(0)
        threaded.release(0, held)

        stopping = threading.Thread(target=threaded.stop)
        stopping.start()
        assert held.waited.wait(10)
        assert stopping.is_alive()
        held.land()
        stopping.join(10)

        assert not stopping.is_alive()
        assert all(bay.state.name == "FREE" for bay in threaded._bays)

    def test_depth_below_one_is_refused(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        run = _Run(fixture, _named(dojo))

        with pytest.raises(ValueError, match="depth is >= 1"):
            ThreadedRunway(run.parts, run.dojos, 0, 0)


class TestPlannedTraining:
    @pytest.mark.parametrize("build", [card_dojo, two_game_dojo])
    def test_a_planned_step_trains_the_head(
        self, fixture: MetricFixture, build: Any
    ) -> None:
        dojo = build(fixture)
        run = _Run(fixture, _named(dojo))
        runway = InlineRunway(run.parts, run.dojos, 0)
        runway.send_views({dojo.name: dojo.drafter_view()}, 0)
        heads = HeadOptimizers()
        heads.register(dojo.name, dojo.head())
        heads.set_learning_rate(1e-2)
        head = dojo.head()
        assert head is not None
        before = [p.detach().clone() for p in head.parameters()]
        step = TrainingStep(
            None,
            torch.Generator().manual_seed(0),
            PlannedTraining(runway, _inline_copies(run.parts), run.planned_runner),
        )
        ledger = StepLedger((dojo.name,), FaultPolicy(), CPU)

        runway.request(StepRequest(0, 0, dojo.name, 0))
        examples = step.take(dojo, StepOptimizers(None, heads), 1.0, ledger, 0)

        # Cards fill the budget; a list example takes several
        assert 1 <= examples <= BUDGET
        assert ledger.log_window().failed == {dojo.name: 0}
        assert any(
            not torch.equal(old, new.detach())
            for old, new in zip(before, head.parameters())
        )

    @pytest.mark.parametrize("style, per_group", CONTRASTIVE_STYLES)
    def test_a_planned_contrastive_step_trains(
        self, fixture: MetricFixture, style: ContrastiveStyleKind, per_group: int
    ) -> None:
        dojo = _decks_dojo(fixture, style, per_group)
        run = _Run(fixture, _named(dojo))
        runway = InlineRunway(run.parts, run.dojos, 0)
        runway.send_views({dojo.name: dojo.drafter_view()}, 0)
        planned = PlannedTraining(runway, _inline_copies(run.parts), run.planned_runner)
        step = TrainingStep(None, torch.Generator().manual_seed(0), planned)
        model_before = [p.detach().clone() for p in run.model.parameters()]
        optimizer = torch.optim.AdamW(run.model.parameters(), lr=1e-2, fused=True)
        heads = HeadOptimizers()
        heads.register(dojo.name, dojo.head())
        ledger = StepLedger((dojo.name,), FaultPolicy(), CPU)

        runway.request(StepRequest(0, 0, dojo.name, 0))
        examples = step.take(dojo, StepOptimizers(optimizer, heads), 1.0, ledger, 0)

        rows = dojo.drafter(run.parts.chains[dojo.name], 0)
        assert examples == BUDGET // rows.max_rows_per_example
        assert ledger.log_window().failed == {dojo.name: 0}
        assert any(
            not torch.equal(old, new.detach())
            for old, new in zip(model_before, run.model.parameters())
        )

    def test_a_step_planned_for_another_dojo_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        cards, decks = card_dojo(fixture), deck_dojo(fixture)
        run = _Run(fixture, {cards.name: cards, decks.name: decks})
        runway = InlineRunway(run.parts, run.dojos, 0)
        runway.send_views({d.name: d.drafter_view() for d in (cards, decks)}, 0)
        planned = PlannedTraining(runway, _inline_copies(run.parts), run.planned_runner)
        step = TrainingStep(None, torch.Generator().manual_seed(0), planned)
        heads = HeadOptimizers()
        ledger = StepLedger((cards.name,), FaultPolicy(), CPU)
        runway.request(StepRequest(0, 0, decks.name, 0))

        with pytest.raises(ValueError, match="planned for 'deck_value.mtg'"):
            step.take(cards, StepOptimizers(None, heads), 1.0, ledger, 0)

        # Its bay was released all the same
        runway.request(StepRequest(0, 1, cards.name, 0))
        assert _taken(runway, 1).request.dojo == cards.name


class TestPlannedScoring:
    @pytest.mark.parametrize(
        "build, split",
        [
            (card_dojo, Split.VALIDATION),
            (deck_dojo, Split.VALIDATION),
            (pair_dojo, Split.TEST),
            (two_game_dojo, Split.VALIDATION),
            (two_game_dojo, Split.TEST),
        ],
    )
    def test_scores_count_each_example_once_and_repeat(
        self, fixture: MetricFixture, build: Any, split: Split
    ) -> None:
        dojo = build(fixture)
        run = _Run(fixture, _named(dojo))
        planned = SplitScorer(
            1e-6, PlannedScoring(run.parts, run.dojos, run.planned_runner, 0)
        )

        first = planned.summed(dojo, split, 100, _draws(3))
        again = planned.summed(dojo, split, 100, _draws(3))

        assert first is not None and again is not None
        assert first.examples == dojo.example_count(split)
        assert torch.isfinite(torch.tensor([first.loss, first.baseline])).all()
        assert again == first

    @pytest.mark.parametrize("style, per_group", CONTRASTIVE_STYLES)
    @pytest.mark.parametrize("split", [Split.VALIDATION, Split.TEST])
    def test_contrastive_scores_count_each_example_once(
        self,
        fixture: MetricFixture,
        style: ContrastiveStyleKind,
        per_group: int,
        split: Split,
    ) -> None:
        dojo = _decks_dojo(fixture, style, per_group)
        run = _Run(fixture, _named(dojo))
        planned = SplitScorer(
            1e-6, PlannedScoring(run.parts, run.dojos, run.planned_runner, 0)
        )

        score = planned.summed(dojo, split, 100, _draws(3))

        assert score is not None
        assert score.examples == dojo.example_count(split)
        assert torch.isfinite(torch.tensor(score.loss))

    def test_a_pass_spans_steps_and_counts_each_example_once(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        run = _Run(fixture, _named(dojo))
        scoring = PlannedScoring(run.parts, run.dojos, run.planned_runner, 0)

        with torch.no_grad():
            steps = list(scoring.step_losses(dojo.name, Split.TEST, 100, _draws()))

        assert sum(step.examples for step in steps) == dojo.example_count(Split.TEST)


def _two_phase_trainer(
    fixture: MetricFixture, planner_runway: int
) -> tuple[ResidentTrainer, MetricDojo]:
    """A two-phase trainer over one card dojo, every weight seeded."""
    torch.manual_seed(1)
    dojo = card_dojo(fixture)
    run = _Run(fixture, _named(dojo))
    heads = HeadOptimizers()
    heads.register(dojo.name, dojo.head())
    stage = StageManager(10**9, 0, _named(dojo), heads, {}, FixedWindowSpec(), 4)
    parts = TrainerParts(
        model=run.model,
        dojos=_named(dojo),
        stage=stage,
        heads=heads,
        head_resets={dojo.name: NeverReset()},
        planning=run.parts,
    )
    plan = TrainingPlan(
        phases=(phase(dojo.name), phase(dojo.name, name="second")),
        holdout=fixture.context.holdout,
        held_out_dojos=frozenset(),
        eval_examples_per_dojo=4,
        seed=0,
        faults=FaultPolicy(max_consecutive_dojo_failures=1),
    )
    settings = TrainerSettings(100, SweepSpec(), planner_runway)
    return ResidentTrainer(plan, parts, settings, None, []), dojo


class TestTrainerRun:
    @pytest.mark.parametrize("planner_runway", [0, 2])
    def test_two_phases_train_through_the_runway_window_by_window(
        self,
        fixture: MetricFixture,
        monkeypatch: pytest.MonkeyPatch,
        planner_runway: int,
    ) -> None:
        trainer, dojo = _two_phase_trainer(fixture, planner_runway)
        windows: list[int] = []
        send = TrainingCursors.send

        def recorded(self: TrainingCursors, views: Any, window: int) -> None:
            windows.append(window)
            send(self, views, window)

        monkeypatch.setattr(TrainingCursors, "send", recorded)

        result = trainer.run()

        assert result.stopped_early_reason is None
        assert result.final_report is not None
        assert dojo.name in result.final_report.per_dojo_validation_loss
        assert windows == [0, 1]

    def test_threaded_and_inline_runways_train_alike(
        self, fixture: MetricFixture
    ) -> None:
        losses = []
        for planner_runway in (0, 2):
            trainer, _ = _two_phase_trainer(fixture, planner_runway)
            report = trainer.run().final_report
            assert report is not None
            losses.append(
                {k: v.loss for k, v in report.per_dojo_validation_loss.items()}
            )

        assert losses[0] == losses[1]

    def test_a_runway_fault_stops_the_run(
        self, fixture: MetricFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        trainer, _ = _two_phase_trainer(fixture, 2)

        def broken(self: ThreadedRunway, request: StepRequest, bay: Any) -> Any:
            raise _PlannerBroke()

        monkeypatch.setattr(ThreadedRunway, "_outcome_of", broken)

        with pytest.raises(RunwayFault, match="planner thread failed"):
            trainer.run()
