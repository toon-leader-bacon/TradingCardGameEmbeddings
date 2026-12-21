"""Tests for planned metric dojos on the training thread: the run's chain
table and planning parts, the inline runway, a planned training step,
and dojo scoring through the planner."""

from pathlib import Path
from typing import Any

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
from src.training.resident.run_chains import run_chains_of
from src.training.resident.runway import StepRequest
from src.training.resident.scoring import PlannedScoring, ScoringDraws, SplitScorer
from src.training.resident.step_ledger import StepLedger
from src.training.resident.stage_manager import StageManager
from src.training.resident.staging_spec import FixedWindowSpec, SweepSpec
from src.utils.step_planning.step_limits import StepLimits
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
from tests.training.resident.resident_fakes import phase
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
        limits = StepLimits.of_tables(BUDGET, tables, 0)
        parts = planning_parts_of(dojos, run_tables, limits)
        self.parts: PlanningParts = parts
        self.dojos = dojos
        self.planned_runner = PlannedRunner(self.model, parts.assembler)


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
            planning_parts_of({}, run_tables, StepLimits.padded(4, 4))

    def test_an_example_wider_than_the_budget_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        dojo = deck_dojo(fixture)
        tables = fixture.context.tables
        snapshots = {g: f.chunk_snapshot for g, f in two_games(fixture.root).items()}
        run_tables = RunTables({}, snapshots, frozen_encoder(), tables)
        limits = StepLimits.of_tables(2, tables, 0)

        with pytest.raises(ValueError, match="card rows, more than run.step_budget"):
            planning_parts_of(_named(dojo), run_tables, limits)

    def test_a_chain_wider_than_the_extra_slots_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        # Filling a missing rarity adds a chunk; extra_slots 0 leaves no room
        masked = MaskedFields.of_paths({MTG: [("rarity",)]})
        dojo = card_dojo(fixture, masked)
        tables = fixture.context.tables
        snapshots = {g: f.chunk_snapshot for g, f in two_games(fixture.root).items()}
        run_tables = RunTables({}, snapshots, frozen_encoder(), tables)

        with pytest.raises(ValueError, match="dojo .card_value.mtg.*run.extra_slots"):
            planning_parts_of(
                _named(dojo), run_tables, StepLimits.of_tables(BUDGET, tables, 0)
            )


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
        taken = runway.take(5)

        assert taken.request.step == 5
        assert taken.planned.fill.examples_kept == BUDGET

    def test_steps_are_seeded_by_phase_and_step(self, fixture: MetricFixture) -> None:
        runway, dojo = self._runway(fixture)
        again, _ = self._runway(fixture)
        ids = []
        for each in (runway, again):
            each.request(StepRequest(0, 5, dojo.name, 1))
            ids.append(each.take(5).planned.draft.example_ids.tolist())

        assert ids[0] == ids[1]

    def test_another_step_or_window_is_refused(self, fixture: MetricFixture) -> None:
        runway, dojo = self._runway(fixture)

        runway.request(StepRequest(0, 5, dojo.name, 1))
        with pytest.raises(ValueError, match="step 6 is taken but 5"):
            runway.take(6)
        runway.request(StepRequest(0, 6, dojo.name, 2))
        with pytest.raises(ValueError, match="window 2"):
            runway.take(6)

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
            runway.take(0)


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
            PlannedTraining(runway, run.planned_runner),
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
        planned = PlannedTraining(runway, run.planned_runner)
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
        planned = PlannedTraining(runway, run.planned_runner)
        step = TrainingStep(None, torch.Generator().manual_seed(0), planned)
        heads = HeadOptimizers()
        ledger = StepLedger((cards.name,), FaultPolicy(), CPU)
        runway.request(StepRequest(0, 0, decks.name, 0))

        with pytest.raises(ValueError, match="planned for 'deck_value.mtg'"):
            step.take(cards, StepOptimizers(None, heads), 1.0, ledger, 0)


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


class TestTrainerRun:
    def test_two_phases_train_through_the_runway_window_by_window(
        self, fixture: MetricFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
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
        windows: list[int] = []
        send_views = InlineRunway.send_views

        def recorded(self: InlineRunway, views: Any, window: int) -> None:
            windows.append(window)
            send_views(self, views, window)

        monkeypatch.setattr(InlineRunway, "send_views", recorded)
        settings = TrainerSettings(100, SweepSpec())

        result = ResidentTrainer(plan, parts, settings, None, []).run()

        assert result.stopped_early_reason is None
        assert result.final_report is not None
        assert dojo.name in result.final_report.per_dojo_validation_loss
        assert windows == [0, 1]
