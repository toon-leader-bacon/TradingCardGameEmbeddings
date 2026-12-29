"""The StepEngine seam's golden test (plans/step_program.md, build step
4d): one short plan through ResidentTrainer with the RunwayEngine (today's
path) and with the ProgramEngine (the step program over head banks) gives
the same round reports and leaves the encoder in the same place, a metric
dojo with a head and a headless contrastive dojo alike.

The two start equal: one model draw, the banks stacked from copies of
the dojos' heads, the assembly's generator seeded as the runway's
training generator, and the feeds' drafters, windows and step seeds the
runway's. They compute apart (batched head matmuls, BankAdamW), so losses
are compared within float tolerance, steps and statuses exactly."""

import copy
from pathlib import Path
from typing import Any, Callable

import pytest
import torch

from src.dojos.resident.example_feed import DrafterFeed
from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.dojos.resident.head_reset_policy import NeverReset
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.plan import TrainingPlan
from src.training.recording.reports import RoundReport
from src.training.resident.chunked_model_spec import ResidualMlpHeadSpec
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.program_engine import ProgramEngine, ProgramParts
from src.training.resident.resident_checkpointer import (
    LATEST_DIRECTORY,
    STATE_FILE,
    DirectoryResidentCheckpointer,
)
from src.training.resident.resident_trainer import (
    ResidentTrainer,
    TrainerParts,
    TrainerSettings,
)
from src.training.resident.stage_manager import StageManager
from src.training.resident.staging_spec import FixedWindowSpec, SweepSpec
from src.training.resident.step_feeder import StepFeeder
from src.training.resident.step_program import ProgramAssembly, StepProgram
from src.utils.step_planning.step_builder import StepManifest
from src.utils.step_planning.visible_cards import VisibleCards
from tests.dojos.resident.contrastive.contrastive_fakes import EMBEDDING_DIM
from tests.dojos.resident.metric.metric_dojo_fakes import MetricFixture, card_dojo
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.contrastive_lesson_fakes import dojo_of
from tests.training.resident.model_fakes import model_spec
from tests.training.resident.resident_fakes import (
    dojos_parts,
    phase,
    step_shape_of,
    typed,
)
from tests.training.resident.step_program_fakes import BUDGET, chunked_model

SEED = 0
SUBSET = 4
SETTINGS = TrainerSettings(log_every=2, sweep=SweepSpec(), planner_runway=0)
Builders = dict[str, Callable[[MetricFixture], Any]]
DOJOS: Builders = {
    "card": card_dojo,
    "single_card": lambda fixture: dojo_of(fixture, "single_card"),
}


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


class _Reports:
    def __init__(self) -> None:
        self.rounds: list[RoundReport] = []

    def on_round_end(self, report: RoundReport) -> None:
        self.rounds.append(report)

    def on_checkpoint(self, record: Any) -> None:
        pass


class _Run:
    """One trainer over fresh dojos of the given builders."""

    def __init__(
        self, fixture: MetricFixture, builders: Builders, heads_from: "_Run | None"
    ) -> None:
        self.dojos = {name: build(fixture) for name, build in builders.items()}
        self.dojos = {dojo.name: dojo for dojo in self.dojos.values()}
        if heads_from is not None:
            for name, dojo in self.dojos.items():
                head = dojo.head()
                if head is not None:
                    head.load_state_dict(heads_from.initial_heads[name])
        self.initial_heads = {
            name: copy.deepcopy(dojo.head().state_dict())
            for name, dojo in self.dojos.items()
            if dojo.head() is not None
        }
        self.planning = dojos_parts(fixture, list(self.dojos.values()), BUDGET)
        self.model = chunked_model(self.planning.assembler.tables)
        heads = HeadOptimizers()
        for name, dojo in self.dojos.items():
            heads.register(name, dojo.head())
        self.heads = heads
        self.stage = StageManager(
            10**9,
            0,
            typed(self.dojos),
            heads,
            fixture.context.deck_tables.built(),
            FixedWindowSpec(),
            SUBSET,
        )
        holdout = next(iter(self.dojos.values())).holdout
        self.plan = TrainingPlan(
            phases=(phase(*self.dojos, steps_per_round=4, max_rounds=2),),
            holdout=holdout,
            held_out_dojos=frozenset(),
            eval_examples_per_dojo=SUBSET,
            seed=SEED,
        )
        self.reports = _Reports()

    def parts(self, engine: Any = None) -> TrainerParts:
        return TrainerParts(
            model=self.model,
            dojos=typed(self.dojos),
            planning=self.planning,
            stage=self.stage,
            heads=self.heads,
            head_resets={name: NeverReset() for name in self.dojos},
            engine=engine,
        )

    def trained(self, engine: Any = None) -> list[RoundReport]:
        trainer = ResidentTrainer(
            self.plan, self.parts(engine), SETTINGS, None, [self.reports]
        )
        trainer.run()
        return self.reports.rounds

    def program_engine(self, fed: frozenset[str] | None = None) -> ProgramEngine:
        """The run's ProgramEngine: a bank row for every dojo, feeds for
        those in fed (None: all)."""
        fed_dojos = {n: d for n, d in self.dojos.items() if fed is None or n in fed}
        writers = {
            name: dojo.lesson_writer(ScopeNumbering())
            for name, dojo in fed_dojos.items()
        }
        drafters = self.planning.drafters(self.dojos, SEED)
        banks = HeadBanks([_bank(dojo) for dojo in self.dojos.values()])
        feeds: dict[str, DrafterFeed[Any, Any]] = {
            name: DrafterFeed(name, drafters[name], writer, 0)
            for name, writer in writers.items()
        }
        shape = step_shape_of(
            self.planning,
            {
                writer.head_shape.name: writer.head_shape.budget(
                    self.planning.limits.max_cards, writer.reads
                )
                for writer in writers.values()
            },
        )
        shapes = self.planning.planner.shapes
        visible = {
            split: VisibleCards.every_card(split, shapes)
            for split in (Split.TRAIN, Split.VALIDATION, Split.TEST)
        }
        feeder = StepFeeder(self.planning.planner, feeds, shape, visible, CPU)
        assembly = ProgramAssembly(
            self.planning.assembler, torch.Generator().manual_seed(SEED)
        )
        parts = ProgramParts(self.model, feeder, banks, assembly, feeds, fed_dojos)
        return ProgramEngine(parts, self.plan.loss_weighting, SEED)


def _bank(dojo: Any) -> HeadBank:
    """dojo's own one-row bank: its head's weights, or its constants."""
    head = dojo.head()
    if head is None:
        return HeadBank.of_constants(
            dojo.head_shape(), {dojo.name: dojo.bank_constants()}
        )
    return HeadBank.of_heads(dojo.head_shape(), {dojo.name: copy.deepcopy(head)})


def test_both_engines_train_and_score_alike(tmp_path: Path) -> None:
    # One fixture each: a run's StageManager closes its fixture's deck tables
    today = _Run(MetricFixture(tmp_path / "today"), DOJOS, None)
    program = _Run(MetricFixture(tmp_path / "program"), DOJOS, today)
    for mine, theirs in zip(
        program.model.parameters(), today.model.parameters(), strict=True
    ):
        torch.testing.assert_close(mine, theirs, rtol=0, atol=0)

    expected = today.trained()
    actual = program.trained(program.program_engine())

    assert [r.step for r in actual] == [r.step for r in expected]
    assert [dict(r.statuses) for r in actual] == [dict(r.statuses) for r in expected]
    for mine, theirs in zip(actual, expected, strict=True):
        assert set(mine.per_dojo_validation_loss) == set(
            theirs.per_dojo_validation_loss
        )
        for name, loss in theirs.per_dojo_validation_loss.items():
            got = mine.per_dojo_validation_loss[name]
            assert got.loss == pytest.approx(loss.loss, rel=1e-4, abs=1e-5), name
            assert got.baseline_loss == pytest.approx(
                loss.baseline_loss, rel=1e-4, abs=1e-5
            ), name
    for mine, theirs in zip(
        program.model.parameters(), today.model.parameters(), strict=True
    ):
        torch.testing.assert_close(mine, theirs, rtol=1e-3, atol=1e-4)


class TestRefusals:
    def test_a_dojo_outside_the_engine_is_refused(self, tmp_path: Path) -> None:
        run = _Run(MetricFixture(tmp_path / "one"), {"card": card_dojo}, None)
        engine = run.program_engine()
        other = _Run(MetricFixture(tmp_path / "two"), DOJOS, None)
        with pytest.raises(ValueError, match="not the engine's"):
            ResidentTrainer(other.plan, other.parts(engine), SETTINGS, None, [])

    def test_a_banked_dojo_without_a_feed_is_refused(self, tmp_path: Path) -> None:
        run = _Run(MetricFixture(tmp_path), DOJOS, None)
        engine = run.program_engine(fed=frozenset({"card_value.mtg"}))
        with pytest.raises(ValueError, match="not the engine's"):
            ResidentTrainer(run.plan, run.parts(engine), SETTINGS, None, [])


def test_the_program_engine_head_state_holds_banks_and_their_optimizer(
    fixture: MetricFixture,
) -> None:
    run = _Run(fixture, DOJOS, None)
    engine = run.program_engine()

    state = engine.head_state()

    assert set(state) == {"banks", "bank_optimizer"}
    assert any(key.endswith("readout__std") for key in state["banks"])  # constants
    assert any(key.endswith("temperature") for key in state["banks"])
    optimizer = state["bank_optimizer"]
    assert set(optimizer) == {"steps", "averages", "squares", "hyperparameters"}
    assert list(optimizer["steps"]) == list(optimizer["averages"])


def test_a_program_run_saves_its_banks_in_latest(tmp_path: Path) -> None:
    run = _Run(MetricFixture(tmp_path / "data"), DOJOS, None)
    directory = tmp_path / "run"
    directory.mkdir()
    head = ResidualMlpHeadSpec(EMBEDDING_DIM, hidden_dim=6, num_blocks=1)
    games = {name: frozenset({GameId.MTG}) for name in run.dojos}
    checkpointer = DirectoryResidentCheckpointer(
        directory, model_spec(head=head), games
    )
    trainer = ResidentTrainer(
        run.plan, run.parts(run.program_engine()), SETTINGS, checkpointer, []
    )

    trainer.run()

    state = torch.load(directory / LATEST_DIRECTORY / STATE_FILE)
    assert set(state) == {"encoder_optimizer", "banks", "bank_optimizer"}
    steps = state["bank_optimizer"]["steps"]
    assert sum(float(count.sum()) for count in steps.values()) > 0


def test_grading_the_steps_banks_trains_as_grading_every_bank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two banks (metric, contrastive), one dojo a step: one bank skipped each step
    skipping = _Run(MetricFixture(tmp_path / "skipping"), DOJOS, None)
    every = _Run(MetricFixture(tmp_path / "every"), DOJOS, skipping)
    skipping_engine = skipping.program_engine()
    graded_banks: list[int] = []
    graded_step = StepProgram._graded_step

    def counted(self: StepProgram, *args: Any) -> Any:
        result = graded_step(self, *args)
        graded_banks.append(len(result))
        return result

    monkeypatch.setattr(StepProgram, "_graded_step", counted)
    expected = skipping.trained(skipping_engine)
    assert graded_banks and set(graded_banks) == {1}
    monkeypatch.setattr(StepProgram, "_graded_step", graded_step)

    # None: StepProgram grades every bank (the fixed shape)
    monkeypatch.setattr(StepManifest, "lesson_dojos", lambda self: None)
    every_engine = every.program_engine()
    actual = every.trained(every_engine)

    assert [r.step for r in actual] == [r.step for r in expected]
    for mine, theirs in zip(actual, expected, strict=True):
        for name, loss in theirs.per_dojo_validation_loss.items():
            got = mine.per_dojo_validation_loss[name]
            assert got.loss == pytest.approx(loss.loss, rel=1e-6, abs=1e-7), name
    for mine, theirs in zip(
        every.model.parameters(), skipping.model.parameters(), strict=True
    ):
        torch.testing.assert_close(mine, theirs, rtol=1e-5, atol=1e-6)
    banks = every_engine.head_state()["banks"]
    for key, value in skipping_engine.head_state()["banks"].items():
        torch.testing.assert_close(banks[key], value, rtol=1e-5, atol=1e-6)
    # A skipped bank's heads take no optimizer step
    steps = every_engine.head_state()["bank_optimizer"]["steps"]
    for name, counts in skipping_engine.head_state()["bank_optimizer"]["steps"].items():
        assert counts.tolist() == steps[name].tolist(), name
