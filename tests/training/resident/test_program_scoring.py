"""ProgramScoring's golden test (plans/archive/step_program.md, build step 4c): a
dojo's scoring pass through the feeder and StepProgram.score sums the
loss, baseline and examples PlannedScoring does, at the same weights,
metric and contrastive dojos alike; scoring moves no weight and no
TRAIN cursor."""

from pathlib import Path
from typing import Any

import pytest
import torch

from src.schema.splits import Split
from src.training.resident.dojo_planning import PlannedRunner
from src.training.resident.program_scoring import ProgramScoring
from src.training.resident.scoring import (
    LossSums,
    PlannedScoring,
    SplitScorer,
    scoring_draws,
)
from src.training.resident.step_feeder import StepFeeder
from src.utils.step_planning.visible_cards import VisibleCards
from src.utils.task_staging import task_staging_for
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MetricFixture,
    card_dojo,
    deck_dojo,
)
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.contrastive_lesson_fakes import dojo_of
from tests.training.resident.resident_fakes import one_dojo_parts
from tests.training.resident.step_program_fakes import (
    BUDGET,
    SEED,
    ProgramUnderTest,
    bank_of,
    chunked_model,
)

FLOOR = 1e-6
PASS = 50
DOJOS = {
    "card": card_dojo,
    "deck": deck_dojo,
    "single_card": lambda fixture: dojo_of(fixture, "single_card"),
    "missing_card": lambda fixture: dojo_of(fixture, "missing_card"),
}


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


class _Scored:
    """One dojo scored today's way and the step program's, same weights."""

    def __init__(self, fixture: MetricFixture, kind: str, budget: int = BUDGET) -> None:
        self.dojo = dojo = DOJOS[kind](fixture)
        parts = one_dojo_parts(fixture, dojo, budget)
        tables = parts.assembler.tables
        self.bank = bank_of(dojo)
        self.program = ProgramUnderTest(parts, dojo, chunked_model(tables), self.bank)
        today_model = chunked_model(tables)
        for model in (today_model, self.program.program._model):
            model.eval()
        head = dojo.head()
        if head is not None:
            head.eval()
        staging = task_staging_for(CPU, parts.limits.max_cards, 3)
        runner = PlannedRunner(today_model, parts.assembler, staging)
        dojos: Any = {dojo.name: dojo}
        self.today = SplitScorer(FLOOR, PlannedScoring(parts, dojos, runner, SEED))
        visible = {
            split: VisibleCards.every_card(split, parts.planner.shapes)
            for split in (Split.TRAIN, Split.VALIDATION)
        }
        feeder = StepFeeder(
            parts.planner,
            {dojo.name: self.program.feed},
            self.program.target.shape,
            visible,
            CPU,
        )
        scoring = ProgramScoring(
            feeder, self.program.program, {dojo.name: self.program.feed}, dojos, SEED
        )
        self.mine = SplitScorer(FLOOR, scoring)

    def sums(self, scorer: SplitScorer) -> LossSums | None:
        draws = scoring_draws(SEED, self.dojo.name, Split.VALIDATION, CPU)
        return scorer.summed(self.dojo, Split.VALIDATION, PASS, draws)


@pytest.mark.parametrize("kind", list(DOJOS))
def test_a_scoring_pass_sums_as_today(fixture: MetricFixture, kind: str) -> None:
    scored = _Scored(fixture, kind)

    expected = scored.sums(scored.today)
    actual = scored.sums(scored.mine)

    assert expected is not None and actual is not None
    assert actual.examples == expected.examples
    assert actual.loss == pytest.approx(expected.loss, rel=1e-5, abs=1e-6)
    assert actual.baseline == pytest.approx(expected.baseline, rel=1e-5, abs=1e-6)


def test_each_scoring_step_is_today_s(fixture: MetricFixture) -> None:
    # Step by step: the same cuts of the pass, the same losses (the fake
    # dojos draw nothing from the mod seeds, so the seeds' places are
    # held by PlannedScoring's own tests, not here)
    scored = _Scored(fixture, "card", budget=2)  # 4 examples, 2 cards a step

    def steps(scorer: SplitScorer) -> list[tuple[int, float]]:
        draws = scoring_draws(SEED, scored.dojo.name, Split.VALIDATION, CPU)
        with torch.no_grad():
            return [
                (step.examples, float(step.loss.value))
                for step in scorer._losses.step_losses(
                    scored.dojo.name, Split.VALIDATION, PASS, draws
                )
            ]

    expected, actual = steps(scored.today), steps(scored.mine)
    assert [e for e, _ in actual] == [e for e, _ in expected]
    assert len(expected) > 1
    for (_, mine), (_, theirs) in zip(actual, expected, strict=True):
        assert mine == pytest.approx(theirs, rel=1e-5, abs=1e-6)


def test_scoring_moves_no_weight_and_no_train_cursor(fixture: MetricFixture) -> None:
    scored = _Scored(fixture, "card")
    program = scored.program
    model = program.program._model
    weights = [
        p.detach().clone() for p in (*model.parameters(), *scored.bank.parameters())
    ]
    cursor = program.feed._cursor_or_refuse()
    position = cursor.position()

    scored.sums(scored.mine)

    for before, after in zip(
        weights, (*model.parameters(), *scored.bank.parameters()), strict=True
    ):
        torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert program.feed._cursor_or_refuse() is cursor
    assert cursor.position() == position


def test_feeds_and_dojos_must_name_the_same_dojos(fixture: MetricFixture) -> None:
    scored = _Scored(fixture, "card")
    with pytest.raises(ValueError, match="feeds name"):
        ProgramScoring(
            None,  # type: ignore[arg-type]
            scored.program.program,
            {scored.dojo.name: scored.program.feed},
            {},
            SEED,
        )
