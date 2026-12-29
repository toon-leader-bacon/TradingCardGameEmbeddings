"""StepFeeder: TRAIN steps built from a dojo's feed into the host slot
(the device set on a CPU), each the step a hand-built StepBuilder makes;
StepProgram.score grades a step without moving any weight."""

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.dojos.resident.example_feed import EVERY_EXAMPLE, DrafterFeed, FeedWindow
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.schema.splits import Split
from src.training.resident.step_feeder import StepFeeder
from src.training.resident.step_composers import DojoOrderComposer
from src.training.resident.step_orders import DojoOrder
from src.utils.step_planning.step_input import StepInput
from src.utils.step_planning.visible_cards import VisibleCards
from tests.dojos.resident.metric.metric_dojo_fakes import MetricFixture, card_dojo
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.resident_fakes import (
    one_dojo_parts,
    step_shape_of,
    train_builder,
)
from tests.training.resident.step_program_fakes import (
    BUDGET,
    ENCODER_LR,
    HEAD_INDEX,
    HEAD_LR,
    SEED,
    ProgramUnderTest,
    bank_of,
    chunked_model,
)

RATES = (ENCODER_LR, HEAD_LR)


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


class _Fed:
    """A dojo's feeder and, beside it, the same feed built by hand."""

    def __init__(self, fixture: MetricFixture) -> None:
        self.dojo = dojo = card_dojo(fixture)
        self.parts = parts = one_dojo_parts(fixture, dojo, BUDGET)
        writer = dojo.lesson_writer(ScopeNumbering())
        shape = writer.head_shape
        self.shape = step_shape_of(
            parts, {shape.name: shape.budget(parts.limits.max_cards, writer.reads)}
        )
        self.feeds = [self._feed(writer) for _ in range(2)]
        visible = {
            Split.TRAIN: VisibleCards.every_card(Split.TRAIN, parts.planner.shapes)
        }
        self.feeder = StepFeeder(
            parts.planner, {dojo.name: self.feeds[0]}, self.shape, visible, CPU
        )
        self.feeder.on_window(FeedWindow(1, {dojo.name: dojo.drafter_view()}))
        self.feeds[1].on_window(FeedWindow(1, {dojo.name: dojo.drafter_view()}))
        self.target = StepInput.allocate(self.shape, CPU, pinned=False)

    def _feed(self, writer: Any) -> DrafterFeed[Any, Any]:
        (drafter,) = self.parts.drafters({self.dojo.name: self.dojo}, SEED).values()
        return DrafterFeed(self.dojo.name, drafter, writer, HEAD_INDEX)

    def by_hand(self, seeds: np.random.SeedSequence) -> int:
        builder = train_builder(self.parts.planner, self.target)
        drawn = self.feeds[1].draw(self.dojo.name, builder, EVERY_EXAMPLE, seeds)
        self.feeds[1].advance(builder.finish(RATES))
        return drawn


def _arrays(step: StepInput) -> list[torch.Tensor]:
    return list(step._tensors())


def _dojo_step(
    feeder: StepFeeder, feed: Any, dojo: str, seeds: np.random.SeedSequence
) -> Any:
    """The feeder's TRAIN step of dojo's examples, as ProgramEngine takes it."""
    composer = DojoOrderComposer({dojo: feed})
    return feeder.train_step(
        lambda builder: composer.compose(DojoOrder(dojo), builder, seeds), RATES
    )


def test_each_step_is_the_hand_built_one(fixture: MetricFixture) -> None:
    fed = _Fed(fixture)
    for step in range(3):
        seeds = (SEED, step)
        manifest = _dojo_step(
            fed.feeder, fed.feeds[0], fed.dojo.name, np.random.SeedSequence(seeds)
        )
        drawn = fed.by_hand(np.random.SeedSequence(seeds))

        assert manifest is not None
        assert manifest.drawn() == {fed.dojo.name: drawn}
        for mine, theirs in zip(
            _arrays(fed.feeder.device_set), _arrays(fed.target), strict=True
        ):
            torch.testing.assert_close(mine, theirs, rtol=0, atol=0)


def test_on_a_cpu_the_device_set_is_the_slot(fixture: MetricFixture) -> None:
    fed = _Fed(fixture)
    _dojo_step(fed.feeder, fed.feeds[0], fed.dojo.name, np.random.SeedSequence(0))
    assert float(fed.feeder.device_set.learning_rates[0]) == pytest.approx(ENCODER_LR)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_on_a_gpu_the_device_set_holds_each_step(fixture: MetricFixture) -> None:
    fed = _Fed(fixture)
    visible = {
        Split.TRAIN: VisibleCards.every_card(Split.TRAIN, fed.parts.planner.shapes)
    }
    feeder = StepFeeder(
        fed.parts.planner,
        {fed.dojo.name: fed.feeds[0]},
        fed.shape,
        visible,
        torch.device("cuda"),
    )
    view = FeedWindow(1, {fed.dojo.name: fed.dojo.drafter_view()})
    fed.feeds[0].on_window(view)
    fed.feeds[1].on_window(view)
    for step in range(3):
        _dojo_step(
            feeder, fed.feeds[0], fed.dojo.name, np.random.SeedSequence((SEED, step))
        )
        fed.by_hand(np.random.SeedSequence((SEED, step)))
        torch.cuda.current_stream().synchronize()
        for mine, theirs in zip(
            _arrays(feeder.device_set), _arrays(fed.target), strict=True
        ):
            assert mine.is_cuda
            torch.testing.assert_close(mine.cpu(), theirs, rtol=0, atol=0)


class TestScoringSteps:
    def _scoring(
        self, fixture: MetricFixture, scoring_shape: Any = None
    ) -> tuple[_Fed, StepFeeder]:
        fed = _Fed(fixture)
        shapes = fed.parts.planner.shapes
        visible = {
            s: VisibleCards.every_card(s, shapes)
            for s in (Split.TRAIN, Split.VALIDATION)
        }
        feeder = StepFeeder(
            fed.parts.planner,
            {fed.dojo.name: fed.feeds[0]},
            fed.shape,
            visible,
            CPU,
            scoring_shape,
        )
        return fed, feeder

    def test_scoring_shares_the_training_set_when_the_shapes_agree(
        self, fixture: MetricFixture
    ) -> None:
        _, feeder = self._scoring(fixture)
        assert feeder.scoring_set is feeder.device_set

    def test_a_scoring_shape_of_its_own_gets_its_own_set(
        self, fixture: MetricFixture
    ) -> None:
        fed = _Fed(fixture)
        (name,) = fed.shape.lessons
        smaller = dataclasses.replace(fed.shape.lessons[name], count=1)
        training = dataclasses.replace(fed.shape, lessons={name: smaller})
        feeder = StepFeeder(
            fed.parts.planner,
            {fed.dojo.name: fed.feeds[0]},
            training,
            {
                s: VisibleCards.every_card(s, fed.parts.planner.shapes)
                for s in (Split.TRAIN, Split.VALIDATION)
            },
            CPU,
            fed.shape,
        )
        feed = fed.feeds[0]
        cursor = feed.scoring_cursor(
            fed.dojo.drafter_view(), Split.VALIDATION, 50, np.random.default_rng(0)
        )

        manifest = feeder.scoring_step(
            Split.VALIDATION,
            lambda builder: feed.draw_scored(
                builder, cursor, np.random.SeedSequence(0)
            ),
        )

        assert feeder.scoring_set is not feeder.device_set
        assert feeder.scoring_set.shape == fed.shape
        assert manifest is not None
        assert manifest.drawn()[fed.dojo.name] > 1  # past the training block's 1

    def test_a_draw_keeping_nothing_is_no_step(self, fixture: MetricFixture) -> None:
        _, feeder = self._scoring(fixture)
        assert feeder.scoring_step(Split.VALIDATION, lambda builder: 0) is None

    def test_draw_scored_moves_the_pass_not_the_train_cursor(
        self, fixture: MetricFixture
    ) -> None:
        fed, feeder = self._scoring(fixture)
        feed = fed.feeds[0]
        train = feed._cursor_or_refuse()
        trained_at = train.position()
        cursor = feed.scoring_cursor(
            fed.dojo.drafter_view(), Split.VALIDATION, 50, np.random.default_rng(0)
        )
        passed_at = cursor.position()

        manifest = feeder.scoring_step(
            Split.VALIDATION,
            lambda builder: feed.draw_scored(
                builder, cursor, np.random.SeedSequence(0)
            ),
        )

        assert manifest is not None
        assert manifest.drawn()[fed.dojo.name] > 0
        assert cursor.position() != passed_at
        assert feed._cursor_or_refuse() is train
        assert train.position() == trained_at

    def test_a_train_scoring_step_is_refused(self, fixture: MetricFixture) -> None:
        _, feeder = self._scoring(fixture)
        with pytest.raises(ValueError, match="VALIDATION or TEST"):
            feeder.scoring_step(Split.TRAIN, lambda builder: 0)


class TestRefusals:
    def test_train_visible_cards_are_required(self, fixture: MetricFixture) -> None:
        fed = _Fed(fixture)
        with pytest.raises(ValueError, match="TRAIN"):
            StepFeeder(fed.parts.planner, {}, fed.shape, {}, CPU)

    def test_a_feed_under_another_dojo_is_refused(self, fixture: MetricFixture) -> None:
        fed = _Fed(fixture)
        visible = {
            Split.TRAIN: VisibleCards.every_card(Split.TRAIN, fed.parts.planner.shapes)
        }
        with pytest.raises(ValueError, match="other"):
            StepFeeder(
                fed.parts.planner, {"other": fed.feeds[0]}, fed.shape, visible, CPU
            )

    def test_a_step_that_adds_nothing_is_not_taken(
        self, fixture: MetricFixture
    ) -> None:
        fed = _Fed(fixture)
        assert fed.feeder.train_step(lambda builder: 0, RATES) is None


def test_score_grades_as_run_and_moves_nothing(fixture: MetricFixture) -> None:
    dojo = card_dojo(fixture)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    bank = bank_of(dojo)
    program = ProgramUnderTest(parts, dojo, chunked_model(parts.assembler.tables), bank)
    model = program.program._model
    weights = [p.detach().clone() for p in (*model.parameters(), *bank.parameters())]
    builder = train_builder(parts.planner, program.target)
    program.feed.draw(dojo.name, builder, 10**6, np.random.SeedSequence(0))
    program.feed.advance(builder.finish(RATES))

    # The same vector-edit draws for both (score draws from the one given)
    torch.manual_seed(7)
    scored = program.program.score(program.target, torch.Generator().manual_seed(SEED))
    for before, after in zip(
        weights, (*model.parameters(), *bank.parameters()), strict=True
    ):
        torch.testing.assert_close(after, before, rtol=0, atol=0)
        assert after.grad is None
    torch.manual_seed(7)
    program.program.run(program.target)
    ran = program.program.tallies()

    assert not bool(scored.failed)
    assert scored.counted.tolist() == [False, True, False]
    torch.testing.assert_close(scored.values, ran.values.detach())
    assert not scored.values.requires_grad
