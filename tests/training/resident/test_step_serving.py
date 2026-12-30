"""Serving from the step (plans/archive/step_program.md, component 2): a deck
dojo draws, a single-card metric dojo serves lessons that the step's
cards answer; the holdout check refuses reads of hidden cards."""

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.dojos.resident.example_feed import DrafterFeed, FeedWindow
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.dojos.resident.metric.head_capacity import MlpCapacity
from src.dojos.resident.metric.masked_fields import MaskedFields
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.schema.game_id import GameId, game_index_of
from src.schema.splits import Split
from src.training.resident.dojo_planning import PlanningParts
from src.utils.step_planning.step_builder import LessonRows, StepBuilder
from src.utils.step_planning.step_input import StepInput, StepShape
from src.utils.step_planning.visible_cards import HoldoutRefused, VisibleCards
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MetricFixture,
    card_dojo,
    deck_dojo,
)
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.resident_fakes import (
    dojos_parts,
    step_shape_of,
    train_builder,
)

BUDGET = 64
SEED = 0
LEARNING_RATES = (0.0, 0.0)


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


class _Step:
    """A deck dojo and a single-card dojo planned together."""

    def __init__(self, fixture: MetricFixture) -> None:
        self.deck, self.card = deck_dojo(fixture), card_dojo(fixture)
        self.parts: PlanningParts = dojos_parts(fixture, [self.deck, self.card], BUDGET)
        self.shape = _shape(self.parts, [self.deck, self.card])

    def target(self) -> StepInput:
        return StepInput.allocate(self.shape, CPU, pinned=False)

    def builder(self, visible: VisibleCards | None = None) -> StepBuilder:
        if visible is None:
            return train_builder(self.parts.planner, self.target())
        return StepBuilder(self.parts.planner, self.target(), visible)

    def feed(self, dojo: MetricDojo, serving: bool = True) -> DrafterFeed[Any, Any]:
        (drafter,) = self.parts.drafters({dojo.name: dojo}, SEED).values()
        result: DrafterFeed[Any, Any] = DrafterFeed(
            dojo.name,
            drafter,
            dojo.lesson_writer(ScopeNumbering()),
            0,
            dojo.card_server() if serving else None,
        )
        result.on_window(FeedWindow(1, {dojo.name: dojo.drafter_view()}))
        return result


def _shape(parts: PlanningParts, dojos: list[MetricDojo]) -> StepShape:
    blocks = {}
    for dojo in dojos:
        writer = dojo.lesson_writer(ScopeNumbering())
        head = writer.head_shape
        blocks[head.name] = head.budget(parts.limits.max_cards, writer.reads)
    # Room for both dojos' segments in one step
    shape = step_shape_of(parts, blocks)
    return dataclasses.replace(shape, max_segments=2 * shape.max_segments)


def _seeds(n: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(n)


def _served_rows(step: _Step, builder: StepBuilder, served: int) -> np.ndarray:
    """The card rows the served card lessons read, through the batch."""
    target = builder._target  # the finished step's arrays
    name = step.card.lesson_writer(ScopeNumbering()).head_shape.name
    reads = target.lessons[name].reads.numpy()[:served, 0]
    return np.asarray(target.batch.card_rows.numpy()[reads])


class TestServing:
    def test_served_lessons_read_the_card_and_answer_its_label(
        self, fixture: MetricFixture
    ) -> None:
        step = _Step(fixture)
        builder = step.builder()
        assert step.feed(step.deck).draw(step.deck.name, builder, 4, _seeds(0)) > 0

        served = step.feed(step.card).serve_from_step(
            step.card.name, builder, 64, 8, _seeds(1)
        )
        manifest = builder.finish(LEARNING_RATES)

        # card_dojo labels each MTG card with its row: answer == row read
        assert served > 0
        name = step.card.lesson_writer(ScopeNumbering()).head_shape.name
        answers = builder._target.lessons[name].answers.numpy()[:served]
        rows = _served_rows(step, builder, served)
        np.testing.assert_array_equal(answers, rows.astype(np.float32))
        assert len(manifest.served[step.card.name]) == served
        assert step.card.name not in manifest.drawn()

    def test_one_example_per_distinct_card(self, fixture: MetricFixture) -> None:
        step = _Step(fixture)
        builder = step.builder()
        step.feed(step.deck).draw(step.deck.name, builder, 4, _seeds(0))
        served = step.feed(step.card).serve_from_step(
            step.card.name, builder, 64, 1, _seeds(1)
        )
        builder.finish(LEARNING_RATES)

        rows = _served_rows(step, builder, served)
        assert served > 0 and len(set(rows.tolist())) == served

    def test_the_limit_caps_the_lessons(self, fixture: MetricFixture) -> None:
        step = _Step(fixture)
        builder = step.builder()
        step.feed(step.deck).draw(step.deck.name, builder, 4, _seeds(0))

        assert (
            step.feed(step.card).serve_from_step(
                step.card.name, builder, 2, 8, _seeds(1)
            )
            == 2
        )

    def test_the_same_seeds_serve_alike(self, fixture: MetricFixture) -> None:
        step = _Step(fixture)
        ids = []
        for _ in range(2):
            builder = step.builder()
            step.feed(step.deck).draw(step.deck.name, builder, 4, _seeds(0))
            step.feed(step.card).serve_from_step(
                step.card.name, builder, 3, 8, _seeds(1)
            )
            ids.append(builder.finish(LEARNING_RATES).served[step.card.name])
        np.testing.assert_array_equal(ids[0], ids[1])

    def test_a_card_the_dojo_drew_is_never_served(self, fixture: MetricFixture) -> None:
        step = _Step(fixture)
        builder = step.builder()
        step.feed(step.deck).draw(step.deck.name, builder, 4, _seeds(0))
        card_feed = step.feed(step.card)
        drawn = card_feed.draw(step.card.name, builder, 2, _seeds(2))
        cards = builder.cards()
        (own,) = [a for a in builder.adds if a.dojo == step.card.name]
        drawn_codes = set(cards.codes[own.cards.start : own.cards.stop].tolist())

        served = card_feed.serve_from_step(step.card.name, builder, 64, 8, _seeds(1))
        builder.finish(LEARNING_RATES)

        # The deck holds cards the card dojo did not draw: those serve
        assert drawn > 0 and served > 0
        rows = _served_rows(step, builder, drawn + served)[drawn:]
        mtg = np.int64(game_index_of(GameId.MTG)) << np.int64(32)
        assert not {int(mtg | r) for r in rows.tolist()} & drawn_codes

    def test_nothing_answers_an_empty_step(self, fixture: MetricFixture) -> None:
        step = _Step(fixture)
        assert (
            step.feed(step.card).serve_from_step(
                step.card.name, step.builder(), 64, 8, _seeds(1)
            )
            == 0
        )


class TestWhoServes:
    def test_only_an_unmasked_single_card_dojo_serves(
        self, fixture: MetricFixture
    ) -> None:
        masked = card_dojo(fixture, MaskedFields.of_paths({GameId.MTG: [("rarity",)]}))

        assert card_dojo(fixture).card_server() is not None
        assert deck_dojo(fixture).card_server() is None
        assert masked.card_server() is None

    def test_a_feed_without_a_server_refuses_to_serve(
        self, fixture: MetricFixture
    ) -> None:
        step = _Step(fixture)
        feed = step.feed(step.card, serving=False)

        assert not feed.serves(step.card.name)
        with pytest.raises(ValueError, match="does not serve"):
            feed.serve_from_step(step.card.name, step.builder(), 4, 1, _seeds(0))

    def test_a_validation_step_is_refused(self, fixture: MetricFixture) -> None:
        step = _Step(fixture)
        visible = VisibleCards.every_card(Split.VALIDATION, step.parts.planner.shapes)

        with pytest.raises(ValueError, match="TRAIN"):
            step.feed(step.card).serve_from_step(
                step.card.name, step.builder(visible), 4, 1, _seeds(0)
            )

    def test_a_server_of_another_head_shape_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        step = _Step(fixture)
        (drafter,) = step.parts.drafters({step.deck.name: step.deck}, SEED).values()
        other = card_dojo(fixture, head=MlpCapacity(8)).card_server()

        with pytest.raises(ValueError, match="head shape"):
            DrafterFeed(
                step.card.name,
                drafter,
                step.card.lesson_writer(ScopeNumbering()),
                0,
                other,
            )


class TestHoldout:
    def _hiding_all_but(self, step: _Step, keep: int) -> VisibleCards:
        mask = np.zeros(step.parts.planner.shapes.card_total, dtype=bool)
        mask[keep] = True
        return VisibleCards(Split.TRAIN, mask)

    def test_a_read_of_a_hidden_card_is_refused(self, fixture: MetricFixture) -> None:
        step = _Step(fixture)
        builder = step.builder(self._hiding_all_but(step, -1))
        added = builder.add_examples(step.deck.name, _deck_peek(step), _seeds(0))
        card = _present_card(builder, added.cards)

        with pytest.raises(HoldoutRefused, match="hidden from train"):
            builder.add_lessons(_card_block(step), _one_read(card))

    def test_a_read_of_a_deck_holding_a_hidden_card_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        step = _Step(fixture)
        builder = step.builder(self._hiding_all_but(step, -1))
        added = builder.add_examples(step.deck.name, _deck_peek(step), _seeds(0))
        deck_name = step.deck.lesson_writer(ScopeNumbering()).head_shape.name
        read = builder.shape.deck_read(added.decks.start)

        with pytest.raises(HoldoutRefused):
            builder.add_lessons(deck_name, _one_read(read))

    def test_serving_skips_hidden_cards(self, fixture: MetricFixture) -> None:
        step = _Step(fixture)
        builder = step.builder(self._hiding_all_but(step, -1))
        builder.add_examples(step.deck.name, _deck_peek(step), _seeds(0))

        assert (
            step.feed(step.card).serve_from_step(
                step.card.name, builder, 64, 8, _seeds(1)
            )
            == 0
        )

    def test_absent_and_visible_reads_pass(self, fixture: MetricFixture) -> None:
        step = _Step(fixture)
        builder = step.builder()
        added = builder.add_examples(step.deck.name, _deck_peek(step), _seeds(0))

        builder.add_lessons(_card_block(step), _one_read(added.cards.start))


class TestStepCards:
    def test_cards_are_the_finished_batch_s(self, fixture: MetricFixture) -> None:
        step = _Step(fixture)
        builder = step.builder()
        step.feed(step.deck).draw(step.deck.name, builder, 4, _seeds(0))
        cards = builder.cards()
        builder.finish(LEARNING_RATES)

        batch = builder._target.batch
        n = cards.count
        np.testing.assert_array_equal(batch.card_ids.numpy()[:n], cards.card_ids)
        np.testing.assert_array_equal(batch.deck_ids.numpy()[:n], cards.decks)
        present = cards.card_ids >= 0
        np.testing.assert_array_equal(
            cards.codes[present] & 0xFFFFFFFF, batch.card_rows.numpy()[:n][present]
        )
        assert (cards.codes[~present] == -1).all() and not cards.hidden.any()

    def test_the_manifest_carries_the_split(self, fixture: MetricFixture) -> None:
        step = _Step(fixture)
        visible = VisibleCards.every_card(Split.VALIDATION, step.parts.planner.shapes)

        assert step.builder(visible).finish(LEARNING_RATES).split is Split.VALIDATION


def _deck_peek(step: _Step) -> Any:
    (drafter,) = step.parts.drafters({step.deck.name: step.deck}, SEED).values()
    cursor = drafter.training_cursor(step.deck.drafter_view(), 1)
    return cursor.peek(4)


def _present_card(builder: StepBuilder, cards: range) -> int:
    ids = builder.cards().card_ids
    return next(i for i in cards if ids[i] >= 0)


def _card_block(step: _Step) -> Any:
    return step.card.lesson_writer(ScopeNumbering()).head_shape.name


def _one_read(read: int) -> LessonRows:
    return LessonRows(
        np.zeros(1, dtype=np.int32),
        np.array([[read]], dtype=np.int32),
        np.ones(1, dtype=np.float32),
        np.zeros(1, dtype=np.float32),
        None,
    )
