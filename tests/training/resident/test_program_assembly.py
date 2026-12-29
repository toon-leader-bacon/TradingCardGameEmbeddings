"""program_engine_of: the step program's engine over a run's built parts
trains as the hand-built one (test_step_engines.py), its banks one per
head shape at the dojos' own rows, every split's cards under the
holdout; dojos it cannot train are refused."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.dojos.resident.metric.example_shapes import SingleCardShape
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.tensor_tables.columns import (
    ByCardTier,
    CardColumn,
    DropExample,
    FloatLabel,
    InputColumn,
)
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.resident.program_assembly import program_engine_of
from src.training.resident.resident_trainer import ResidentTrainer
from src.training.resident.step_composers import DojoOrderComposer, ReservedShares
from src.training.resident.step_spec import ShareSettings, StepMode, StepSettings
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MetricFixture,
    card_dojo,
    deck_dojo,
)
from tests.training.resident.contrastive_lesson_fakes import dojo_of
from tests.training.resident.resident_fakes import FakeDojo
from tests.training.resident.test_step_engines import DOJOS, SETTINGS, _Run


def _assembled(
    run: _Run,
    fixture: MetricFixture,
    dojos: Any = None,
    step: StepSettings = StepSettings(),
) -> Any:
    return program_engine_of(
        run.plan,
        run.model,
        run.dojos if dojos is None else dojos,
        run.planning,
        fixture.context.card_snapshots,
        step,
    )


def test_the_assembled_engine_trains_as_the_hand_built_one(tmp_path: Path) -> None:
    by_hand = _Run(MetricFixture(tmp_path / "hand"), DOJOS, None)
    fixture = MetricFixture(tmp_path / "assembled")
    assembled = _Run(fixture, DOJOS, by_hand)

    expected = by_hand.trained(by_hand.program_engine())
    actual = assembled.trained(_assembled(assembled, fixture))

    assert [r.step for r in actual] == [r.step for r in expected]
    for mine, theirs in zip(actual, expected, strict=True):
        for name, loss in theirs.per_dojo_validation_loss.items():
            got = mine.per_dojo_validation_loss[name]
            assert got.loss == pytest.approx(loss.loss, rel=1e-5, abs=1e-6), name


def _second_card_dojo(fixture: MetricFixture) -> MetricDojo:
    """card_dojo's shape under another name: its bank is card_dojo's."""
    frame = pd.DataFrame(
        {
            "uuid": [fixture.uuid(row) for row in range(13)],
            "v": [float(-r) for r in range(13)],
        }
    )
    declaration = fixture.declaration(
        "card_negated",
        frame,
        (InputColumn("card", CardColumn("uuid"), DropExample()),),
        FloatLabel("v"),
        ByCardTier(),
        "card",
    )
    return fixture.dojo(
        declaration, SingleCardShape("card"), frozenset({GameId.MTG}), None
    )


def test_banks_group_dojos_by_head_shape(tmp_path: Path) -> None:
    fixture = MetricFixture(tmp_path)
    builders = {
        "card": card_dojo,
        "card_negated": _second_card_dojo,
        "deck": deck_dojo,
        "single_card": lambda f: dojo_of(f, "single_card"),
    }
    run = _Run(fixture, builders, None)
    engine = _assembled(run, fixture)

    banks = list(engine._parts.banks)
    by_dojo = {dojo: bank for bank in banks for dojo in bank.dojos}
    assert set(by_dojo) == set(run.dojos)
    assert len(banks) == len({d.head_shape().name for d in run.dojos.values()})
    for name, dojo in run.dojos.items():
        assert by_dojo[name].shape == dojo.head_shape()
        assert engine.has_head(name) == (dojo.head() is not None)
    shared = by_dojo["card_value.mtg"]
    assert shared is by_dojo["card_negated.mtg"] and shared.head_count == 2
    feeds = engine._parts.feeds
    rows = {feeds[name]._head_index for name in ("card_value.mtg", "card_negated.mtg")}
    assert rows == {0, 1}


def test_every_split_sees_its_holdout_tiers(tmp_path: Path) -> None:
    fixture = MetricFixture(tmp_path)
    run = _Run(fixture, DOJOS, None)
    engine = _assembled(run, fixture)

    visible = engine._parts.feeder._visible
    holdout = run.plan.holdout
    for split in Split:
        snapshot = fixture.context.card_snapshots
        expected = np.concatenate(
            [
                snapshot[game].tier_mask(holdout, holdout.visible_tiers(split))
                for game in run.planning.planner.shapes.card_counts
            ]
        )
        assert visible[split].mask.tolist() == expected.tolist()


class TestRefusals:
    def test_a_dojo_without_lessons_is_refused(self, tmp_path: Path) -> None:
        fixture = MetricFixture(tmp_path)
        run = _Run(fixture, {"card": card_dojo}, None)
        dojos = dict(run.dojos) | {"fake": FakeDojo("fake", 4)}
        with pytest.raises(ValueError, match="writes no lessons"):
            _assembled(run, fixture, dojos)


def test_a_program_run_trains_through_the_trainer(tmp_path: Path) -> None:
    fixture = MetricFixture(tmp_path)
    run = _Run(fixture, DOJOS, None)
    trainer = ResidentTrainer(
        run.plan, run.parts(_assembled(run, fixture)), SETTINGS, None, []
    )
    trainer.run()


class TestComposers:
    def test_one_dojo_keeps_b_lessons_and_one_dojos_segments(
        self, tmp_path: Path
    ) -> None:
        fixture = MetricFixture(tmp_path)
        run = _Run(fixture, DOJOS, None)
        engine = _assembled(run, fixture)

        shape = engine._parts.feeder.device_set.shape
        assert isinstance(engine._parts.composer, DojoOrderComposer)
        assert not engine.mixes
        assert shape.max_segments == run.planning.max_segments
        assert {b.count for b in shape.lessons.values()} == {
            run.planning.limits.max_cards
        }
        assert engine._parts.feeder.scoring_set is engine._parts.feeder.device_set

    def test_reserved_shares_sizes_blocks_and_segments_for_the_mix(
        self, tmp_path: Path
    ) -> None:
        fixture = MetricFixture(tmp_path)
        run = _Run(fixture, DOJOS, None)
        settings = ShareSettings(draws_per_step=8, serve_limit=0, lesson_slack=1.0)
        engine = _assembled(run, fixture, step=StepSettings(settings))

        shape = engine._parts.feeder.device_set.shape
        chains = sum(len(dojo.chains().train) for dojo in run.dojos.values())
        assert isinstance(engine._parts.composer, ReservedShares)
        assert engine.mixes
        assert shape.max_segments == chains
        # Two dojos of one shape each, drawn alike: about half the step each
        max_cards = run.planning.limits.max_cards
        for budget in shape.lessons.values():
            assert budget.count < max_cards
        # Scoring steps keep their own shape: B lessons a block, one dojo's segments
        scoring = engine._parts.feeder.scoring_set.shape
        assert {b.count for b in scoring.lessons.values()} == {max_cards}
        assert scoring.max_segments == run.planning.max_segments

        # The single-card metric dojo serves from the step's cards
        feeds = engine._parts.feeds
        assert feeds["card_value.mtg"].serves("card_value.mtg")

        trainer = ResidentTrainer(run.plan, run.parts(engine), SETTINGS, None, [])
        trainer.run()

    def test_graph_mode_is_refused_off_a_gpu(self, tmp_path: Path) -> None:
        fixture = MetricFixture(tmp_path)
        run = _Run(fixture, DOJOS, None)
        step = StepSettings(ShareSettings(), StepMode.GRAPH)
        with pytest.raises(ValueError, match="GPU only"):
            _assembled(run, fixture, step=step)
