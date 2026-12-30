"""Unit tests for the metric dojo's parts: readouts, label flips, input
expansion, specs and parsing, and the shared pieces they use."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as functional

from src.dojos.loss.loss_calibration import (
    best_constant_huber_loss,
    best_constant_huber_location,
)
from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.resident.head_reset_policy import NeverReset
from src.dojos.resident.metric.example_inputs import GameView, card_lists, joined_lists
from src.dojos.resident.metric.example_shapes import (
    DeckShape,
    LabelFlip,
    SingleCardShape,
)
from src.dojos.resident.metric.head_capacity import MlpCapacity
from src.dojos.resident.metric.metric_reductions import OptionInputs
from src.dojos.resident.metric.metric_recipes import MetricRecipe
from src.dojos.resident.metric.metric_specs import MetricDojoSpec
from src.dojos.resident.metric.metric_task import LabelTensors
from src.dojos.resident.metric.readouts import (
    ClassReadout,
    OptionChoiceReadout,
    RegressionReadout,
    TrainLabels,
)
from src.dojos.resident.planned_dojo import DrafterView
from src.dojos.tensor_tables.columns import (
    ByCardTier,
    CardColumn,
    DeckColumn,
    DropExample,
    FloatLabel,
    InputColumn,
    Placeholder,
)
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.input_tables import (
    CardListInputTable,
    DeckInputTable,
    ExampleLabels,
)
from src.dojos.tensor_tables.metric_declaration import (
    MetricDeclaration,
    MetricSourceSpec,
)
from src.dojos.tensor_tables.split_tables import LabelStatistics
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.metric_dojo_parsing import parse_metric_dojo
from src.training.config_parsing.resident_dojo_parsing import DojoEntry
from src.training.resident.dojo_catalog import resident_dojo_kinds
from tests.dojos.resident.contrastive.contrastive_fakes import build_context

SOURCE = MetricSourceSpec(Path("m.parquet"), GameId.MTG)
CARD_RECIPE = MetricRecipe(
    MetricDeclaration(
        "card_value",
        SOURCE,
        (InputColumn("card", CardColumn("uuid"), DropExample()),),
        FloatLabel("v"),
        ByCardTier(),
        "card",
    ),
    SingleCardShape("card"),
)


def _train(values: list[float], kind: RegressionLossKind) -> TrainLabels:
    array = np.array(values, dtype=np.float32)
    statistics = LabelStatistics(
        len(array), float(array.mean()), float(array.std()), None
    )
    return TrainLabels(ExampleLabels(array, None), statistics, kind)


class TestReadouts:
    def test_a_regression_baseline_is_the_best_constant(self) -> None:
        values = [0.0, 1.0, 2.0, 10.0]
        mse = RegressionReadout(
            4, MlpCapacity(3), _train(values, RegressionLossKind.MSE)
        )
        huber = RegressionReadout(
            4, MlpCapacity(3), _train(values, RegressionLossKind.HUBER)
        )
        labels = LabelTensors(torch.tensor(values), None)

        assert mse.loss(torch.zeros(4, 4), labels).baseline.item() == pytest.approx(1.0)
        z = ((np.array(values) - np.mean(values)) / np.std(values)).tolist()
        expected = best_constant_huber_loss(z, 1.345)
        assert huber.loss(torch.zeros(4, 4), labels).baseline.item() == pytest.approx(
            expected
        )

    def test_a_constant_label_is_refused(self) -> None:
        with pytest.raises(ValueError, match="varies"):
            RegressionReadout(
                4, MlpCapacity(3), _train([2.0, 2.0], RegressionLossKind.MSE)
            )

    def test_a_class_baseline_is_the_smoothed_prior(self) -> None:
        train = TrainLabels(
            ExampleLabels(np.array([0, 0, 1]), None),
            LabelStatistics(3, None, None, None),
            RegressionLossKind.MSE,
        )
        readout = ClassReadout(4, MlpCapacity(3), 2, train)

        loss = readout.loss(torch.zeros(2, 4), LabelTensors(torch.tensor([0, 1]), None))

        # Smoothed counts 3 and 2 of 5
        assert loss.baseline.item() == pytest.approx(-(np.log(0.6) + np.log(0.4)) / 2)

    def test_option_choice_is_cross_entropy_over_each_examples_choices(self) -> None:
        readout = OptionChoiceReadout(2, 2, MlpCapacity(3), can_skip=True)
        options = torch.randn(5, 2)
        inputs = OptionInputs(
            options,
            torch.tensor([0, 0, 0, 1, 1]),
            torch.ones(5, dtype=torch.bool),
            torch.randn(2, 2),
        )
        labels = LabelTensors(torch.tensor([1, 2]), None)

        loss = readout.loss(inputs, labels)

        assert readout.skip_mlp is not None
        option_logits = readout.option_mlp(options).squeeze(-1)
        skip_logits = readout.skip_mlp(inputs.skips).squeeze(-1)
        first = torch.cat([option_logits[:3], skip_logits[:1]])
        second = torch.cat([option_logits[3:], skip_logits[1:]])
        expected = (
            functional.cross_entropy(first[None], torch.tensor([1]))
            + functional.cross_entropy(second[None], torch.tensor([2]))
        ) / 2
        assert loss.value.item() == pytest.approx(expected.item(), rel=1e-5)
        assert loss.baseline.item() == pytest.approx((np.log(4) + np.log(3)) / 2)

    def test_option_choice_ignores_the_context_units(self) -> None:
        torch.manual_seed(0)
        readout = OptionChoiceReadout(2, 2, MlpCapacity(3), can_skip=True)
        # Example 0: options at 0-2, context at 3; example 1: options 4-5, context 6
        units = torch.randn(7, 2)
        is_option = torch.tensor([True, True, True, False, True, True, False])
        owners = torch.tensor([0, 0, 0, 0, 1, 1, 1])
        skips = torch.randn(2, 2)
        labels = LabelTensors(torch.tensor([2, 2]), None)

        loss = readout.loss(OptionInputs(units, owners, is_option, skips), labels)

        # The same as the options alone
        alone = readout.loss(
            OptionInputs(
                units[is_option],
                owners[is_option],
                torch.ones(5, dtype=torch.bool),
                skips,
            ),
            labels,
        )
        assert loss.value.item() == pytest.approx(alone.value.item(), rel=1e-6)
        assert loss.baseline.item() == pytest.approx((np.log(4) + np.log(3)) / 2)

    def test_label_flips(self) -> None:
        swapped = torch.tensor([True, False])
        assert LabelFlip.COMPLEMENT.flipped(
            torch.tensor([0.25, 0.25]), swapped
        ).tolist() == [
            0.75,
            0.25,
        ]
        assert LabelFlip.NEGATE.flipped(torch.tensor([2.0, 2.0]), swapped).tolist() == [
            -2.0,
            2.0,
        ]
        assert LabelFlip.SWAP_CLASSES.flipped(
            torch.tensor([0, 0]), swapped
        ).tolist() == [1, 0]

    def test_the_huber_location_of_a_symmetric_sample_is_its_centre(self) -> None:
        assert best_constant_huber_location([-1.0, 1.0], 1.345) == pytest.approx(0.0)


class TestInputs:
    def test_a_deck_drops_its_excluded_card_and_appends_its_extras(
        self, tmp_path: Path
    ) -> None:
        context = build_context(tmp_path)
        table = context.deck_tables.table_of(DeckSourceId.main(GameId.MTG))
        view = GameView(Split.TRAIN, 5, {"deck": table})
        column = InputColumn("deck", DeckColumn("d", excluding="card"), Placeholder())
        extra = CardListInputTable(
            np.array([12], dtype=np.int32), np.array([0, 1]), None
        )
        decks = DeckInputTable(np.array([0]), np.array([9], dtype=np.int32), extra)

        lists = card_lists(column, decks, view)

        # Deck 0 is [3, 9, 10, 11]: 9 excluded, 12 appended, copies kept
        assert lists.card_rows.tolist() == [3, 10, 11, 12]
        assert lists.copies is not None and lists.copies.tolist()[-1] == 1.0

    def test_joined_lists_interleave_by_example(self) -> None:
        first = CardListInputTable(np.array([1, 2, 3]), np.array([0, 1, 3]), None)
        second = CardListInputTable(np.array([7, 8]), np.array([0, 2, 2]), None)

        joined = joined_lists([first, second])

        assert joined.card_rows.tolist() == [1, 7, 8, 2, 3]
        assert joined.offsets.tolist() == [0, 3, 5]


class TestSpecs:
    def test_a_single_game_metric_reads_its_own_game(self) -> None:
        with pytest.raises(ValueError, match="mtg's"):
            MetricDojoSpec(
                "x", CARD_RECIPE, frozenset({GameId.GUNDAM}), None, NeverReset()
            )

    def test_a_shape_must_fit_its_declaration(self) -> None:
        with pytest.raises(ValueError, match="DeckColumn"):
            MetricRecipe(CARD_RECIPE.declaration, DeckShape("card"))

    def test_the_parser_reads_the_knobs(self) -> None:
        raw = {"head": {"kind": "mlp", "hidden": 16}, "pooling": "attention"}
        section = ConfigSection(raw, "dojos[0]")
        entry = DojoEntry("card_value.mtg", None, NeverReset())

        spec = parse_metric_dojo(section, entry, CARD_RECIPE)

        assert spec.games == frozenset({GameId.MTG})
        assert spec.knobs.head == MlpCapacity(16)
        assert spec.knobs.pooling.value == "attention"

    def test_the_parser_leaves_the_head_to_the_run_by_default(self) -> None:
        entry = DojoEntry("card_value.mtg", None, NeverReset())

        spec = parse_metric_dojo(ConfigSection({}, "dojos[0]"), entry, CARD_RECIPE)

        assert spec.knobs.head is None

    def test_the_retired_hidden_key_names_its_replacement(self) -> None:
        section = ConfigSection({"hidden": 16}, "dojos[0]")
        entry = DojoEntry("card_value.mtg", None, NeverReset())

        with pytest.raises(ValueError, match=r"dojos\[0\]\.hidden is retired.*head:"):
            parse_metric_dojo(section, entry, CARD_RECIPE)

    def test_metric_kinds_never_reuse_contrastive_ones(self) -> None:
        with pytest.raises(ValueError, match="reuse"):
            resident_dojo_kinds({"decks.single_card": lambda section, entry: None})  # type: ignore


class TestScoringIds:
    def test_scoring_requests_need_a_scoring_split(self) -> None:
        view = DrafterView({split: None for split in Split})
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="pass_examples"):
            view.scoring_ids(Split.TEST, 3, 0, rng)
        with pytest.raises(ValueError, match="not TRAIN"):
            view.scoring_ids(Split.TRAIN, 3, 10, rng)

    def test_a_pass_is_a_permutation_cut(self) -> None:
        view = DrafterView({Split.TEST: np.array([2, 5, 7]), Split.VALIDATION: None})
        rng = np.random.default_rng(0)

        cut = view.scoring_ids(Split.TEST, 9, 2, rng)
        whole = view.scoring_ids(Split.VALIDATION, 4, 10, rng)

        assert len(cut) == 2 and set(cut.tolist()) <= {2, 5, 7}
        assert sorted(whole.tolist()) == [0, 1, 2, 3]
        assert len(view.scoring_ids(Split.VALIDATION, 0, 5, rng)) == 0
