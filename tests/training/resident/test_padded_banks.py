"""Padded head banks (src/dojos/resident/metric/padded_heads.py) grade
every dojo as its own bank does: the same loss, baseline, embedding
gradient and head gradient (the padding none); the parity config's 18
banks become 11; assembly under `step: pad_head_banks` trains as
without it."""

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest
import torch
from torch import Tensor, nn

from src.dojos.resident.card_examples import ServedPicks
from src.dojos.resident.example_feed import DrafterFeed, FeedWindow, LessonWriter
from src.dojos.resident.grader_registry import grader_of
from src.dojos.resident.head_banks import HeadBank, corner_padded
from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.dojos.resident.metric.example_shapes import SingleCardShape
from src.dojos.resident.metric.head_capacity import (
    HeadCapacity,
    LinearCapacity,
    MlpCapacity,
)
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.metric.metric_graders import PADDED_SETTING
from src.dojos.resident.metric.padded_heads import (
    HeadPadding,
    head_paddings,
    padded_bank,
)
from src.dojos.resident.metric.padded_lessons import (
    PaddedCardServer,
    PaddedLessonWriter,
)
from src.dojos.tensor_tables.columns import (
    ByCardTier,
    CardColumn,
    ClassLabel,
    DropExample,
    InputColumn,
)
from src.training.resident.program_assembly import program_engine_of
from src.training.resident.step_spec import (
    DojoOrderSettings,
    ShareSettings,
    StepSettings,
)
from src.utils.step_planning.step_input import StepInput
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MetricFixture,
    card_dojo,
    embeddings,
    masked_vector_dojo,
)
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.resident_fakes import (
    one_dojo_parts,
    step_shape_of,
    train_builder,
)
from tests.training.resident.test_step_engines import _Run

BUDGET = 64
SEED = 0
LEARNING_RATES = (0.0, 0.0)
Build = Callable[[MetricFixture], MetricDojo]


def _class_dojo(classes: int, head: HeadCapacity | None = None) -> Build:
    """A builder of a single-card class dojo of classes classes (each MTG
    card's class its row modulo classes), its task head of capacity head
    (None: the run's)."""

    def build(fixture: MetricFixture) -> MetricDojo:
        names = tuple(f"c{index}" for index in range(classes))
        frame = pd.DataFrame(
            {
                "uuid": [fixture.uuid(row) for row in range(13)],
                "c": [names[row % classes] for row in range(13)],
            }
        )
        declaration = fixture.declaration(
            f"card_class{classes}",
            frame,
            (InputColumn("card", CardColumn("uuid"), DropExample()),),
            ClassLabel("c", names),
            ByCardTier(),
            "card",
        )
        return fixture.dojo(declaration, SingleCardShape("card"), head=head)

    return build


# (the dojo graded, its bank partner): narrow and widest of each family
PAIRS: dict[str, tuple[Build, Build]] = {
    "class_narrow": (_class_dojo(3), _class_dojo(5)),
    "class_widest": (_class_dojo(5), _class_dojo(3)),
    "class_linear": (
        _class_dojo(3, LinearCapacity()),
        _class_dojo(5, LinearCapacity()),
    ),
    "class_deep": (
        _class_dojo(3, MlpCapacity(16, 2)),
        _class_dojo(5, MlpCapacity(16, 2)),
    ),
    "regression": (card_dojo, masked_vector_dojo),
    "masked_vector": (masked_vector_dojo, card_dojo),
}


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


def _pair(fixture: MetricFixture, kind: str) -> tuple[MetricDojo, MetricDojo]:
    build, build_partner = PAIRS[kind]
    return build(fixture), build_partner(fixture)


def _paddings(*dojos: MetricDojo) -> dict[str, HeadPadding]:
    return head_paddings({dojo.name: dojo.head_shape() for dojo in dojos})


def _heads(*dojos: MetricDojo) -> dict[str, nn.Module]:
    result: dict[str, nn.Module] = {}
    for dojo in dojos:
        head = dojo.head()
        assert head is not None
        result[dojo.name] = head
    return result


def _graded(
    fixture: MetricFixture,
    dojo: MetricDojo,
    writer: LessonWriter[Any],
    bank: HeadBank,
) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
    """One TRAIN step of dojo's lessons through writer, graded over bank
    at the dojo's row: (value, baseline, embedding gradient, each bank
    parameter's gradient)."""
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
    row = bank.head_index(dojo.name)
    feed: DrafterFeed[Any, Any] = DrafterFeed(dojo.name, drafter, writer, row)
    feed.on_window(FeedWindow(1, {dojo.name: dojo.drafter_view()}))
    shape = writer.head_shape
    step_shape = step_shape_of(
        parts, {shape.name: shape.budget(parts.limits.max_cards, writer.reads)}
    )
    target = StepInput.allocate(step_shape, CPU, pinned=False)
    builder = train_builder(parts.planner, target)
    feed.draw(dojo.name, builder, 10**6, np.random.SeedSequence((SEED, 0)))
    feed.advance(builder.finish(LEARNING_RATES))

    rows = embeddings(BUDGET, seed=0)
    tallies = grader_of(shape).grade(
        bank, target.lessons[shape.name], rows, target.batch
    )
    names = [name for name, _ in bank.shape.parameters]
    parameters = [bank.parameter_of(name) for name in names]
    gradients = torch.autograd.grad(tallies.values[row], [rows, *parameters])
    assert bool(tallies.finite.all())
    return (
        tallies.values[row],
        tallies.baselines[row],
        gradients[0],
        dict(zip(names, gradients[1:], strict=True)),
    )


@pytest.mark.parametrize("kind", list(PAIRS))
def test_a_padded_bank_grades_as_the_dojo_s_own(
    fixture: MetricFixture, kind: str
) -> None:
    dojo, partner = _pair(fixture, kind)
    head, partner_head = dojo.head(), partner.head()
    assert head is not None and partner_head is not None
    paddings = _paddings(dojo, partner)
    padding = paddings[dojo.name]
    own_bank = HeadBank.of_heads(dojo.head_shape(), {dojo.name: head})
    bank = padded_bank(
        padding.bank, {partner.name: partner_head, dojo.name: head}, paddings
    )

    own = _graded(fixture, dojo, dojo.lesson_writer(ScopeNumbering()), own_bank)
    padded_writer = PaddedLessonWriter(dojo.lesson_writer(ScopeNumbering()), padding)
    padded = _graded(fixture, dojo, padded_writer, bank)

    # Bit-equal on CPU (the merged matmuls happen to round alike here; the
    # contract is equal up to float rounding)
    torch.testing.assert_close(padded[0], own[0], rtol=0, atol=0)
    torch.testing.assert_close(padded[1], own[1], rtol=0, atol=0)
    torch.testing.assert_close(padded[2], own[2], rtol=0, atol=0)
    for name, gradient in own[3].items():
        mine = padded[3][name]
        corner = tuple(slice(0, size) for size in gradient.shape[1:])
        torch.testing.assert_close(mine[1][corner], gradient[0], rtol=0, atol=0)
        # The padding and the partner's row get nothing
        rest = mine[1].clone()
        rest[corner] = 0.0
        assert not rest.any(), name
        assert not mine[0].any(), name


class TestParityShapes:
    """The parity config's 18 head shapes (its "lesson budgets" log line)."""

    def test_eighteen_banks_become_eleven(self) -> None:
        shapes = {f"dojo{index}": _shape_of(name) for index, name in enumerate(PARITY)}

        paddings = head_paddings(shapes)

        banks = {
            (paddings[dojo].bank if dojo in paddings else shape).name
            for dojo, shape in shapes.items()
        }
        assert len(set(PARITY)) == 18 and len(banks) == 11
        classes = [name for name in banks if name.startswith("ClassReadout")]
        assert len(classes) == 1 and "readout.mlp.2.weight:17x256" in classes[0]
        assert "width=padded" in classes[0]
        masked = [name for name in banks if name.startswith("MaskedVectorReadout")]
        assert masked == [PARITY[13]]
        assert not any(name.startswith("RegressionReadout") for name in banks)

    def test_a_huber_regression_keeps_its_own_bank(self) -> None:
        huber = _shape_of(PARITY[17].replace("loss=mse", "loss=huber"))
        shapes = {"huber": huber, "vector": _shape_of(PARITY[13])}

        assert head_paddings(shapes) == {}

    def test_a_family_of_one_shape_is_left_alone(self) -> None:
        shapes = {"a": _shape_of(PARITY[0]), "b": _shape_of(PARITY[0])}

        assert head_paddings(shapes) == {}

    def test_linear_heads_pad_their_one_layer(self) -> None:
        linear = "readout.mlp.0.weight:{w}x256|readout.mlp.0.bias:{w}"
        regression = (
            "RegressionReadout|CardReduction|"
            + linear.format(w=1)
            + "|loss=mse|answer::float32|"
        )
        vector = (
            "MaskedVectorReadout|CardReduction|"
            + linear.format(w=48)
            + "|answer:48:float32|"
        )
        shapes = {"r": _shape_of(regression), "v": _shape_of(vector)}

        paddings = head_paddings(shapes)

        assert paddings["r"].bank == shapes["v"] and paddings["r"].width == 48

    def test_another_hidden_width_is_another_bank(self) -> None:
        wide = PARITY[0].replace("0.weight:256x256", "0.weight:512x256")
        wide = wide.replace("0.bias:256", "0.bias:512").replace("10x256", "10x512")
        shapes = {"a": _shape_of(PARITY[1]), "b": _shape_of(wide)}

        assert head_paddings(shapes) == {}


class TestPadding:
    def test_a_regression_s_answers_sit_in_column_zero(
        self, fixture: MetricFixture
    ) -> None:
        regression, vector = card_dojo(fixture), masked_vector_dojo(fixture)
        padding = _paddings(regression, vector)[regression.name]

        answers = padding.padded_answers(np.array([1.5, 2.0], dtype=np.float32))

        assert answers.shape == (2, 3) and answers.dtype == np.float32
        assert answers[:, 0].tolist() == [1.5, 2.0]
        assert np.isnan(answers[:, 1:]).all()

    def test_a_regression_s_constants_are_column_zero(
        self, fixture: MetricFixture
    ) -> None:
        regression, vector = card_dojo(fixture), masked_vector_dojo(fixture)
        head = regression.head()
        assert head is not None
        padding = _paddings(regression, vector)[regression.name]

        constants = padding.padded_constants(head)

        assert set(constants) == {"readout.means", "readout.stds"}
        buffers = dict(head.named_buffers())
        assert constants["readout.means"].tolist() == [
            float(buffers["readout.mean"]),
            0.0,
            0.0,
        ]
        assert constants["readout.stds"].tolist()[1:] == [1.0, 1.0]

    def test_a_class_bank_holds_each_head_s_count(self, fixture: MetricFixture) -> None:
        narrow, wide = _class_dojo(3)(fixture), _class_dojo(5)(fixture)
        paddings = _paddings(narrow, wide)
        heads = _heads(narrow, wide)

        bank = padded_bank(paddings[narrow.name].bank, heads, paddings)

        assert PADDED_SETTING in bank.shape.settings
        assert bank.constant_of("readout.classes").tolist() == [3, 5]
        weight = bank.parameter_of("readout.mlp.2.weight")
        assert weight.shape[1:] == (5, 256) and not weight[0, 3:].any()

    def test_a_reset_redraws_as_the_own_bank_and_keeps_padding_zero(
        self, fixture: MetricFixture
    ) -> None:
        narrow, wide = _class_dojo(3)(fixture), _class_dojo(5)(fixture)
        paddings = _paddings(narrow, wide)
        heads = _heads(narrow, wide)
        bank = padded_bank(paddings[narrow.name].bank, heads, paddings)
        own = HeadBank.of_heads(narrow.head_shape(), {narrow.name: heads[narrow.name]})

        torch.manual_seed(7)
        bank.reset_head(narrow.name)
        torch.manual_seed(7)
        own.reset_head(narrow.name)

        for name, shape in narrow.head_shape().parameters:
            mine, theirs = bank.parameter_of(name)[0], own.parameter_of(name)[0]
            corner = tuple(slice(0, size) for size in shape)
            assert torch.equal(mine[corner], theirs), name
        assert not bank.parameter_of("readout.mlp.2.weight")[0, 3:].any()

    def test_a_writer_or_server_of_another_shape_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        narrow, wide = _class_dojo(3)(fixture), _class_dojo(5)(fixture)
        padding = _paddings(narrow, wide)[narrow.name]
        server = wide.card_server()
        assert server is not None

        with pytest.raises(ValueError, match="pads from"):
            PaddedLessonWriter(wide.lesson_writer(ScopeNumbering()), padding)
        with pytest.raises(ValueError, match="pads from"):
            PaddedCardServer(server, padding)

    def test_a_padded_server_pads_its_answers(self, fixture: MetricFixture) -> None:
        regression, vector = card_dojo(fixture), masked_vector_dojo(fixture)
        padding = _paddings(regression, vector)[regression.name]
        inner = regression.card_server()
        assert inner is not None

        server = PaddedCardServer(inner, padding)
        parts = one_dojo_parts(fixture, regression, BUDGET)
        bank = padding.bank
        step = step_shape_of(parts, {bank.name: bank.budget(4, 1)})
        picks = ServedPicks(np.array([0, 2]), np.array([5, 7], dtype=np.int32))
        rows = server.served_lessons(picks, step, 1)

        assert server.head_shape == bank
        assert rows.answers.shape == (2, 3) and rows.reads[:, 0].tolist() == [5, 7]
        assert not np.isnan(rows.answers[:, 0]).any()
        assert np.isnan(rows.answers[:, 1:]).all()

    def test_corner_padded_refuses_a_smaller_shape(self) -> None:
        assert corner_padded(torch.ones(2), (3,), 0.5).tolist() == [1.0, 1.0, 0.5]
        with pytest.raises(ValueError, match="does not fit"):
            corner_padded(torch.ones(3), (2,), 0.0)


class TestAssembly:
    BUILDERS: dict[str, Build] = {
        "regression": card_dojo,
        "vector": masked_vector_dojo,
        "class3": _class_dojo(3),
        "class5": _class_dojo(5),
    }

    def _engine(
        self, run: _Run, fixture: MetricFixture, composer: Any, padded: bool
    ) -> Any:
        return program_engine_of(
            run.plan,
            run.model,
            run.dojos,
            run.planning,
            fixture.context.card_snapshots,
            StepSettings(composer, pad_head_banks=padded),
        )

    # One dojo a step; mixed steps that serve from the step's cards; mixed
    # steps whose blocks fill (the members' quotas bind)
    @pytest.mark.parametrize(
        "composer",
        [
            DojoOrderSettings(),
            ShareSettings(),
            ShareSettings(draws_per_step=4, serve_limit=3, lesson_slack=1.0),
        ],
    )
    def test_padding_merges_banks_and_trains_alike(
        self, tmp_path: Path, composer: Any
    ) -> None:
        plain_fixture = MetricFixture(tmp_path / "plain")
        plain = _Run(plain_fixture, self.BUILDERS, None)
        fixture = MetricFixture(tmp_path / "padded")
        padded = _Run(fixture, self.BUILDERS, plain)
        plain_engine = self._engine(plain, plain_fixture, composer, False)
        padded_engine = self._engine(padded, fixture, composer, True)

        assert len(list(plain_engine._parts.banks)) == 4
        assert len(list(padded_engine._parts.banks)) == 2

        expected = plain.trained(plain_engine)
        actual = padded.trained(padded_engine)
        assert [r.step for r in actual] == [r.step for r in expected]
        assert expected and all(
            len(r.per_dojo_validation_loss) == len(self.BUILDERS) for r in expected
        )
        for mine, theirs in zip(actual, expected, strict=True):
            for name, loss in theirs.per_dojo_validation_loss.items():
                got = mine.per_dojo_validation_loss[name]
                # Equal up to float rounding (mixed steps round apart)
                assert got.loss == pytest.approx(loss.loss, rel=1e-5, abs=1e-6), name

    def test_a_merged_block_holds_its_members_budgets_as_quotas(
        self, tmp_path: Path
    ) -> None:
        plain_fixture = MetricFixture(tmp_path / "plain")
        plain = _Run(plain_fixture, self.BUILDERS, None)
        fixture = MetricFixture(tmp_path / "padded")
        padded = _Run(fixture, self.BUILDERS, plain)
        composer = ShareSettings(draws_per_step=4, serve_limit=3, lesson_slack=1.0)
        plain_shape = self._engine(
            plain, plain_fixture, composer, False
        )._parts.feeder.device_set.shape
        engine = self._engine(padded, fixture, composer, True)
        shape = engine._parts.feeder.device_set.shape

        # Each member's quota is its unmerged block; a block is their sum
        assert set(shape.quotas) == set(plain_shape.lessons)
        blocks: dict[str, int] = {}
        for member, quota in shape.quotas.items():
            assert quota.count == plain_shape.lessons[member].count
            blocks[quota.block] = blocks.get(quota.block, 0) + quota.count
        assert {n: b.count for n, b in shape.lessons.items()} == blocks
        # Scoring steps keep B lessons a block and no quotas
        assert not engine._parts.feeder.scoring_set.shape.quotas


def _shape_of(name: str) -> HeadShape:
    """A HeadShape from its name (HeadShape.name's layout)."""
    parts = name.split("|")
    grader, reduction, middle, scoped = parts[0], parts[1], parts[2:-1], parts[-1]
    parameters: list[tuple[str, tuple[int, ...]]] = []
    settings: list[tuple[str, str]] = []
    answer: tuple[tuple[int, ...], torch.dtype] = ((), torch.float32)
    for part in middle:
        if part.startswith("answer:"):
            _, dims, dtype = part.split(":")
            answer = (_dims_of(dims), getattr(torch, dtype))
        elif "=" in part:
            key, value = part.split("=")
            settings.append((key, value))
        else:
            key, dims = part.split(":")
            parameters.append((key, _dims_of(dims)))
    return HeadShape(
        grader,
        reduction,
        tuple(parameters),
        tuple(settings),
        answer[0],
        answer[1],
        scoped == "scoped",
    )


def _dims_of(text: str) -> tuple[int, ...]:
    return tuple(int(d) for d in text.split("x")) if text else ()


_MLP = (
    "readout.mlp.0.weight:256x256|readout.mlp.0.bias:256|"
    "readout.mlp.2.weight:{w}x256|readout.mlp.2.bias:{w}"
)
_CLASS = "ClassReadout|CardReduction|" + _MLP + "|answer::int64|"

# The parity config's head shapes (2026-12-29 parity runs' log), in its order
PARITY: tuple[str, ...] = (
    *(_CLASS.format(w=w) for w in (10, 14, 16, 17, 3, 5, 9)),
    "InfoNceObjective|CardInContextsLayout|answer:2:float32|scoped",
    "InfoNceObjective|CrossSliceCardLayout|answer:4:float32|scoped",
    "InfoNceObjective|MissingCardLayout|answer:2:float32|scoped",
    "InfoNceObjective|SingleCardStyle|positives=clique|answer:2:float32|scoped",
    "InfoNceObjective|SingleCardStyle|positives=star|answer:2:float32|scoped",
    "InfoNceObjective|SliceMatchLayout|answer:2:int64|scoped",
    "MaskedVectorReadout|CardReduction|" + _MLP.format(w=48) + "|answer:48:float32|",
    "MultiLabelReadout|CardReduction|" + _MLP.format(w=12) + "|answer:12:float32|",
    "OddOneOutStyle|OddOneOutStyle|answer::int64|",
    "OptionChoiceReadout|OptionsReduction|reduction.pool.empty:256|"
    "readout.option_mlp.0.weight:256x768|readout.option_mlp.0.bias:256|"
    "readout.option_mlp.2.weight:1x256|readout.option_mlp.2.bias:1|answer::int64|",
    "RegressionReadout|CardReduction|"
    + _MLP.format(w=1)
    + "|loss=mse|answer::float32|",
)
