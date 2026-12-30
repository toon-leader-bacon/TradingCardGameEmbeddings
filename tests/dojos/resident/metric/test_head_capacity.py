"""Head capacities: the default rebuilds today's task MLP exactly, a
linear and a wider, deeper MLP build their own layers, and a dojo's head
takes its knobs' capacity, else the run's for its readout family."""

import dataclasses
from pathlib import Path
from types import MappingProxyType

import pytest
import torch
from torch import nn

from src.dojos.resident.metric.head_capacity import (
    DEFAULT_METRIC_HEADS,
    HeadCapacity,
    LinearCapacity,
    MetricHeadCapacities,
    MlpCapacity,
    ReadoutFamily,
    task_head_layers,
)
from src.dojos.resident.metric.readouts import readout_family_of
from src.dojos.tensor_tables.columns import (
    ClassLabel,
    FloatLabel,
    MultiHotLabel,
    PickIndexLabel,
)
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MetricFixture,
    card_dojo,
    class_pair_dojo,
)

SEED = 0


def _shapes(module: nn.Module) -> list[tuple[str, tuple[int, ...]]]:
    return [(name, tuple(p.shape)) for name, p in module.named_parameters()]


class TestCapacities:
    def test_the_default_is_today_s_mlp_exactly(self) -> None:
        torch.manual_seed(SEED)
        today = nn.Sequential(nn.Linear(12, 256), nn.GELU(), nn.Linear(256, 3))
        torch.manual_seed(SEED)
        head = MlpCapacity().task_head(12, 3)

        assert _shapes(head) == _shapes(today)
        for (_, mine), (_, theirs) in zip(
            head.named_parameters(), today.named_parameters()
        ):
            assert torch.equal(mine, theirs)
        assert isinstance(head[1], nn.GELU)

    def test_a_linear_head_is_one_linear(self) -> None:
        head = LinearCapacity().task_head(768, 3)

        assert _shapes(head) == [("0.weight", (3, 768)), ("0.bias", (3,))]

    def test_a_deeper_mlp_keeps_linears_at_even_places(self) -> None:
        head = MlpCapacity(512, depth=2).task_head(768, 1)

        assert len(head) == 5
        assert _shapes(head) == [
            ("0.weight", (512, 768)),
            ("0.bias", (512,)),
            ("2.weight", (512, 512)),
            ("2.bias", (512,)),
            ("4.weight", (1, 512)),
            ("4.bias", (1,)),
        ]

    @pytest.mark.parametrize("hidden, depth", [(0, 1), (256, 0), (-1, 2)])
    def test_an_empty_mlp_is_refused(self, hidden: int, depth: int) -> None:
        with pytest.raises(ValueError, match="hidden >= 1 and depth >= 1"):
            MlpCapacity(hidden, depth)

    @pytest.mark.parametrize("capacity", [LinearCapacity(), MlpCapacity()])
    def test_an_empty_size_is_refused(self, capacity: object) -> None:
        with pytest.raises(ValueError, match="sizes must be >= 1"):
            capacity.task_head(0, 3)  # type: ignore[attr-defined]


class TestMetricHeadCapacities:
    def test_a_family_s_override_wins_over_the_default(self) -> None:
        heads = MetricHeadCapacities(
            MlpCapacity(64), {ReadoutFamily.CLASS: LinearCapacity()}
        )

        assert heads.capacity_of(ReadoutFamily.CLASS) == LinearCapacity()
        assert heads.capacity_of(ReadoutFamily.OPTIONS) == MlpCapacity(64)

    def test_the_default_is_today_s_head_everywhere(self) -> None:
        for family in ReadoutFamily:
            assert DEFAULT_METRIC_HEADS.capacity_of(family) == MlpCapacity(256, 1)

    def test_overrides_are_read_only_copies(self) -> None:
        overrides = {ReadoutFamily.CLASS: LinearCapacity()}
        heads = MetricHeadCapacities(by_family=overrides)
        overrides[ReadoutFamily.REGRESSION] = LinearCapacity()

        assert isinstance(heads.by_family, MappingProxyType)
        assert ReadoutFamily.REGRESSION not in heads.by_family


class TestReadoutFamilies:
    @pytest.mark.parametrize(
        "label, family",
        [
            (FloatLabel("v"), ReadoutFamily.REGRESSION),
            (ClassLabel("c", ("a", "b")), ReadoutFamily.CLASS),
            (MultiHotLabel("m", ("a", "b")), ReadoutFamily.MULTI_LABEL),
            (PickIndexLabel("pick", "pack"), ReadoutFamily.OPTIONS),
        ],
    )
    def test_a_label_names_its_family(self, label: object, family: object) -> None:
        assert readout_family_of(label) == family  # type: ignore[arg-type]


class TestDojoHeads:
    @pytest.fixture
    def fixture(self, tmp_path: Path) -> MetricFixture:
        torch.manual_seed(SEED)
        return MetricFixture(tmp_path)

    def test_a_default_dojo_builds_today_s_head(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        head = dojo.head()
        assert head is not None
        dim = fixture.context.embedding_dim

        mlp = [(n, s) for n, s in _shapes(head) if n.startswith("readout.mlp")]

        assert mlp == [
            ("readout.mlp.0.weight", (256, dim)),
            ("readout.mlp.0.bias", (256,)),
            ("readout.mlp.2.weight", (1, 256)),
            ("readout.mlp.2.bias", (1,)),
        ]

    def test_a_dojo_s_own_head_wins_over_the_run_s(
        self, fixture: MetricFixture
    ) -> None:
        fixture.context = dataclasses.replace(
            fixture.context, metric_heads=MetricHeadCapacities(MlpCapacity(32))
        )

        own = card_dojo(fixture, head=LinearCapacity())
        run = card_dojo(fixture)

        own_names = [n for n, _ in own.head_shape().parameters]
        assert "readout.mlp.0.weight" in own_names
        assert "readout.mlp.2.weight" not in own_names
        assert ("readout.mlp.0.weight", (32, fixture.context.embedding_dim)) in (
            run.head_shape().parameters
        )

    def test_capacities_split_head_shapes(self, fixture: MetricFixture) -> None:
        shapes = {
            card_dojo(fixture, head=capacity).head_shape()
            for capacity in (LinearCapacity(), MlpCapacity(), MlpCapacity(512))
        }

        assert len(shapes) == 3

    def test_the_run_s_family_override_reaches_its_family_only(
        self, fixture: MetricFixture
    ) -> None:
        heads = MetricHeadCapacities(by_family={ReadoutFamily.CLASS: LinearCapacity()})
        fixture.context = dataclasses.replace(fixture.context, metric_heads=heads)

        classes = [n for n, _ in class_pair_dojo(fixture).head_shape().parameters]
        regression = [n for n, _ in card_dojo(fixture).head_shape().parameters]

        assert "readout.mlp.2.weight" not in classes
        assert "readout.mlp.2.weight" in regression


class TestTaskHeadLayers:
    """task_head_layers: the one reader of a task head's layout."""

    @staticmethod
    def _names(capacity: HeadCapacity) -> list[str]:
        head = nn.Module()
        head.mlp = capacity.task_head(8, 3)
        return [name for name, _ in head.named_parameters(prefix="readout")]

    def test_each_capacity_reads_back_its_linears(self) -> None:
        assert task_head_layers(self._names(LinearCapacity()), "readout.mlp") == (0,)
        assert task_head_layers(self._names(MlpCapacity()), "readout.mlp") == (0, 2)
        assert task_head_layers(
            self._names(MlpCapacity(4, depth=3)), "readout.mlp"
        ) == (0, 2, 4, 6)

    def test_other_prefixes_are_ignored(self) -> None:
        names = self._names(MlpCapacity()) + ["readout.skip_mlp.0.weight"]
        assert task_head_layers(names, "readout.mlp") == (0, 2)

    def test_nothing_under_the_prefix_is_a_key_error(self) -> None:
        with pytest.raises(KeyError):
            task_head_layers(["readout.skip_mlp.0.weight"], "readout.mlp")

    @pytest.mark.parametrize(
        "names",
        [
            [
                "readout.mlp.0.weight",
                "readout.mlp.0.bias",
                "readout.mlp.4.weight",
                "readout.mlp.4.bias",
            ],
            ["readout.mlp.1.weight", "readout.mlp.1.bias"],
            ["readout.mlp.0.weight"],
            ["readout.mlp.0.weight", "readout.mlp.0.bias", "readout.mlp.1.weight"],
        ],
        ids=["gap", "odd index", "no bias", "a layer between"],
    )
    def test_another_layout_is_refused(self, names: list[str]) -> None:
        with pytest.raises(ValueError, match="not Linears"):
            task_head_layers(names, "readout.mlp")
