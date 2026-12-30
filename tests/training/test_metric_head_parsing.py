"""The `metric_heads:` section and a capacity's `{kind: ...}` mapping."""

import pytest

from src.dojos.resident.metric.head_capacity import (
    DEFAULT_CAPACITY,
    LinearCapacity,
    MlpCapacity,
    ReadoutFamily,
)
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.metric_head_parsing import (
    parse_head_capacity,
    parse_metric_heads,
)

WHERE = "config.metric_heads"


class TestHeadCapacity:
    def test_a_linear_head(self) -> None:
        section = ConfigSection({"kind": "linear"}, "head")

        assert parse_head_capacity(section) == LinearCapacity()

    def test_an_mlp_s_keys_are_optional(self) -> None:
        bare = ConfigSection({"kind": "mlp"}, "head")
        wide = ConfigSection({"kind": "mlp", "hidden": 1024, "depth": 2}, "head")

        assert parse_head_capacity(bare) == MlpCapacity(256, 1)
        assert parse_head_capacity(wide) == MlpCapacity(1024, 2)

    def test_a_linear_head_takes_no_width(self) -> None:
        section = ConfigSection({"kind": "linear", "hidden": 8}, "head")

        with pytest.raises(ValueError, match=r"head\.hidden"):
            parse_head_capacity(section)

    def test_an_unknown_kind_lists_the_kinds(self) -> None:
        section = ConfigSection({"kind": "wide"}, "head")

        with pytest.raises(ValueError, match=r"\['linear', 'mlp'\]"):
            parse_head_capacity(section)

    def test_a_bad_depth_names_its_location(self) -> None:
        section = ConfigSection({"kind": "mlp", "depth": 0}, "head")

        with pytest.raises(ValueError, match="^head: .*depth >= 1"):
            parse_head_capacity(section)


class TestMetricHeads:
    def test_no_section_is_today_s_heads(self) -> None:
        heads = parse_metric_heads(ConfigSection({}, WHERE))

        assert heads.default == DEFAULT_CAPACITY and not heads.by_family

    def test_a_default_and_family_overrides(self) -> None:
        raw = {
            "default": {"kind": "mlp", "hidden": 512},
            "class": {"kind": "linear"},
            "options": {"kind": "mlp", "depth": 2},
        }

        heads = parse_metric_heads(ConfigSection(raw, WHERE))

        assert heads.capacity_of(ReadoutFamily.REGRESSION) == MlpCapacity(512)
        assert heads.capacity_of(ReadoutFamily.CLASS) == LinearCapacity()
        assert heads.capacity_of(ReadoutFamily.OPTIONS) == MlpCapacity(256, 2)

    def test_an_unknown_family_lists_the_keys(self) -> None:
        raw = {"classes": {"kind": "linear"}}

        with pytest.raises(ValueError, match=r"metric_heads\.classes.*'masked_vector'"):
            parse_metric_heads(ConfigSection(raw, WHERE))

    def test_a_family_s_bad_capacity_names_its_location(self) -> None:
        raw = {"regression": {"kind": "mlp", "hidden": 0}}

        with pytest.raises(ValueError, match=r"metric_heads\.regression: "):
            parse_metric_heads(ConfigSection(raw, WHERE))
