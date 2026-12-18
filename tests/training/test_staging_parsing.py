"""Tests for the staging: section's parser: defaults, each policy kind,
the sweep's keys (null meaning the whole tables), staging ahead and the
refusals."""

from typing import Any

import pytest

from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.staging_parsing import parse_staging
from src.training.resident.staging_spec import (
    ExhaustionRotationSpec,
    FixedWindowSpec,
    StagingSpec,
    SweepSpec,
)


def _parsed(raw: dict[str, Any]) -> StagingSpec:
    return parse_staging(ConfigSection(raw, "staging"))


class TestParse:
    def test_an_absent_section_is_the_defaults(self) -> None:
        assert _parsed({}) == StagingSpec(FixedWindowSpec(), SweepSpec(1, None))

    def test_a_fixed_policy(self) -> None:
        assert _parsed({"policy": {"kind": "fixed"}}).policy == FixedWindowSpec()

    def test_a_rotation_reads_passes_as_a_float(self) -> None:
        raw = {"policy": {"kind": "exhaustion_rotation", "passes": 2}}
        assert _parsed(raw).policy == ExhaustionRotationSpec(2.0)
        default = {"policy": {"kind": "exhaustion_rotation"}}
        assert _parsed(default).policy == ExhaustionRotationSpec(1.0)

    def test_a_rotation_reads_its_slice_knobs(self) -> None:
        raw = {
            "policy": {
                "kind": "exhaustion_rotation",
                "min_slice_examples": 64,
                "fill_with_slices": True,
            }
        }
        assert _parsed(raw).policy == ExhaustionRotationSpec(1.0, 64, True)

    def test_staging_ahead_is_on_unless_turned_off(self) -> None:
        assert _parsed({}).stage_ahead
        assert not _parsed({"stage_ahead": False}).stage_ahead

    @pytest.mark.parametrize("cap", [None, 65536])
    def test_the_sweep(self, cap: int | None) -> None:
        raw = {"sweep": {"every_rounds": 5, "examples_per_dojo": cap}}
        assert _parsed(raw).sweep == SweepSpec(5, cap)


class TestRefuse:
    def test_an_unknown_kind(self) -> None:
        with pytest.raises(ValueError, match=r"staging.policy.kind is 'lru'"):
            _parsed({"policy": {"kind": "lru"}})

    @pytest.mark.parametrize(
        "raw, where",
        [
            ({"window": 1}, "staging.window"),
            ({"policy": {"kind": "fixed", "passes": 2}}, "staging.policy.passes"),
            ({"sweep": {"every": 2}}, "staging.sweep.every"),
        ],
    )
    def test_an_unknown_key(self, raw: dict[str, Any], where: str) -> None:
        with pytest.raises(ValueError, match=f"unknown config keys.*{where}"):
            _parsed(raw)

    @pytest.mark.parametrize(
        "raw, message",
        [
            ({"policy": {"kind": "exhaustion_rotation", "passes": 0}}, "passes"),
            (
                {"policy": {"kind": "exhaustion_rotation", "min_slice_examples": 0}},
                "min_slice_examples",
            ),
            ({"sweep": {"every_rounds": 0}}, "staging.sweep: every_rounds"),
            ({"sweep": {"examples_per_dojo": 0}}, "examples_per_dojo"),
            ({"sweep": {"examples_per_dojo": "all"}}, "must be int"),
        ],
    )
    def test_a_bad_value(self, raw: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            _parsed(raw)
