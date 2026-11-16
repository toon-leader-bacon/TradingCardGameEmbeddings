from typing import Any

import pytest

from src.training.common.config_parsing.config_section import ConfigSection
from src.training.resident_training.variants.variant_factory import VariantSpec
from src.training.resident_training.variants.variant_parsing import parse_variant_spec
from src.training.resident_training.variants.variant_steps import (
    MaskDeckFields,
    MaskRandomKeys,
    ShuffleKeys,
)

_LADDER: dict[str, Any] = {
    "recipes": [
        {"name": "canonical", "weight": 1, "steps": []},
        {"name": "low", "weight": 1, "steps": [{"mask_random_keys": 1}]},
        {"name": "medium", "weight": 1, "steps": ["mask_deck_fields"]},
        {
            "name": "high",
            "weight": 1,
            "steps": ["mask_deck_fields", {"mask_random_keys": 1}, "shuffle_keys"],
        },
    ]
}


def _parse(raw: dict[str, Any]) -> VariantSpec:
    return parse_variant_spec(ConfigSection(raw, "inputs"))


def _with_steps(steps: list[Any]) -> dict[str, Any]:
    return {"recipes": [{"name": "r", "weight": 1, "steps": steps}]}


class TestParseVariantSpec:
    def test_parses_the_ladder(self) -> None:
        spec = _parse(_LADDER)

        assert [recipe.name for recipe in spec.recipes] == [
            "canonical",
            "low",
            "medium",
            "high",
        ]
        assert spec.recipes[0].steps == ()
        assert spec.recipes[1].steps == (MaskRandomKeys(1),)
        assert spec.recipes[3].steps == (
            MaskDeckFields(),
            MaskRandomKeys(1),
            ShuffleKeys(),
        )
        assert spec.weights() == (0.25, 0.25, 0.25, 0.25)

    def test_an_absent_block_is_one_canonical_slot(self) -> None:
        assert _parse({}) == VariantSpec()

    @pytest.mark.parametrize(
        "raw, message",
        [
            ({"recipes": []}, "1 to"),
            (_with_steps(["mask_everything"]), "want one of"),
            (_with_steps([{"mask_random_keys": 0}]), "at least 1"),
            (_with_steps([{"mask_random_keys": "two"}]), "must be int"),
            (_with_steps(["mask_random_keys"]), "must be int"),
            (_with_steps([{"shuffle_keys": 2}]), "takes no argument"),
            (
                _with_steps([{"shuffle_keys": None, "mask_deck_fields": None}]),
                "one-key",
            ),
            (_with_steps([3]), "one-key"),
            ({"recipes": [{"name": "r", "weight": -1, "steps": []}]}, "weight"),
            ({"recipes": [{"name": "r", "weight": 1, "steps": [], "x": 1}]}, "unknown"),
            ({"recipes": [], "other": 1}, "unknown"),
        ],
    )
    def test_bad_blocks_are_refused(self, raw: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            _parse(raw)

    def test_errors_name_the_step_location(self) -> None:
        with pytest.raises(ValueError, match=r"inputs\.recipes\.0\.steps\.1"):
            _parse(_with_steps(["shuffle_keys", "nope"]))
