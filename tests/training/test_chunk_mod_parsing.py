"""Tests for parse_chunk_mod_chains: the `chunk_mods:` section."""

from typing import Any

import pytest
import yaml

from src.training.chunk_inputs.chunk_edits import (
    DimEdit,
    DropEdit,
    KeyMeanBlendSpec,
    KeyScaledNoiseSpec,
    MaskEdit,
    SelectedEditSpec,
)
from src.training.chunk_inputs.chunk_selections import (
    CountSelection,
    DeckKeyGroupsSpec,
    RateSelection,
)
from src.training.chunk_inputs.chunk_slot_mods import (
    BorrowSource,
    BorrowSpec,
    ShuffleChunks,
)
from src.training.config_parsing.chunk_mod_parsing import parse_chunk_mod_chains
from src.training.config_parsing.config_section import ConfigSection

_DOCUMENTED = """
deck_masked:
  - {kind: mask, select: {kind: deck_key_groups}}
  - {kind: drop, select: {kind: rate, rate: 0.1}}
jittered:
  - {kind: dim, low: 0.25, high: 0.75, select: {kind: count, low: 1, high: 2}}
  - {kind: blend, low: 0.0, high: 1.0, select: {kind: rate, rate: 0.1}}
  - {kind: noise, std: 0.1, select: {kind: rate, rate: 0.2}}
  - {kind: borrow, low: 1, high: 2, source: same_game}
  - {kind: shuffle}
canonical: []
"""


def _parsed(raw: Any) -> dict[str, tuple[Any, ...]]:
    return parse_chunk_mod_chains(ConfigSection(raw, "chunk_mods"))


class TestParse:
    def test_the_documented_example(self) -> None:
        chains = _parsed(yaml.safe_load(_DOCUMENTED))

        assert chains["deck_masked"] == (
            SelectedEditSpec(DeckKeyGroupsSpec(), MaskEdit()),
            SelectedEditSpec(RateSelection(0.1), DropEdit()),
        )
        assert chains["jittered"] == (
            SelectedEditSpec(CountSelection(1, 2), DimEdit(0.25, 0.75)),
            SelectedEditSpec(RateSelection(0.1), KeyMeanBlendSpec(0.0, 1.0)),
            SelectedEditSpec(RateSelection(0.2), KeyScaledNoiseSpec(0.1)),
            BorrowSpec(1, 2, BorrowSource.SAME_GAME),
            ShuffleChunks(),
        )
        assert chains["canonical"] == ()

    def test_absent_parameters_take_the_specs_defaults(self) -> None:
        chains = _parsed(
            {
                "c": [
                    {"kind": "dim", "select": {"kind": "rate", "rate": 1}},
                    {"kind": "borrow", "source": "any_game"},
                ]
            }
        )

        assert chains["c"] == (
            SelectedEditSpec(RateSelection(1.0), DimEdit()),
            BorrowSpec(source=BorrowSource.ANY_GAME),
        )

    def test_an_empty_section_has_no_chains(self) -> None:
        assert _parsed({}) == {}


class TestRefuse:
    @pytest.mark.parametrize(
        "entry, message",
        [
            ({"kind": "drop"}, r"chunk_mods\.c\.0\.select is required"),
            ({"kind": "warp"}, "want one of"),
            (
                {"kind": "drop", "select": {"kind": "rate"}},
                r"select\.rate is required",
            ),
            (
                {"kind": "drop", "select": {"kind": "rate", "rate": 0.1}, "x": 1},
                "unknown config keys",
            ),
            (
                {"kind": "dim", "low": 0.9, "select": {"kind": "rate", "rate": 0.1}},
                "dim needs",
            ),
            ({"kind": "borrow", "source": "elsewhere"}, "want one of"),
            ({"kind": "borrow", "low": 3}, "borrow needs"),
            ({"kind": "shuffle", "select": {"kind": "rate", "rate": 1}}, "unknown"),
            (
                {"kind": "mask", "select": {"kind": "count", "low": 2, "high": 1}},
                "low <= high",
            ),
        ],
    )
    def test_malformed_entries(self, entry: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            _parsed({"c": [entry]})
