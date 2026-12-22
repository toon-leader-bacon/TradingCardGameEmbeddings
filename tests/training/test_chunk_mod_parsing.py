"""Tests for parse_chunk_mod_chains: the `chunk_mods:` section."""

from typing import Any

import pytest
import yaml

from src.utils.chunk_mods.chunk_edits import (
    DimEdit,
    DropEdit,
    KeyMeanBlendSpec,
    KeyScaledNoiseSpec,
    MaskEdit,
    SelectedEditSpec,
)
from src.utils.chunk_mods.chunk_selections import (
    CountSelectionSpec,
    DeckKeyGroupsSpec,
    RateSelectionSpec,
)
from src.utils.chunk_mods.chunk_slot_mods import (
    BorrowSource,
    BorrowSpec,
    ShuffleChunksSpec,
)
from src.data_refinement.card_chunking.frontier_depth import AllLeaves, Levels
from src.schema.game_id import GameId
from src.utils.chunk_mods.chunk_selections import FixedKeysSpec
from src.utils.chunk_mods.expand_fields import ExpandFieldsSpec
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.training.config_parsing.chunk_mod_parsing import parse_chunk_mod_chains
from src.training.config_parsing.config_section import ConfigSection

_DOCUMENTED = """
deck_masked:
  - {kind: mask, select: {kind: deck_key_groups}}
  - {kind: drop, select: {kind: rate, rate: 0.1}}
jittered:
  - {kind: borrow, low: 1, high: 2, source: same_game}
  - {kind: shuffle}
  - {kind: dim, low: 0.25, high: 0.75, select: {kind: count, low: 1, high: 2}}
  - {kind: blend, low: 0.0, high: 1.0, select: {kind: rate, rate: 0.1}}
  - {kind: noise, std: 0.1, select: {kind: rate, rate: 0.2}}
canonical: []
"""


def _parsed(raw: Any) -> dict[str, tuple[Any, ...]]:
    return parse_chunk_mod_chains(ConfigSection(raw, "chunk_mods"))


class TestParse:
    def test_the_documented_example(self) -> None:
        chains = _parsed(yaml.safe_load(_DOCUMENTED))

        assert chains["deck_masked"] == (
            SelectedEditSpec(DeckKeyGroupsSpec(), MaskEdit()),
            SelectedEditSpec(RateSelectionSpec(0.1), DropEdit()),
        )
        assert chains["jittered"] == (
            BorrowSpec(1, 2, BorrowSource.SAME_GAME),
            ShuffleChunksSpec(),
            SelectedEditSpec(CountSelectionSpec(1, 2), DimEdit(0.25, 0.75)),
            SelectedEditSpec(RateSelectionSpec(0.1), KeyMeanBlendSpec(0.0, 1.0)),
            SelectedEditSpec(RateSelectionSpec(0.2), KeyScaledNoiseSpec(0.1)),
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
            SelectedEditSpec(RateSelectionSpec(1.0), DimEdit()),
            BorrowSpec(source=BorrowSource.ANY_GAME),
        )

    def test_expand_takes_a_depth_and_a_host_selection(self) -> None:
        chains = _parsed(
            {
                "c": [
                    {"kind": "expand", "select": {"kind": "rate", "rate": 0.3}},
                    {
                        "kind": "expand",
                        "depth": 2,
                        "select": {"kind": "fixed_keys", "keys": {"mtg": ["cost"]}},
                    },
                    {
                        "kind": "expand",
                        "select": {"kind": "count", "low": 1, "high": 2},
                    },
                ]
            }
        )

        assert chains["c"] == (
            ExpandFieldsSpec(RateSelectionSpec(0.3), AllLeaves()),
            ExpandFieldsSpec(
                FixedKeysSpec(FixedKeys.of({GameId.MTG: ["cost"]})), Levels(2)
            ),
            ExpandFieldsSpec(CountSelectionSpec(1, 2), AllLeaves()),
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
            ({"kind": "expand"}, r"select is required"),
            (
                {"kind": "expand", "select": {"kind": "deck_key_groups"}},
                "cannot select deck key groups",
            ),
            (
                {"kind": "expand", "depth": -2, "select": {"kind": "rate", "rate": 1}},
                "a depth is -1",
            ),
            (
                {"kind": "expand", "select": {"kind": "fixed_keys", "keys": {"x": []}}},
                "x",
            ),
        ],
    )
    def test_malformed_entries(self, entry: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            _parsed({"c": [entry]})
