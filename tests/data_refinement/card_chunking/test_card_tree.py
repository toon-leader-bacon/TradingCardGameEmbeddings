"""Tests for src/data_refinement/card_chunking/card_tree.py."""

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

import pytest

from src.data_refinement.card_chunking.card_text import serialize_card_to_json
from src.data_refinement.card_chunking.card_tree import (
    ChunkNode,
    card_tree_of,
    wildcard_lineage_of,
)
from src.data_refinement.card_chunking.chunkers import FieldChunker
from src.schema.card import GenericCard, Provenance
from src.schema.data_source import DataSource
from src.schema.game_id import GameId


def _card(raw_content: dict[str, Any]) -> GenericCard:
    return GenericCard(
        nocab_uuid=UUID(int=1),
        source_game=GameId.MTG,
        name="Test",
        raw_content=raw_content,
        provenance=Provenance(
            data_source=DataSource.SCRYFALL,
            source_id="x",
            fetched_at=datetime(2026, 12, 19, tzinfo=timezone.utc),
        ),
    )


# Every case of the definition: top-level keys holding "." and "[" (kept,
# not expanded), a list mixing a dict and a scalar, nested lists, a list
# of scalars, an empty dict, and nested keys needing escapes of ".", "[",
# "]" and a backslash (the chunk_forest_shape experiment's fixture)
_FIXTURE = {
    "name": "Bolt",
    "a.b": {"x": 1},
    "x[1]": {"y": 2},
    "attacks": [{"name": "Zap", "cost": ["Fire", "Colorless"]}, "plain"],
    "legal": {"std": "yes", "odd.key": [1, 2], "b[k]\\": 3, "empty": {}},
    "tags": ["x", "y"],
    "grid": [[[1], 2]],
}
_FIXTURE_TEXTS = [
    '"name":"Bolt"',
    '"a.b":{"x":1}',
    '"x[1]":{"y":2}',
    '"attacks":[{"name":"Zap","cost":["Fire","Colorless"]},"plain"]',
    '"legal":{"std":"yes","odd.key":[1,2],"b[k]\\\\":3,"empty":{}}',
    '"tags":["x","y"]',
    '"grid":[[[1],2]]',
    '"attacks[0]":{"name":"Zap","cost":["Fire","Colorless"]}',
    '"attacks[1]":"plain"',
    '"legal.std":"yes"',
    '"legal.odd\\\\.key":[1,2]',
    '"legal.b\\\\[k\\\\]\\\\\\\\":3',
    '"legal.empty":{}',
    '"grid[0]":[[1],2]',
    '"attacks[0].name":"Zap"',
    '"attacks[0].cost":["Fire","Colorless"]',
    '"grid[0][0]":[1]',
    '"grid[0][1]":2',
]


def _depth(tree: tuple[ChunkNode, ...], index: int) -> int:
    depth = 0
    parent = tree[index].parent
    while parent is not None:
        depth, parent = depth + 1, tree[parent].parent
    return depth


class TestCardTreeOf:
    def test_the_fixture_gives_every_node_text_in_breadth_first_order(
        self,
    ) -> None:
        tree = card_tree_of(_card(_FIXTURE))

        assert [node.text for node in tree[1:]] == _FIXTURE_TEXTS

    def test_the_root_is_the_whole_card(self) -> None:
        card = _card(_FIXTURE)

        assert card_tree_of(card)[0] == ChunkNode(
            None, serialize_card_to_json(card), None
        )

    def test_depth_one_is_exactly_the_field_chunks(self) -> None:
        card = _card(_FIXTURE)
        tree = card_tree_of(card)

        fields = [(node.key, node.text) for node in tree if node.parent == 0]

        assert fields == [(c.key, c.text) for c in FieldChunker().chunks_of(card)]

    def test_keys_are_wildcard_paths(self) -> None:
        tree = card_tree_of(_card(_FIXTURE))

        keys = {node.key for i, node in enumerate(tree) if _depth(tree, i) == 3}

        assert keys == {"attacks[*].name", "attacks[*].cost", "grid[*][*]"}

    def test_each_parent_comes_before_its_children_and_depths_never_fall(
        self,
    ) -> None:
        tree = card_tree_of(_card(_FIXTURE))

        depths = [_depth(tree, i) for i in range(len(tree))]

        assert all(
            node.parent is None or node.parent < i for i, node in enumerate(tree)
        )
        assert depths == sorted(depths)
        assert max(depths) == 3

    def test_a_child_text_carries_its_parents_concrete_path(self) -> None:
        tree = card_tree_of(_card({"atk": [{"dmg": 3}, {"dmg": 4}]}))

        assert [(node.key, node.text, node.parent) for node in tree[1:]] == [
            ("atk", '"atk":[{"dmg":3},{"dmg":4}]', 0),
            ("atk[*]", '"atk[0]":{"dmg":3}', 1),
            ("atk[*]", '"atk[1]":{"dmg":4}', 1),
            ("atk[*].dmg", '"atk[0].dmg":3', 2),
            ("atk[*].dmg", '"atk[1].dmg":4', 3),
        ]

    @pytest.mark.parametrize("value", ["text", 3, None, ["a", "b"], [], {}], ids=repr)
    def test_scalars_scalar_lists_and_empty_containers_are_leaves(
        self, value: Any
    ) -> None:
        tree = card_tree_of(_card({"f": value}))

        assert len(tree) == 2

    def test_an_empty_card_has_no_tree(self) -> None:
        assert card_tree_of(_card({})) == ()

    def test_a_deep_card_opens_to_its_last_level(self) -> None:
        deep: Any = 0
        for _ in range(200):
            deep = {"k": deep}

        tree = card_tree_of(_card({"deep": deep}))

        assert len(tree) == 202
        assert tree[-1].key == "deep" + ".k" * 200

    def test_a_non_json_value_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            card_tree_of(_card({"when": datetime(2026, 1, 1)}))


class TestWildcardLineageOf:
    @pytest.mark.parametrize(
        "path",
        [
            ("attacks", 0, "cost"),
            ("legal", "odd.key"),
            ("legal", "b[k]\\"),
            ("legal", "std"),
            ("name",),
        ],
    )
    def test_each_key_is_one_the_tree_spells(self, path: tuple[str | int, ...]) -> None:
        keys = {node.key for node in card_tree_of(_card(_FIXTURE))}

        lineage = wildcard_lineage_of(path)

        assert len(lineage) == len(path)
        assert set(lineage) <= keys

    def test_a_nested_path_names_its_wildcard_key(self) -> None:
        assert wildcard_lineage_of(("attacks", 0, "cost")) == (
            "attacks",
            "attacks[*]",
            "attacks[*].cost",
        )

    def test_a_top_level_key_with_path_characters_is_its_own_lineage(self) -> None:
        assert wildcard_lineage_of(("a.b", "x")) == ("a.b",)

    @pytest.mark.parametrize("path", [(), (0, "cost")])
    def test_a_path_not_starting_with_a_key_is_refused(
        self, path: tuple[str | int, ...]
    ) -> None:
        with pytest.raises(ValueError, match="key name"):
            wildcard_lineage_of(path)
