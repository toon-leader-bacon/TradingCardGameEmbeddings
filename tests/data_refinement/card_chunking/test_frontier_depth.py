"""Tests for src/data_refinement/card_chunking/frontier_depth.py and
card_tree.tree_frontier_of."""

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

import pytest

from src.data_refinement.card_chunking.card_tree import card_tree_of, tree_frontier_of
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import CardChunk, chunker_of
from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    AllLeaves,
    Levels,
    depth_value_of,
    frontier_depth_of,
)
from src.schema.card import GenericCard, Provenance
from src.schema.data_source import DataSource
from src.schema.game_id import GameId


def _card(raw_content: dict[str, Any]) -> GenericCard:
    return GenericCard(
        nocab_uuid=UUID(int=2),
        source_game=GameId.POKEMON,
        name="Test",
        raw_content=raw_content,
        provenance=Provenance(
            data_source=DataSource.SCRYFALL,
            source_id="x",
            fetched_at=datetime(2026, 12, 19, tzinfo=timezone.utc),
        ),
    )


# A leaf field, and a field two levels deep
_CARD = _card({"n": 1, "atk": [{"dmg": 3, "cost": ["Fire"]}]})


class TestFrontierDepthOf:
    @pytest.mark.parametrize(
        ("value", "depth"),
        [(0, ROOT_DEPTH), (1, FIELD_DEPTH), (4, Levels(4)), (-1, AllLeaves())],
    )
    def test_config_ints_round_trip(self, value: int, depth: object) -> None:
        assert frontier_depth_of(value) == depth
        assert depth_value_of(frontier_depth_of(value)) == value

    def test_below_minus_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="-2"):
            frontier_depth_of(-2)

    def test_negative_levels_are_refused(self) -> None:
        with pytest.raises(ValueError, match="-1"):
            Levels(-1)


class TestTreeFrontierOf:
    @pytest.mark.parametrize(
        ("depth", "keys"),
        [
            (ROOT_DEPTH, [None]),
            (FIELD_DEPTH, ["n", "atk"]),
            (Levels(2), ["n", "atk[*]"]),
            (Levels(3), ["n", "atk[*].dmg", "atk[*].cost"]),
            (Levels(9), ["n", "atk[*].dmg", "atk[*].cost"]),
            (AllLeaves(), ["n", "atk[*].dmg", "atk[*].cost"]),
        ],
        ids=["root", "fields", "two", "three", "past_the_leaves", "all_leaves"],
    )
    def test_the_nodes_at_depth_and_the_leaves_above_it(
        self, depth: Levels | AllLeaves, keys: list[str | None]
    ) -> None:
        frontier = tree_frontier_of(card_tree_of(_CARD), depth)

        assert [node.key for node in frontier] == keys

    def test_field_tops_sit_at_depth_one(self) -> None:
        tree = chunker_of(ChunkerKind.FIELD).chunk_tree_of(_CARD)

        assert tree_frontier_of(tree, FIELD_DEPTH) == tree
        assert tree_frontier_of(tree, AllLeaves()) == tree

    def test_a_tree_with_no_root_refuses_depth_zero(self) -> None:
        tree = chunker_of(ChunkerKind.FIELD).chunk_tree_of(_CARD)

        with pytest.raises(ValueError, match="root"):
            tree_frontier_of(tree, ROOT_DEPTH)

    def test_a_whole_card_root_is_its_own_frontier_at_every_depth(self) -> None:
        tree = chunker_of(ChunkerKind.WHOLE_CARD).chunk_tree_of(_CARD)

        for depth in (ROOT_DEPTH, FIELD_DEPTH, AllLeaves()):
            assert tree_frontier_of(tree, depth) == tree

    def test_an_empty_tree_has_an_empty_frontier(self) -> None:
        assert tree_frontier_of((), ROOT_DEPTH) == ()


class TestFrontierChunksOf:
    def test_field_depth_is_chunks_of(self) -> None:
        for kind in ChunkerKind:
            chunker = chunker_of(kind)

            assert chunker.frontier_chunks_of(_CARD, FIELD_DEPTH) == chunker.chunks_of(
                _CARD
            )

    @pytest.mark.parametrize("kind", list(ChunkerKind))
    def test_chunks_of_is_the_trees_depth_one_frontier(self, kind: ChunkerKind) -> None:
        chunker = chunker_of(kind)

        frontier = tree_frontier_of(chunker.chunk_tree_of(_CARD), FIELD_DEPTH)

        assert tuple(CardChunk(n.key, n.text) for n in frontier) == chunker.chunks_of(
            _CARD
        )

    def test_the_tree_chunkers_root_is_the_whole_card(self) -> None:
        tree = chunker_of(ChunkerKind.TREE)

        assert tree.frontier_chunks_of(_CARD, ROOT_DEPTH) == chunker_of(
            ChunkerKind.WHOLE_CARD
        ).chunks_of(_CARD)

    def test_deeper_frontiers_are_card_chunks(self) -> None:
        chunks = chunker_of(ChunkerKind.TREE).frontier_chunks_of(_CARD, Levels(2))

        assert chunks == (
            CardChunk("n", '"n":1'),
            CardChunk("atk[*]", '"atk[0]":{"dmg":3,"cost":["Fire"]}'),
        )
