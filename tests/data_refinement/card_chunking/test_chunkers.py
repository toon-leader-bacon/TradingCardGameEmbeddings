"""Tests for src/data_refinement/card_chunking/chunkers.py."""

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import pytest

from src.data_refinement.card_chunking.card_text import (
    MASK_TOKEN,
    field_text,
    serialize_card_to_json,
)
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import (
    CardChunk,
    FieldChunker,
    TreeChunker,
    WholeCardChunker,
    chunker_of,
)
from src.data_refinement.card_chunking.card_tree import ChunkNode, card_tree_of
from src.schema.card import GenericCard, Provenance
from src.schema.data_source import DataSource
from src.schema.game_id import GameId


def _card(raw_content: dict[str, Any]) -> GenericCard:
    return GenericCard(
        nocab_uuid=uuid4(),
        source_game=GameId.MTG,
        name="Test",
        raw_content=raw_content,
        provenance=Provenance(
            data_source=DataSource.SCRYFALL,
            source_id="x",
            fetched_at=datetime.now(timezone.utc),
        ),
    )


_RICH = {
    "name": "Bolt — Shock",
    "cost": 1,
    "colors": ["R", "U"],
    "faces": {"front": "A", "back": None},
    "legal": True,
}


class TestFieldChunker:
    def test_one_chunk_per_top_level_key_in_card_order(self) -> None:
        chunks = FieldChunker().chunks_of(_card({"name": "Bolt", "cost": 1}))

        assert chunks == (
            CardChunk("name", '"name":"Bolt"'),
            CardChunk("cost", '"cost":1'),
        )

    def test_field_texts_read_exactly_as_inside_the_card_text(self) -> None:
        card = _card(_RICH)

        texts = [chunk.text for chunk in FieldChunker().chunks_of(card)]

        assert "{" + ",".join(texts) + "}" == serialize_card_to_json(card)

    def test_a_nested_value_stays_one_chunk(self) -> None:
        chunks = FieldChunker().chunks_of(_card({"faces": {"front": "A", "back": "B"}}))

        assert chunks == (CardChunk("faces", '"faces":{"front":"A","back":"B"}'),)

    def test_non_ascii_is_kept(self) -> None:
        (chunk,) = FieldChunker().chunks_of(_card({"name": "Æther — Hub"}))

        assert chunk.text == '"name":"Æther — Hub"'

    def test_an_empty_card_has_no_chunks(self) -> None:
        assert FieldChunker().chunks_of(_card({})) == ()


class TestWholeCardChunker:
    def test_one_chunk_holding_the_whole_card_text(self) -> None:
        card = _card(_RICH)

        assert WholeCardChunker().chunks_of(card) == (
            CardChunk(None, serialize_card_to_json(card)),
        )

    def test_an_empty_card_has_no_chunks(self) -> None:
        assert WholeCardChunker().chunks_of(_card({})) == ()


class TestTreeChunker:
    def test_its_chunks_are_the_field_chunks(self) -> None:
        card = _card(_RICH)

        assert TreeChunker().chunks_of(card) == FieldChunker().chunks_of(card)

    def test_its_tree_is_the_whole_card_tree(self) -> None:
        card = _card(_RICH)

        tree = TreeChunker().chunk_tree_of(card)

        assert tree == card_tree_of(card)
        assert [node.key for node in tree] == [
            None, "name", "cost", "colors", "faces", "legal",
            "faces.front", "faces.back",
        ]  # fmt: skip

    def test_a_wildcard_key_masks_like_a_field(self) -> None:
        masked = TreeChunker().masked_chunk_of("attacks[*].cost")

        assert masked.text == '"attacks[*].cost":"[MASK]"'


class TestDefaultChunkTree:
    def test_field_chunks_are_top_nodes_with_no_root(self) -> None:
        tree = FieldChunker().chunk_tree_of(_card({"name": "Bolt", "cost": 1}))

        assert tree == (
            ChunkNode("name", '"name":"Bolt"', None),
            ChunkNode("cost", '"cost":1', None),
        )

    def test_the_whole_card_chunk_is_a_lone_root(self) -> None:
        card = _card(_RICH)

        tree = WholeCardChunker().chunk_tree_of(card)

        assert tree == (ChunkNode(None, serialize_card_to_json(card), None),)

    @pytest.mark.parametrize("kind", list(ChunkerKind))
    def test_an_empty_card_has_no_tree(self, kind: ChunkerKind) -> None:
        assert chunker_of(kind).chunk_tree_of(_card({})) == ()


class TestUnserializable:
    @pytest.mark.parametrize("kind", list(ChunkerKind))
    def test_a_value_json_cannot_write_raises(self, kind: ChunkerKind) -> None:
        with pytest.raises(TypeError):
            chunker_of(kind).chunks_of(_card({"when": datetime.now(timezone.utc)}))


class TestMaskedChunk:
    @pytest.mark.parametrize("kind", list(ChunkerKind))
    def test_a_masked_chunk_is_spelt_like_a_field_chunk(
        self, kind: ChunkerKind
    ) -> None:
        masked = chunker_of(kind).masked_chunk_of("cost")

        assert masked == CardChunk("cost", '"cost":"[MASK]"')
        assert masked.text == field_text("cost", MASK_TOKEN)

    def test_a_masked_chunk_equals_the_chunk_of_a_masked_field(self) -> None:
        (chunk,) = FieldChunker().chunks_of(_card({"cost": MASK_TOKEN}))

        assert chunk == FieldChunker().masked_chunk_of("cost")


class TestChunkerOf:
    @pytest.mark.parametrize("kind", list(ChunkerKind))
    def test_every_kind_has_its_chunker(self, kind: ChunkerKind) -> None:
        chunker = chunker_of(kind)

        assert chunker.kind is kind
        assert chunker.version >= 1

    def test_the_instance_is_shared(self) -> None:
        assert chunker_of(ChunkerKind.FIELD) is chunker_of(ChunkerKind.FIELD)
