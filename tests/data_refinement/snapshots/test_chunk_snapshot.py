"""Tests for the chunk snapshot: chunk_snapshot_build.py writes it,
chunk_snapshot.py reads and checks it."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pyarrow as pa
import pytest

from src.data_refinement.card_binder.card_binder import CardBinder
from src.data_refinement.card_chunking.card_text import MASK_TOKEN
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import FieldChunker, chunker_of
from src.data_refinement.snapshots import chunk_snapshot as chunk_snapshot_module
from src.data_refinement.snapshots import chunk_snapshot_build as build_module
from src.data_refinement.snapshots.arrow_files import (
    open_mapped_table,
    write_table_atomically,
)
from src.data_refinement.snapshots.build import build_card_snapshot
from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.chunk_snapshot import (
    CARD_CHUNKS_FILE_NAME,
    CHUNKS_FILE_NAME,
    KEYS_FILE_NAME,
    ChunkSnapshot,
    chunk_stamp_for,
)
from src.data_refinement.snapshots.chunk_snapshot_build import (
    _ChunkCollector,
    build_chunk_snapshot,
)
from src.data_refinement.card_chunking.card_tree import ChunkNode
from src.data_refinement.snapshots.columns import (
    CHUNK_IDS_COLUMN,
    NO_LOCAL_KEY_ID,
    NO_ROOT_CHUNK_ID,
    ROOT_CHUNK_ID_COLUMN,
)
from src.data_refinement.snapshots.stamps import StaleSnapshotError
from src.schema.card import GenericCard, Provenance
from src.schema.data_source import DataSource
from src.schema.game_id import GameId

_FIELD = chunker_of(ChunkerKind.FIELD)
_WHOLE = chunker_of(ChunkerKind.WHOLE_CARD)


def _card(raw_content: dict[str, Any], game: GameId = GameId.MTG) -> GenericCard:
    return GenericCard(
        nocab_uuid=uuid4(),
        source_game=game,
        name=str(raw_content.get("name", "card")),
        raw_content=raw_content,
        provenance=Provenance(
            data_source=DataSource.SCRYFALL,
            source_id="x",
            fetched_at=datetime.now(timezone.utc),
        ),
    )


def _binder() -> CardBinder:
    """Three MTG cards sharing some fields (rarity, cost) and one Pokemon
    card, which no MTG snapshot may hold."""
    binder = CardBinder()
    binder.create(_card({"name": "Bolt", "cost": 1, "rarity": "Common"}))
    binder.create(_card({"name": "Shock", "cost": 1, "rarity": "Common"}))
    binder.create(_card({"name": "Giant", "power": 5, "rarity": "Rare"}))
    binder.create(_card({"name": "Pika"}, GameId.POKEMON))
    return binder


def _card_snapshot(binder: CardBinder, directory: Path) -> CardSnapshot:
    build_card_snapshot(binder, GameId.MTG, directory)
    return CardSnapshot.open(directory, binder, GameId.MTG)


def _chunks_of_row(snapshot: ChunkSnapshot, row: int) -> list[int]:
    start, end = snapshot.card_offsets[row], snapshot.card_offsets[row + 1]
    return [int(chunk_id) for chunk_id in snapshot.card_chunk_ids[start:end]]


def _built(
    binder: CardBinder, tmp_path: Path, kind: ChunkerKind = ChunkerKind.FIELD
) -> ChunkSnapshot:
    card_snapshot = _card_snapshot(binder, tmp_path / "cards")
    chunker = chunker_of(kind)
    build_chunk_snapshot(binder, card_snapshot, chunker, tmp_path / "chunks")
    return ChunkSnapshot.open(tmp_path / "chunks", card_snapshot, chunker)


class TestFieldSnapshot:
    def test_every_card_row_holds_its_chunk_texts_in_order(
        self, tmp_path: Path
    ) -> None:
        binder = _binder()
        snapshot = _built(binder, tmp_path)

        card_uuids = snapshot.card_snapshot.card_uuids
        for row, card_uuid in enumerate(card_uuids):
            texts = [snapshot.chunk_texts[i] for i in _chunks_of_row(snapshot, row)]
            if row == snapshot.card_snapshot.unknown_index:
                assert texts == []
                continue
            card = binder.get_by_uuid(card_uuid)
            assert card is not None
            assert texts == [chunk.text for chunk in _FIELD.chunks_of(card)]

    def test_a_shared_field_is_one_chunk(self, tmp_path: Path) -> None:
        snapshot = _built(_binder(), tmp_path)

        assert snapshot.chunk_texts.count('"rarity":"Common"') == 1
        assert snapshot.chunk_texts.count('"cost":1') == 1
        # name x3, cost, rarity x2, power, plus 4 masked chunks
        assert snapshot.chunk_count == 3 + 1 + 2 + 1 + 4

    def test_each_chunk_names_its_key(self, tmp_path: Path) -> None:
        snapshot = _built(_binder(), tmp_path)

        for text, key_id in zip(snapshot.chunk_texts, snapshot.chunk_key_ids):
            key = snapshot.key_texts[key_id]
            assert text.startswith(f'"{key}":')

    def test_each_key_has_its_masked_chunk(self, tmp_path: Path) -> None:
        snapshot = _built(_binder(), tmp_path)

        assert sorted(snapshot.key_texts) == ["cost", "name", "power", "rarity"]
        for key_id, key in enumerate(snapshot.key_texts):
            masked_id = snapshot.masked_chunk_ids[key_id]
            assert snapshot.chunk_texts[masked_id] == f'"{key}":"{MASK_TOKEN}"'
            assert snapshot.chunk_key_ids[masked_id] == key_id

    def test_only_the_card_snapshots_game(self, tmp_path: Path) -> None:
        snapshot = _built(_binder(), tmp_path)

        assert snapshot.source_game is GameId.MTG
        assert snapshot.card_count == 4  # three cards and the sentinel
        assert '"name":"Pika"' not in snapshot.chunk_texts

    def test_a_rebuild_writes_the_same_tables(self, tmp_path: Path) -> None:
        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")
        for name in ("one", "two"):
            build_chunk_snapshot(binder, card_snapshot, _FIELD, tmp_path / name)

        for file_name in (CHUNKS_FILE_NAME, KEYS_FILE_NAME, CARD_CHUNKS_FILE_NAME):
            first = open_mapped_table(tmp_path / "one" / file_name)
            second = open_mapped_table(tmp_path / "two" / file_name)
            assert first.equals(second, check_metadata=True)

    def test_the_arrays_are_read_only_views(self, tmp_path: Path) -> None:
        snapshot = _built(_binder(), tmp_path)

        for array in (
            snapshot.chunk_key_ids,
            snapshot.masked_chunk_ids,
            snapshot.card_offsets,
            snapshot.card_chunk_ids,
        ):
            assert not array.flags.writeable

    def test_the_stamp_is_returned_and_read_back(self, tmp_path: Path) -> None:
        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")

        stamp = build_chunk_snapshot(binder, card_snapshot, _FIELD, tmp_path / "chunks")
        snapshot = ChunkSnapshot.open(tmp_path / "chunks", card_snapshot, _FIELD)

        assert stamp == chunk_stamp_for(card_snapshot, _FIELD) == snapshot.stamp


class TestWholeCardSnapshot:
    def test_one_keyless_chunk_per_card_and_no_keys(self, tmp_path: Path) -> None:
        snapshot = _built(_binder(), tmp_path, ChunkerKind.WHOLE_CARD)

        assert snapshot.chunk_count == 3
        assert list(snapshot.chunk_key_ids) == [NO_LOCAL_KEY_ID] * 3
        assert snapshot.key_texts == []
        assert len(snapshot.masked_chunk_ids) == 0


def _children_of(snapshot: ChunkSnapshot, chunk_id: int) -> list[str]:
    start, end = snapshot.child_offsets[chunk_id], snapshot.child_offsets[chunk_id + 1]
    return [snapshot.chunk_texts[int(c)] for c in snapshot.child_ids[start:end]]


def _tree_binder() -> CardBinder:
    """Two MTG cards sharing a nested field (faces), one plain."""
    binder = CardBinder()
    faces = {"front": "A", "back": "B"}
    binder.create(_card({"name": "Bolt", "faces": faces}))
    binder.create(_card({"name": "Shock", "faces": faces}))
    binder.create(_card({"name": "Giant"}))
    return binder


class TestTreeSnapshot:
    def test_each_card_row_holds_its_root(self, tmp_path: Path) -> None:
        snapshot = _built(_tree_binder(), tmp_path, ChunkerKind.TREE)
        cards = snapshot.card_snapshot

        for row in range(snapshot.card_count):
            root = int(snapshot.card_root_ids[row])
            if row == cards.unknown_index:
                assert root == NO_ROOT_CHUNK_ID
                continue
            assert snapshot.chunk_texts[root].startswith("{")
            assert snapshot.chunk_key_ids[root] == NO_LOCAL_KEY_ID

    def test_a_roots_children_are_the_cards_field_chunks(self, tmp_path: Path) -> None:
        snapshot = _built(_tree_binder(), tmp_path, ChunkerKind.TREE)
        row = next(
            r
            for r in range(snapshot.card_count)
            if r != snapshot.card_snapshot.unknown_index
        )

        fields = [snapshot.chunk_texts[c] for c in _chunks_of_row(snapshot, row)]

        assert _children_of(snapshot, int(snapshot.card_root_ids[row])) == fields

    def test_a_shared_nested_field_is_one_chunk_with_its_children(
        self, tmp_path: Path
    ) -> None:
        snapshot = _built(_tree_binder(), tmp_path, ChunkerKind.TREE)

        faces = snapshot.chunk_texts.index('"faces":{"front":"A","back":"B"}')

        assert _children_of(snapshot, faces) == [
            '"faces.front":"A"',
            '"faces.back":"B"',
        ]
        assert "faces.front" in snapshot.key_texts

    def test_masked_chunks_and_leaves_have_no_children(self, tmp_path: Path) -> None:
        snapshot = _built(_tree_binder(), tmp_path, ChunkerKind.TREE)

        for chunk_id in snapshot.masked_chunk_ids:
            assert _children_of(snapshot, int(chunk_id)) == []
        leaf = snapshot.chunk_texts.index('"name":"Giant"')
        assert _children_of(snapshot, leaf) == []

    def test_a_field_snapshot_has_no_roots_and_no_children(
        self, tmp_path: Path
    ) -> None:
        snapshot = _built(_tree_binder(), tmp_path)

        assert set(snapshot.card_root_ids.tolist()) == {NO_ROOT_CHUNK_ID}
        assert len(snapshot.child_ids) == 0

    def test_the_tree_chunks_extend_the_field_chunks(self, tmp_path: Path) -> None:
        binder = _tree_binder()
        field = _built(binder, tmp_path / "f")
        tree = _built(binder, tmp_path / "t", ChunkerKind.TREE)

        assert set(field.chunk_texts) < set(tree.chunk_texts)
        for row in range(field.card_count):
            assert [field.chunk_texts[c] for c in _chunks_of_row(field, row)] == [
                tree.chunk_texts[c] for c in _chunks_of_row(tree, row)
            ]

    def test_a_whole_card_root_is_its_one_chunk(self, tmp_path: Path) -> None:
        snapshot = _built(_tree_binder(), tmp_path, ChunkerKind.WHOLE_CARD)

        for row in range(snapshot.card_count):
            ids = _chunks_of_row(snapshot, row)
            root = int(snapshot.card_root_ids[row])
            assert ids == ([] if root == NO_ROOT_CHUNK_ID else [root])


class TestEmptyGame:
    def test_only_the_sentinel_row_with_no_chunks(self, tmp_path: Path) -> None:
        snapshot = _built(CardBinder(), tmp_path)

        assert snapshot.card_count == 1
        assert snapshot.chunk_count == 0
        assert _chunks_of_row(snapshot, 0) == []


class TestStale:
    def test_a_missing_file_is_stale(self, tmp_path: Path) -> None:
        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")
        build_chunk_snapshot(binder, card_snapshot, _FIELD, tmp_path / "chunks")
        (tmp_path / "chunks" / KEYS_FILE_NAME).unlink()

        with pytest.raises(StaleSnapshotError, match="build_training_snapshots"):
            ChunkSnapshot.open(tmp_path / "chunks", card_snapshot, _FIELD)

    def test_another_chunker_is_stale(self, tmp_path: Path) -> None:
        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")
        build_chunk_snapshot(binder, card_snapshot, _FIELD, tmp_path / "chunks")

        with pytest.raises(StaleSnapshotError, match="chunker field"):
            ChunkSnapshot.open(tmp_path / "chunks", card_snapshot, _WHOLE)

    def test_another_chunker_version_is_stale(self, tmp_path: Path) -> None:
        class _NextFieldChunker(FieldChunker):
            @property
            def version(self) -> int:
                return 2

        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")
        build_chunk_snapshot(binder, card_snapshot, _FIELD, tmp_path / "chunks")

        with pytest.raises(StaleSnapshotError, match="v1, not field v2"):
            ChunkSnapshot.open(tmp_path / "chunks", card_snapshot, _NextFieldChunker())

    def test_another_format_version_is_stale(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")
        build_chunk_snapshot(binder, card_snapshot, _FIELD, tmp_path / "chunks")
        monkeypatch.setattr(chunk_snapshot_module, "CHUNK_SNAPSHOT_FORMAT_VERSION", 99)

        with pytest.raises(StaleSnapshotError, match="format 2"):
            ChunkSnapshot.open(tmp_path / "chunks", card_snapshot, _FIELD)

    def test_a_rebuilt_card_snapshot_makes_it_stale(self, tmp_path: Path) -> None:
        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")
        build_chunk_snapshot(binder, card_snapshot, _FIELD, tmp_path / "chunks")
        binder.create(_card({"name": "New"}))
        newer = _card_snapshot(binder, tmp_path / "cards")

        with pytest.raises(StaleSnapshotError, match="another card snapshot"):
            ChunkSnapshot.open(tmp_path / "chunks", newer, _FIELD)

    def test_an_id_outside_its_table_is_stale(self, tmp_path: Path) -> None:
        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")
        build_chunk_snapshot(binder, card_snapshot, _FIELD, tmp_path / "chunks")
        path = tmp_path / "chunks" / CARD_CHUNKS_FILE_NAME
        table = open_mapped_table(path)
        rows: list[list[int]] = [[] for _ in range(table.num_rows)]
        rows[0] = [10_000]
        roots = [NO_ROOT_CHUNK_ID] * table.num_rows
        corrupt = pa.table(
            {CHUNK_IDS_COLUMN: rows, ROOT_CHUNK_ID_COLUMN: roots}, schema=table.schema
        )
        write_table_atomically(corrupt, path)

        with pytest.raises(StaleSnapshotError, match="outside chunks.arrow"):
            ChunkSnapshot.open(tmp_path / "chunks", card_snapshot, _FIELD)

    def test_a_column_of_another_type_is_stale(self, tmp_path: Path) -> None:
        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")
        build_chunk_snapshot(binder, card_snapshot, _FIELD, tmp_path / "chunks")
        path = tmp_path / "chunks" / CHUNKS_FILE_NAME
        table = open_mapped_table(path)
        widened = table.cast(
            pa.schema(
                [
                    ("text", pa.string()),
                    ("key_id", pa.int64()),
                    ("child_ids", pa.list_(pa.int32())),
                ],
                metadata=table.schema.metadata,
            )
        )
        write_table_atomically(widened, path)

        with pytest.raises(StaleSnapshotError, match="columns are"):
            ChunkSnapshot.open(tmp_path / "chunks", card_snapshot, _FIELD)


class TestBuildRefuses:
    def test_a_lookup_newer_than_the_card_snapshot(self, tmp_path: Path) -> None:
        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")
        binder.create(_card({"name": "Errata"}))

        with pytest.raises(StaleSnapshotError, match="binder version"):
            build_chunk_snapshot(binder, card_snapshot, _FIELD, tmp_path / "chunks")
        assert not (tmp_path / "chunks").exists()

    def test_a_card_missing_from_the_lookup(self, tmp_path: Path) -> None:
        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")
        missing = next(
            uuid
            for row, uuid in enumerate(card_snapshot.card_uuids)
            if row != card_snapshot.unknown_index
        )

        class _Gappy:
            def version_for(self, game: GameId) -> str:
                return binder.version_for(game)

            def get_by_uuid(self, nocab_uuid: UUID) -> GenericCard | None:
                return None if nocab_uuid == missing else binder.get_by_uuid(nocab_uuid)

        with pytest.raises(ValueError, match=str(missing)):
            build_chunk_snapshot(
                _Gappy(), card_snapshot, _FIELD, tmp_path / "chunks"  # type: ignore[arg-type]
            )

    def test_entries_past_the_int32_offsets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        binder = _binder()
        card_snapshot = _card_snapshot(binder, tmp_path / "cards")
        monkeypatch.setattr(build_module, "_MAX_CARD_CHUNK_ENTRIES", 2)

        with pytest.raises(ValueError, match="large_list"):
            build_chunk_snapshot(binder, card_snapshot, _FIELD, tmp_path / "chunks")


class TestChunkCollector:
    def test_a_text_under_two_keys_is_refused(self) -> None:
        collector = _ChunkCollector()

        with pytest.raises(ValueError, match="two keys"):
            collector.add_card(
                (ChunkNode("a", "same", None), ChunkNode("b", "same", None))
            )

    def test_no_card_after_the_masked_chunks(self) -> None:
        collector = _ChunkCollector()
        collector.add_masked_chunks(_WHOLE)

        with pytest.raises(ValueError, match="after add_masked_chunks"):
            collector.add_card((ChunkNode(None, "{}", None),))

    def test_masked_chunks_are_added_once_even_with_no_keys(self) -> None:
        collector = _ChunkCollector()
        collector.add_masked_chunks(_WHOLE)

        with pytest.raises(ValueError, match="already"):
            collector.add_masked_chunks(_WHOLE)

    def test_a_chunk_with_other_children_is_refused(self) -> None:
        collector = _ChunkCollector()
        collector.add_card((ChunkNode(None, "p", None), ChunkNode("a", "x", 0)))

        with pytest.raises(ValueError, match="children"):
            collector.add_card((ChunkNode(None, "p", None), ChunkNode("a", "y", 0)))

    def test_masked_chunks_are_added_once(self) -> None:
        collector = _ChunkCollector()
        collector.add_card((ChunkNode("a", '"a":1', None),))
        collector.add_masked_chunks(_FIELD)

        with pytest.raises(ValueError, match="already"):
            collector.add_masked_chunks(_FIELD)


def test_default_directory_is_per_game_and_chunker() -> None:
    assert ChunkSnapshot.default_directory(GameId.MTG, ChunkerKind.FIELD) == Path(
        "data/derived/chunk_snapshots/mtg/field"
    )


def test_a_leaf_seen_later_as_a_parent_is_refused() -> None:
    collector = _ChunkCollector()
    collector.add_card((ChunkNode(None, "p", None), ChunkNode("a", "x", 0)))

    with pytest.raises(ValueError, match="children"):
        collector.add_card(
            (
                ChunkNode(None, "q", None),
                ChunkNode("a", "x", 0),
                ChunkNode("b", "y", 1),
            )
        )


def test_a_parent_seen_later_as_a_leaf_is_refused() -> None:
    collector = _ChunkCollector()
    collector.add_card((ChunkNode(None, "p", None), ChunkNode("a", "x", 0)))

    with pytest.raises(ValueError, match="children"):
        collector.add_card((ChunkNode(None, "p", None),))
