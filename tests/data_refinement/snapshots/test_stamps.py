import pytest

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.snapshots.stamps import (
    CardSnapshotStamp,
    ChunkSnapshotStamp,
    DeckSnapshotStamp,
    StaleSnapshotError,
)

_CARD_STAMP = CardSnapshotStamp(card_binder_version="binder-v1", format_version=1)
_DECK_STAMP = DeckSnapshotStamp(
    card_snapshot=_CARD_STAMP, deck_box_version="box-v1", format_version=1
)
_CHUNK_STAMP = ChunkSnapshotStamp(
    card_snapshot=_CARD_STAMP,
    chunker=ChunkerKind.FIELD,
    chunker_version=3,
    format_version=1,
)


class TestRoundTrip:
    def test_a_card_stamp_round_trips(self) -> None:
        metadata = _CARD_STAMP.to_schema_metadata()
        assert CardSnapshotStamp.from_schema_metadata(metadata) == _CARD_STAMP

    def test_a_deck_stamp_round_trips_with_its_card_stamp(self) -> None:
        metadata = _DECK_STAMP.to_schema_metadata()
        assert DeckSnapshotStamp.from_schema_metadata(metadata) == _DECK_STAMP

    def test_a_deck_stamps_metadata_also_reads_as_its_card_stamp(self) -> None:
        metadata = _DECK_STAMP.to_schema_metadata()
        assert CardSnapshotStamp.from_schema_metadata(metadata) == _CARD_STAMP


class TestUnreadable:
    def test_no_metadata_is_stale(self) -> None:
        with pytest.raises(StaleSnapshotError, match="build_training_snapshots"):
            CardSnapshotStamp.from_schema_metadata(None)

    def test_a_missing_key_is_stale(self) -> None:
        with pytest.raises(StaleSnapshotError):
            DeckSnapshotStamp.from_schema_metadata(_CARD_STAMP.to_schema_metadata())

    def test_a_non_integer_format_is_stale(self) -> None:
        metadata = _CARD_STAMP.to_schema_metadata()
        metadata[b"card_snapshot_format_version"] = b"one"
        with pytest.raises(StaleSnapshotError, match="not an integer"):
            CardSnapshotStamp.from_schema_metadata(metadata)

    def test_non_utf8_text_is_stale(self) -> None:
        metadata = _CARD_STAMP.to_schema_metadata()
        metadata[b"card_binder_version"] = b"\xff\xfe"
        with pytest.raises(StaleSnapshotError, match="unreadable"):
            CardSnapshotStamp.from_schema_metadata(metadata)


class TestChunkStamp:
    def test_a_chunk_stamp_round_trips_with_its_card_stamp(self) -> None:
        metadata = _CHUNK_STAMP.to_schema_metadata()
        assert ChunkSnapshotStamp.from_schema_metadata(metadata) == _CHUNK_STAMP
        assert CardSnapshotStamp.from_schema_metadata(metadata) == _CARD_STAMP

    def test_an_unknown_chunker_is_stale(self) -> None:
        metadata = _CHUNK_STAMP.to_schema_metadata()
        metadata[b"chunker"] = b"sentence"
        with pytest.raises(StaleSnapshotError, match="unknown chunker"):
            ChunkSnapshotStamp.from_schema_metadata(metadata)

    def test_a_card_stamp_alone_is_stale(self) -> None:
        with pytest.raises(StaleSnapshotError):
            ChunkSnapshotStamp.from_schema_metadata(_CARD_STAMP.to_schema_metadata())


class TestJsonObjects:
    def test_a_card_stamp_round_trips(self) -> None:
        value = _CARD_STAMP.to_json_object()
        assert CardSnapshotStamp.from_json_object(value) == _CARD_STAMP

    def test_a_deck_stamp_round_trips_with_its_card_stamp(self) -> None:
        value = _DECK_STAMP.to_json_object()
        assert value["card_snapshot"] == _CARD_STAMP.to_json_object()
        assert DeckSnapshotStamp.from_json_object(value) == _DECK_STAMP

    def test_a_non_object_is_refused(self) -> None:
        with pytest.raises(TypeError, match="expected an object"):
            CardSnapshotStamp.from_json_object(["binder-v1", 1])

    def test_a_missing_field_is_refused(self) -> None:
        with pytest.raises(TypeError, match="format_version"):
            CardSnapshotStamp.from_json_object({"card_binder_version": "binder-v1"})

    def test_a_mistyped_nested_field_is_refused(self) -> None:
        value = _DECK_STAMP.to_json_object()
        value["card_snapshot"] = {
            "card_binder_version": "binder-v1",
            "format_version": "1",
        }
        with pytest.raises(TypeError, match="format_version"):
            DeckSnapshotStamp.from_json_object(value)
