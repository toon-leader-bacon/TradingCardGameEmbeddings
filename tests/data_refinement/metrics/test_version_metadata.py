from pathlib import Path

import pytest
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data_refinement.metrics.version_metadata import (
    MetricVersionMetadata,
    MultiGameVersionMetadata,
    metadata_from_schema,
    multi_game_versions_from_schema,
    read_version_metadata,
    schema_with_multi_game_versions,
    schema_with_version_metadata,
    write_dataframe_with_multi_game_versions,
    write_dataframe_with_version_metadata,
)
from src.schema.game_id import GameId

_SCHEMA = pa.schema([("nocab_uuid", pa.string())])


class TestSchemaWithVersionMetadata:
    def test_round_trips_through_metadata_from_schema(self) -> None:
        metadata = MetricVersionMetadata(game=GameId.GWENT, card_binder_version="v1")

        schema = schema_with_version_metadata(_SCHEMA, metadata)

        assert metadata_from_schema(schema) == metadata

    def test_round_trips_requires_deck_box_when_true(self) -> None:
        metadata = MetricVersionMetadata(
            game=GameId.MTG, card_binder_version="v1", requires_deck_box=True
        )

        schema = schema_with_version_metadata(_SCHEMA, metadata)

        assert metadata_from_schema(schema) == metadata

    def test_preserves_existing_schema_metadata(self) -> None:
        schema = _SCHEMA.with_metadata({b"unrelated": b"kept"})
        metadata = MetricVersionMetadata(game=GameId.GWENT, card_binder_version="v1")

        new_schema = schema_with_version_metadata(schema, metadata)

        assert new_schema.metadata[b"unrelated"] == b"kept"
        assert metadata_from_schema(new_schema) == metadata

    def test_does_not_mutate_the_original_schema(self) -> None:
        metadata = MetricVersionMetadata(game=GameId.GWENT, card_binder_version="v1")

        schema_with_version_metadata(_SCHEMA, metadata)

        assert _SCHEMA.metadata is None


class TestMetadataFromSchema:
    def test_none_for_a_schema_with_no_metadata(self) -> None:
        assert metadata_from_schema(_SCHEMA) is None

    def test_none_for_a_schema_with_unrelated_metadata_only(self) -> None:
        schema = _SCHEMA.with_metadata({b"unrelated": b"value"})

        assert metadata_from_schema(schema) is None

    def test_requires_deck_box_is_false_when_not_given(self) -> None:
        metadata = MetricVersionMetadata(game=GameId.MTG, card_binder_version="v1")
        schema = schema_with_version_metadata(_SCHEMA, metadata)

        assert metadata_from_schema(schema).requires_deck_box is False

    def test_requires_deck_box_defaults_to_false_for_a_legacy_schema(self) -> None:
        # A schema stamped before requires_deck_box existed carries
        # game/card_binder_version but no requires_deck_box key at all -
        # must default to False, not raise or mis-parse.
        schema = _SCHEMA.with_metadata(
            {b"game": GameId.MTG.value.encode(), b"card_binder_version": b"v1"}
        )

        metadata = metadata_from_schema(schema)

        assert metadata.requires_deck_box is False


class TestReadVersionMetadata:
    def test_reads_what_write_dataframe_with_version_metadata_wrote(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "metric.parquet"
        metadata = MetricVersionMetadata(
            game=GameId.DOMINION, card_binder_version="v1", requires_deck_box=True
        )

        write_dataframe_with_version_metadata(
            pd.DataFrame({"nocab_uuid": ["a", "b"]}), path, metadata
        )

        assert read_version_metadata(path) == metadata

    def test_none_for_a_file_with_no_embedded_metadata(self, tmp_path: Path) -> None:
        path = tmp_path / "metric.parquet"
        pq.write_table(pa.Table.from_pydict({"nocab_uuid": ["a"]}), path)

        assert read_version_metadata(path) is None


class TestWriteDataframeWithVersionMetadata:
    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "metric.parquet"
        metadata = MetricVersionMetadata(game=GameId.MTG, card_binder_version="v1")

        write_dataframe_with_version_metadata(
            pd.DataFrame({"nocab_uuid": ["a"]}), path, metadata
        )

        assert path.exists()

    def test_writes_every_row(self, tmp_path: Path) -> None:
        path = tmp_path / "metric.parquet"
        metadata = MetricVersionMetadata(game=GameId.MTG, card_binder_version="v1")

        write_dataframe_with_version_metadata(
            pd.DataFrame({"nocab_uuid": ["a", "b", "c"]}), path, metadata
        )

        assert len(pd.read_parquet(path)) == 3


class TestMultiGameVersions:
    def test_round_trips_through_a_schema(self) -> None:
        metadata = MultiGameVersionMetadata({GameId.GWENT: "v1", GameId.MTG: "v2"})

        schema = schema_with_multi_game_versions(_SCHEMA, metadata)

        assert multi_game_versions_from_schema(schema) == metadata

    def test_a_single_game_file_has_none(self) -> None:
        single = schema_with_version_metadata(
            _SCHEMA, MetricVersionMetadata(GameId.GWENT, "v1")
        )

        assert multi_game_versions_from_schema(single) is None
        assert multi_game_versions_from_schema(_SCHEMA) is None

    @pytest.mark.parametrize(
        "stored", [b"not json", b'["a"]', b'{"gwent": 3}', b'{"no_such_game": "v"}']
    )
    def test_a_bad_stored_value_raises_value_error(self, stored: bytes) -> None:
        schema = _SCHEMA.with_metadata({b"card_binder_versions": stored})

        with pytest.raises(ValueError, match="card_binder_versions"):
            multi_game_versions_from_schema(schema)

    def test_the_dataframe_writer_embeds_the_versions(self, tmp_path: Path) -> None:
        path = tmp_path / "out" / "x.parquet"
        metadata = MultiGameVersionMetadata({GameId.GWENT: "v1"})

        write_dataframe_with_multi_game_versions(
            pd.DataFrame({"nocab_uuid": ["a"]}), path, metadata
        )

        schema = pq.ParquetFile(path).schema_arrow
        assert multi_game_versions_from_schema(schema) == metadata

    def test_does_not_disturb_single_game_metadata(self) -> None:
        single = MetricVersionMetadata(GameId.GWENT, "v1")
        schema = schema_with_version_metadata(_SCHEMA, single)

        stamped = schema_with_multi_game_versions(
            schema, MultiGameVersionMetadata({GameId.MTG: "v2"})
        )

        assert metadata_from_schema(stamped) == single

    def test_the_stored_mapping_is_a_copy(self) -> None:
        versions = {GameId.GWENT: "v1"}
        metadata = MultiGameVersionMetadata(versions)

        versions[GameId.MTG] = "v2"

        assert dict(metadata.card_binder_versions) == {GameId.GWENT: "v1"}


class TestDeckBoxNames:
    def test_a_box_name_round_trips(self) -> None:
        metadata = MetricVersionMetadata(
            GameId.DOMINION, "v1", requires_deck_box=True, deck_box="isotropic"
        )
        assert metadata_from_schema(
            schema_with_version_metadata(_SCHEMA, metadata)
        ) == (metadata)

    def test_a_legacy_deck_file_has_no_box_name(self) -> None:
        metadata = MetricVersionMetadata(GameId.MTG, "v1", requires_deck_box=True)
        read = metadata_from_schema(schema_with_version_metadata(_SCHEMA, metadata))
        assert read is not None and read.deck_box is None

    def test_a_box_name_needs_requires_deck_box(self) -> None:
        with pytest.raises(ValueError, match="requires_deck_box"):
            MetricVersionMetadata(GameId.MTG, "v1", deck_box="main")

    def test_a_name_outside_the_catalog_is_refused(self) -> None:
        with pytest.raises(ValueError, match="catalog"):
            MetricVersionMetadata(
                GameId.MTG, "v1", requires_deck_box=True, deck_box="x"
            )

    def test_a_box_of_another_game_is_refused(self) -> None:
        with pytest.raises(ValueError, match="holds no mtg decks"):
            MetricVersionMetadata(
                GameId.MTG, "v1", requires_deck_box=True, deck_box="isotropic"
            )

    def test_multi_game_box_names_round_trip(self) -> None:
        metadata = MultiGameVersionMetadata(
            {GameId.MTG: "v1", GameId.GWENT: "v2"}, {GameId.MTG: "main"}
        )
        schema = schema_with_multi_game_versions(_SCHEMA, metadata)
        assert multi_game_versions_from_schema(schema) == metadata

    def test_a_multi_game_box_for_a_game_without_a_version_is_refused(self) -> None:
        with pytest.raises(ValueError, match="without a card binder version"):
            MultiGameVersionMetadata({GameId.MTG: "v1"}, {GameId.GWENT: "main"})
