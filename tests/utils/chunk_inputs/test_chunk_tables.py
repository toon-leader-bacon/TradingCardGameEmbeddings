"""Tests for GameChunks, key_registry_of and ChunkTables."""

import dataclasses
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.key_tree import key_tree_of
from src.utils.chunk_inputs.game_chunks import (
    GameChunks,
    build_game_chunks,
    key_registry_of,
)
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import (
    GUNDAM_CARDS,
    MTG_CARDS,
    game_files,
    two_games,
)


class TestKeyRegistryOf:
    def test_every_games_keys_sorted_by_game_then_key(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        registry = key_registry_of({g: f.chunk_snapshot for g, f in files.items()})

        assert registry.names() == (
            (GameId.GUNDAM, "ap"),
            (GameId.GUNDAM, "cost"),
            (GameId.GUNDAM, "name"),
            (GameId.MTG, "cost"),
            (GameId.MTG, "name"),
            (GameId.MTG, "rarity"),
        )

    def test_a_snapshot_filed_under_another_game_is_refused(
        self, tmp_path: Path
    ) -> None:
        files = two_games(tmp_path)
        with pytest.raises(ValueError, match="filed under"):
            key_registry_of({GameId.POKEMON: files[GameId.MTG].chunk_snapshot})


class TestBuildGameChunks:
    def test_x_holds_every_chunk_and_a_zero_pad_row(self, tmp_path: Path) -> None:
        snapshot = two_games(tmp_path)[GameId.GUNDAM].chunk_snapshot
        registry = key_registry_of({GameId.GUNDAM: snapshot})
        encoder = frozen_encoder()

        chunks = build_game_chunks(snapshot, encoder, registry, CPU)

        assert chunks.pad_row == snapshot.chunk_count
        assert torch.equal(chunks.table[:-1], encoder.encode(snapshot.chunk_texts, CPU))
        assert torch.equal(
            chunks.table[-1],
            torch.zeros(chunks.table.shape[1], dtype=chunks.table.dtype),
        )

    def test_unknown_row_is_the_card_snapshots_sentinel(self, tmp_path: Path) -> None:
        snapshot = two_games(tmp_path)[GameId.GUNDAM].chunk_snapshot
        registry = key_registry_of({GameId.GUNDAM: snapshot})

        chunks = build_game_chunks(snapshot, frozen_encoder(), registry, CPU)

        assert chunks.unknown_row == snapshot.card_snapshot.unknown_index
        unknown_nodes = chunks.card_forest[chunks.unknown_row]
        assert bool((unknown_nodes == chunks.pad_row).all())

    def test_the_card_trees_stay_on_the_host_read_only(self, tmp_path: Path) -> None:
        snapshot = two_games(tmp_path)[GameId.GUNDAM].chunk_snapshot
        registry = key_registry_of({GameId.GUNDAM: snapshot})

        chunks = build_game_chunks(snapshot, frozen_encoder(), registry, CPU)

        assert isinstance(chunks.card_forest, np.ndarray)
        assert not chunks.card_forest.flags.writeable
        assert chunks.card_forest.shape == (snapshot.card_count, 3)  # Zaku: 3 fields
        assert chunks.card_count == snapshot.card_count
        assert "card_forest" not in chunks.device_parts

    def test_keys_and_masked_chunks_are_in_registry_ids(self, tmp_path: Path) -> None:
        snapshot = two_games(tmp_path)[GameId.GUNDAM].chunk_snapshot
        registry = key_registry_of({GameId.GUNDAM: snapshot})

        chunks = build_game_chunks(snapshot, frozen_encoder(), registry, CPU)

        for chunk_id, text in enumerate(snapshot.chunk_texts):
            key = snapshot.key_texts[snapshot.chunk_key_ids[chunk_id]]
            assert int(chunks.chunk_key_ids[chunk_id]) == registry.id_of(
                GameId.GUNDAM, key
            )
            assert text.startswith(f'"{key}":')
        cost = registry.id_of(GameId.GUNDAM, "cost")
        assert (
            snapshot.chunk_texts[int(chunks.masked_chunk_ids[cost])]
            == '"cost":"[MASK]"'
        )
        assert int(chunks.masked_chunk_ids[KeyRegistry.NO_KEY]) == chunks.pad_row
        assert int(chunks.chunk_key_ids[chunks.pad_row]) == KeyRegistry.NO_KEY

    def test_whole_card_chunks_have_no_key(self, tmp_path: Path) -> None:
        snapshot = two_games(tmp_path, ChunkerKind.WHOLE_CARD)[
            GameId.GUNDAM
        ].chunk_snapshot
        registry = key_registry_of({GameId.GUNDAM: snapshot})

        chunks = build_game_chunks(snapshot, frozen_encoder(), registry, CPU)

        assert chunks.card_forest.shape[1] == 1
        assert torch.equal(chunks.chunk_key_ids, torch.zeros_like(chunks.chunk_key_ids))

    def test_a_registry_holding_some_of_a_games_keys_is_refused(
        self, tmp_path: Path
    ) -> None:
        snapshot = two_games(tmp_path)[GameId.GUNDAM].chunk_snapshot
        partial = KeyRegistry([(GameId.GUNDAM, snapshot.key_texts[0])])

        with pytest.raises(ValueError, match="lacks gundam keys"):
            build_game_chunks(snapshot, frozen_encoder(), partial, CPU)

    def test_a_game_the_registry_never_saw_has_no_keys(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        mtg_only = key_registry_of({GameId.MTG: files[GameId.MTG].chunk_snapshot})

        chunks = build_game_chunks(
            files[GameId.GUNDAM].chunk_snapshot, frozen_encoder(), mtg_only, CPU
        )

        assert torch.equal(chunks.chunk_key_ids, torch.zeros_like(chunks.chunk_key_ids))
        assert chunks.masked_chunk_ids.tolist() == [chunks.pad_row] * len(mtg_only)


class TestChunkTables:
    def test_build_gives_every_game_against_one_registry(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        encoder = frozen_encoder()

        tables = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in files.items()}, encoder, CPU
        )

        assert set(tables.games) == {GameId.MTG, GameId.GUNDAM}
        assert tables.frozen_stages == encoder.fingerprint
        assert tables.chunker == (ChunkerKind.FIELD, 1)
        assert tables.device == CPU
        assert tables.chunks_of(GameId.GUNDAM).game is GameId.GUNDAM

    def test_an_unknown_game_is_refused(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = ChunkTables.build(
            {GameId.MTG: files[GameId.MTG].chunk_snapshot}, frozen_encoder(), CPU
        )

        with pytest.raises(ValueError, match="no X for gundam"):
            tables.chunks_of(GameId.GUNDAM)

    def test_chunks_of_another_registry_are_refused(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        snapshots = {g: f.chunk_snapshot for g, f in files.items()}
        tables = ChunkTables.build(snapshots, frozen_encoder(), CPU)
        gundam_only = key_registry_of(
            {GameId.GUNDAM: files[GameId.GUNDAM].chunk_snapshot}
        )
        foreign = build_game_chunks(
            files[GameId.GUNDAM].chunk_snapshot, frozen_encoder(), gundam_only, CPU
        )

        with pytest.raises(ValueError, match="another registry"):
            ChunkTables(
                tables.registry,
                tables.frozen_stages,
                {GameId.GUNDAM: foreign},
                tables.key_tree,
                foreign.table,
            )

    def test_build_for_model_keeps_the_models_registry(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        snapshots = {g: f.chunk_snapshot for g, f in files.items()}
        mtg_only = key_registry_of({GameId.MTG: files[GameId.MTG].chunk_snapshot})
        encoder = frozen_encoder()

        tables = ChunkTables.build_for_model(snapshots, encoder, mtg_only, CPU)

        assert tables.registry == mtg_only
        assert tables.frozen_stages == encoder.fingerprint
        mtg = tables.chunks_of(GameId.MTG)
        assert bool((mtg.chunk_key_ids[:-1] != KeyRegistry.NO_KEY).any())
        gundam = tables.chunks_of(GameId.GUNDAM).chunk_key_ids
        assert torch.equal(gundam, torch.zeros_like(gundam))

    def test_no_games_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no games"):
            ChunkTables(
                KeyRegistry([]),
                frozen_encoder().fingerprint,
                {},
                key_tree_of({}, KeyRegistry([])),
                torch.empty((0, frozen_encoder().output_dim), dtype=torch.float16),
            )


_NESTED_CARDS = [
    {"name": "Pika", "attacks": [{"name": "Zap", "cost": ["L"]}]},
    {"name": "Plain"},
    {},
]


class TestRunTable:
    def test_each_games_table_is_a_view_of_the_run_table(self, tmp_path: Path) -> None:
        tables = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in two_games(tmp_path).items()},
            frozen_encoder(),
            CPU,
        )

        for game, chunks in tables.games.items():
            start = tables.chunk_starts[game]
            rows = tables.run_table[start : start + chunks.table.shape[0]]
            assert chunks.table.data_ptr() == rows.data_ptr()
            assert torch.equal(chunks.table, rows)
        assert tables.pad_id == tables.run_table.shape[0] - 1
        assert not tables.run_table[tables.pad_id].any()
        assert torch.equal(
            tables.run_chunk_key_ids,
            torch.cat([c.chunk_key_ids for c in tables.games.values()]),
        )

    def test_a_run_table_the_games_do_not_tile_is_refused(self, tmp_path: Path) -> None:
        tables = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in two_games(tmp_path).items()},
            frozen_encoder(),
            CPU,
        )

        with pytest.raises(ValueError, match="not the run table's view"):
            ChunkTables(
                tables.registry,
                tables.frozen_stages,
                tables.games,
                tables.key_tree,
                tables.run_table.clone(),
            )
        with pytest.raises(ValueError, match="rows"):
            ChunkTables(
                tables.registry,
                tables.frozen_stages,
                tables.games,
                tables.key_tree,
                tables.run_table[:-1],
            )


class TestCardForest:
    def test_a_tree_cards_forest_is_every_node_of_its_tree(
        self, tmp_path: Path
    ) -> None:
        files = game_files(tmp_path, GameId.POKEMON, _NESTED_CARDS, ChunkerKind.TREE)
        snapshot = files.chunk_snapshot
        registry = key_registry_of({GameId.POKEMON: snapshot})
        chunks = build_game_chunks(snapshot, frozen_encoder(), registry, CPU)
        tree = chunker_of(ChunkerKind.TREE)

        for row, uuid in enumerate(files.card_snapshot.card_uuids):
            ids = [int(c) for c in chunks.card_forest[row] if c != chunks.pad_row]
            texts = [snapshot.chunk_texts[c] for c in ids]
            if row == files.card_snapshot.unknown_index:
                assert texts == []
                continue
            card = files.binder.get_by_uuid(uuid)
            assert texts == [node.text for node in tree.chunk_tree_of(card)]

    @pytest.mark.parametrize("kind", [ChunkerKind.FIELD, ChunkerKind.WHOLE_CARD])
    def test_a_field_or_whole_card_forest_is_its_chunks(
        self, tmp_path: Path, kind: ChunkerKind
    ) -> None:
        files = two_games(tmp_path, kind)
        tables = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in files.items()}, frozen_encoder(), CPU
        )

        for game, chunks in tables.games.items():
            snapshot = files[game].chunk_snapshot
            offsets, ids = snapshot.card_offsets, snapshot.card_chunk_ids
            for row in range(chunks.card_count):
                nodes = [int(c) for c in chunks.card_forest[row] if c != chunks.pad_row]
                assert nodes == ids[offsets[row] : offsets[row + 1]].tolist()

    def test_the_tables_hold_the_key_tree(self, tmp_path: Path) -> None:
        files = game_files(tmp_path, GameId.POKEMON, _NESTED_CARDS, ChunkerKind.TREE)
        tables = ChunkTables.build(
            {GameId.POKEMON: files.chunk_snapshot}, frozen_encoder(), CPU
        )
        registry = tables.registry
        cost = registry.id_of(GameId.POKEMON, "attacks[*].cost")

        assert tables.key_tree.ancestors_of(cost) == (
            registry.id_of(GameId.POKEMON, "attacks[*]"),
            registry.id_of(GameId.POKEMON, "attacks"),
        )


class TestGameChunksRefuses:
    def _parts(self, tmp_path: Path) -> GameChunks:
        snapshot = two_games(tmp_path)[GameId.GUNDAM].chunk_snapshot
        registry = key_registry_of({GameId.GUNDAM: snapshot})
        return build_game_chunks(snapshot, frozen_encoder(), registry, CPU)

    @pytest.mark.parametrize(
        "field, change, message",
        [
            ("table", lambda t: t.float(), "table is"),
            ("chunk_key_ids", lambda t: t[:-1], "chunk_key_ids is"),
            ("masked_chunk_ids", lambda t: t.long(), "masked_chunk_ids is"),
            ("chunk_key_ids", lambda t: t.to("meta"), "chunk_key_ids is"),
            ("card_forest", lambda a: a[:, :0], "card_forest is"),
            ("card_forest", lambda a: a.astype(np.int64), "card_forest is"),
        ],
    )
    def test_parts_that_disagree(
        self,
        tmp_path: Path,
        field: str,
        change: Callable[[Any], Any],
        message: str,
    ) -> None:
        chunks = self._parts(tmp_path)
        with pytest.raises(ValueError, match=message):
            dataclasses.replace(chunks, **{field: change(getattr(chunks, field))})

    @pytest.mark.parametrize("row", [-1, 4])
    def test_an_unknown_row_outside_the_cards(self, tmp_path: Path, row: int) -> None:
        chunks = self._parts(tmp_path)
        with pytest.raises(ValueError, match="unknown_row"):
            dataclasses.replace(chunks, unknown_row=row)


class TestChunkTablesRefuses:
    def test_a_game_filed_under_another(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = ChunkTables.build(
            {GameId.MTG: files[GameId.MTG].chunk_snapshot}, frozen_encoder(), CPU
        )

        with pytest.raises(ValueError, match="filed under pokemon"):
            ChunkTables(
                tables.registry,
                tables.frozen_stages,
                {GameId.POKEMON: tables.chunks_of(GameId.MTG)},
                tables.key_tree,
                tables.run_table,
            )

    def test_another_width(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = ChunkTables.build(
            {GameId.MTG: files[GameId.MTG].chunk_snapshot}, frozen_encoder(), CPU
        )
        wider = dataclasses.replace(
            tables.frozen_stages, width=tables.frozen_stages.width + 1
        )

        with pytest.raises(ValueError, match="width"):
            ChunkTables(
                tables.registry, wider, tables.games, tables.key_tree, tables.run_table
            )

    def test_two_chunkers(self, tmp_path: Path) -> None:
        field = game_files(tmp_path / "f", GameId.MTG, MTG_CARDS, ChunkerKind.FIELD)
        whole = game_files(
            tmp_path / "w", GameId.GUNDAM, GUNDAM_CARDS, ChunkerKind.WHOLE_CARD
        )

        with pytest.raises(ValueError, match="chunked 2 ways"):
            ChunkTables.build(
                {GameId.MTG: field.chunk_snapshot, GameId.GUNDAM: whole.chunk_snapshot},
                frozen_encoder(),
                CPU,
            )

    def test_two_devices(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        snapshots = {g: f.chunk_snapshot for g, f in files.items()}
        registry = key_registry_of(snapshots)
        encoder = frozen_encoder()
        games = {
            GameId.MTG: build_game_chunks(
                snapshots[GameId.MTG], encoder, registry, CPU
            ),
            GameId.GUNDAM: build_game_chunks(
                snapshots[GameId.GUNDAM], encoder, registry, torch.device("meta")
            ),
        }

        with pytest.raises(ValueError, match="2 devices"):
            ChunkTables(
                registry,
                encoder.fingerprint,
                games,
                key_tree_of(snapshots, registry),
                games[GameId.MTG].table,
            )
