"""Tests for ForestShapes, forest_shapes_of and frontiers_of."""

from pathlib import Path

import numpy as np
import pytest

from src.data_refinement.card_chunking.card_tree import ChunkNode
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    AllLeaves,
    FrontierDepth,
    Levels,
)
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.forest_shapes import (
    ForestShapes,
    _frontier_sizes_of,
    forest_shapes_of,
)
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import (
    GUNDAM_CARDS,
    GameFiles,
    game_files,
    two_games,
)

_NESTED_CARDS = [
    {
        "name": "Pika",
        "attacks": [{"name": "Zap", "cost": ["L", "C"]}, {"name": "Tail"}],
        "hp": 60,
    },
    {"name": "Plain", "faces": {"front": "f", "back": {"art": "a"}}},
    {},
]
_DEPTHS: tuple[FrontierDepth, ...] = (ROOT_DEPTH, FIELD_DEPTH, Levels(2), AllLeaves())


def _tree_run(tmp_path: Path) -> tuple[dict[GameId, GameFiles], ChunkTables]:
    files = {
        GameId.GUNDAM: game_files(
            tmp_path, GameId.GUNDAM, GUNDAM_CARDS, ChunkerKind.TREE
        ),
        GameId.POKEMON: game_files(
            tmp_path, GameId.POKEMON, _NESTED_CARDS, ChunkerKind.TREE
        ),
    }
    tables = ChunkTables.build(
        {g: f.chunk_snapshot for g, f in files.items()}, frozen_encoder(), CPU
    )
    return files, tables


def _shapes(files: dict[GameId, GameFiles], tables: ChunkTables) -> ForestShapes:
    snapshots = {g: f.chunk_snapshot for g, f in files.items()}
    return forest_shapes_of(snapshots, tables, _DEPTHS)


def _expected_texts(tree: tuple[ChunkNode, ...], depth: FrontierDepth) -> list[str]:
    """The root's frontier at depth, walked on the tree's own nodes (none
    for an empty tree)."""
    if not tree:
        return []
    children = {
        i: [j for j, n in enumerate(tree) if n.parent == i] for i in range(len(tree))
    }
    frontier = [0]
    levels = len(tree) if isinstance(depth, AllLeaves) else depth.count
    for _ in range(levels):
        frontier = [c for i in frontier for c in (children[i] or [i])]
    return [tree[i].text for i in frontier]


def _texts_of(
    files: dict[GameId, GameFiles], tables: ChunkTables, ids: np.ndarray
) -> list[str]:
    """Run-wide ids as the texts they stand for."""
    result = []
    for chunk_id in ids:
        game = max(
            (g for g, s in tables.chunk_starts.items() if s <= chunk_id),
            key=lambda g: tables.chunk_starts[g],
        )
        result.append(
            files[game].chunk_snapshot.chunk_texts[chunk_id - tables.chunk_starts[game]]
        )
    return result


class TestCardPointers:
    @pytest.mark.parametrize("depth", _DEPTHS)
    def test_a_tree_cards_pointers_are_its_roots_frontier(
        self, tmp_path: Path, depth: FrontierDepth
    ) -> None:
        files, tables = _tree_run(tmp_path)
        shapes = _shapes(files, tables)
        tree_chunker = chunker_of(ChunkerKind.TREE)

        for game, game_file in files.items():
            snapshot = game_file.card_snapshot
            cards = shapes.cards_of(game, np.arange(snapshot.card_count))
            pointers = shapes.pointers_at(depth, cards)
            for row, uuid in enumerate(snapshot.card_uuids):
                ids = pointers.ids[pointers.offsets[row] : pointers.offsets[row + 1]]
                if row == snapshot.unknown_index:
                    assert len(ids) == 0
                    continue
                tree = tree_chunker.chunk_tree_of(game_file.binder.get_by_uuid(uuid))
                assert _texts_of(files, tables, ids) == _expected_texts(tree, depth)

    def test_base_depth_1_is_the_snapshots_card_chunks_in_run_wide_ids(
        self, tmp_path: Path
    ) -> None:
        for kind in (ChunkerKind.FIELD, ChunkerKind.TREE):
            files = two_games(tmp_path / kind.value, kind)
            snapshots = {g: f.chunk_snapshot for g, f in files.items()}
            tables = ChunkTables.build(snapshots, frozen_encoder(), CPU)
            shapes = forest_shapes_of(snapshots, tables, {FIELD_DEPTH})

            for game, chunks in tables.games.items():
                cards = shapes.cards_of(game, np.arange(chunks.card_count))
                pointers = shapes.pointers_at(FIELD_DEPTH, cards)
                offsets, ids = (
                    snapshots[game].card_offsets,
                    snapshots[game].card_chunk_ids,
                )
                expected = [
                    [int(c) + tables.chunk_starts[game] for c in ids[start:stop]]
                    for start, stop in zip(offsets[:-1], offsets[1:])
                ]
                got = [
                    pointers.ids[pointers.offsets[r] : pointers.offsets[r + 1]].tolist()
                    for r in range(chunks.card_count)
                ]
                assert got == expected

    def test_a_field_run_reads_its_fields_at_every_depth_but_0(
        self, tmp_path: Path
    ) -> None:
        files = two_games(tmp_path)
        snapshots = {g: f.chunk_snapshot for g, f in files.items()}
        tables = ChunkTables.build(snapshots, frozen_encoder(), CPU)
        shapes = forest_shapes_of(snapshots, tables, {FIELD_DEPTH, AllLeaves()})

        assert shapes.max_depth == 0
        assert np.array_equal(
            shapes.card_pointers[FIELD_DEPTH].ids, shapes.card_pointers[AllLeaves()].ids
        )
        with pytest.raises(ValueError, match="have none"):
            forest_shapes_of(snapshots, tables, {ROOT_DEPTH})

    def test_a_base_depth_the_run_did_not_build_is_refused(
        self, tmp_path: Path
    ) -> None:
        files, tables = _tree_run(tmp_path)
        shapes = forest_shapes_of(
            {g: f.chunk_snapshot for g, f in files.items()}, tables, {FIELD_DEPTH}
        )

        with pytest.raises(ValueError, match="not one of the run's"):
            shapes.pointers_at(ROOT_DEPTH, np.array([0]))


class TestFrontiers:
    def test_frontier_sizes_are_the_frontiers_lengths(self, tmp_path: Path) -> None:
        files, tables = _tree_run(tmp_path)
        shapes = _shapes(files, tables)
        every_id = np.arange(shapes.pad_id + 1)

        for depth in (*_DEPTHS, Levels(9)):
            frontiers = shapes.frontiers_of(every_id, depth)
            assert np.array_equal(
                frontiers.lengths, shapes.frontier_sizes_of(every_id, depth)
            )

    def test_the_deepest_tree_sets_max_depth(self, tmp_path: Path) -> None:
        files, tables = _tree_run(tmp_path)

        # root -> faces -> faces.back -> faces.back.art
        assert _shapes(files, tables).max_depth == 3

    def test_a_one_child_tail_still_counts_its_depth(self, tmp_path: Path) -> None:
        # root -> {name, a}; a -> a.b -> a.b.c: sizes stop changing at depth 1
        files = {
            GameId.MTG: game_files(
                tmp_path,
                GameId.MTG,
                [{"name": "x", "a": {"b": {"c": "d"}}}],
                ChunkerKind.TREE,
            )
        }
        tables = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in files.items()}, frozen_encoder(), CPU
        )
        shapes = _shapes(files, tables)
        row = 1 - files[GameId.MTG].card_snapshot.unknown_index  # the one real card
        root = shapes.pointers_at(ROOT_DEPTH, np.array([row])).ids

        assert shapes.max_depth == 3
        leaves = _texts_of(files, tables, shapes.frontiers_of(root, AllLeaves()).ids)
        assert leaves == ['"name":"x"', '"a.b.c":"d"']

    def test_a_cycle_is_refused(self) -> None:
        one_child_loop = CsrIds.of_lengths(np.array([1, 1]), np.array([1, 0]))

        with pytest.raises(ValueError, match="cycle"):
            _frontier_sizes_of(one_child_loop)

    def test_run_wide_ids_hold_each_games_key_ids(self, tmp_path: Path) -> None:
        files, tables = _tree_run(tmp_path)
        shapes = _shapes(files, tables)

        for game, chunks in tables.games.items():
            start = tables.chunk_starts[game]
            assert np.array_equal(
                shapes.chunk_key_ids[start : start + chunks.table.shape[0]],
                chunks.chunk_key_ids.numpy(),
            )


class TestWidths:
    @pytest.mark.parametrize("depth", _DEPTHS)
    def test_narrowest_and_widest_cards_bound_every_real_card(
        self, tmp_path: Path, depth: FrontierDepth
    ) -> None:
        shapes = _shapes(*_tree_run(tmp_path))
        lengths = shapes.card_pointers[depth].lengths[~shapes.unknown_cards]

        assert shapes.narrowest_card(depth) == max(int(lengths.min()), 1)
        assert shapes.widest_card(depth) == int(lengths.max())


class TestRefuses:
    def test_no_base_depth(self, tmp_path: Path) -> None:
        files, tables = _tree_run(tmp_path)

        with pytest.raises(ValueError, match="one base depth"):
            forest_shapes_of(
                {g: f.chunk_snapshot for g, f in files.items()}, tables, ()
            )

    def test_snapshots_of_other_games(self, tmp_path: Path) -> None:
        files, tables = _tree_run(tmp_path)

        with pytest.raises(ValueError, match="snapshots are"):
            forest_shapes_of(
                {GameId.GUNDAM: files[GameId.GUNDAM].chunk_snapshot},
                tables,
                {FIELD_DEPTH},
            )

    def test_another_snapshot_of_a_game(self, tmp_path: Path) -> None:
        files, tables = _tree_run(tmp_path)
        other = game_files(
            tmp_path / "other", GameId.POKEMON, _NESTED_CARDS, ChunkerKind.TREE, "salt"
        )
        snapshots = {
            GameId.GUNDAM: files[GameId.GUNDAM].chunk_snapshot,
            GameId.POKEMON: other.chunk_snapshot,
        }

        with pytest.raises(ValueError, match="other snapshots"):
            forest_shapes_of(snapshots, tables, {FIELD_DEPTH})
