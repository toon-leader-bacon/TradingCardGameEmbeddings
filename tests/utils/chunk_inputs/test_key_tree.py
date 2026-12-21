"""Tests for src/utils/chunk_inputs/key_tree.py."""

from pathlib import Path

import numpy as np
import pytest

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.game_id import GameId
from src.utils.chunk_inputs.game_chunks import key_registry_of
from src.utils.chunk_inputs.key_tree import KeyTree, key_tree_of
from tests.utils.chunk_inputs.chunk_input_fakes import game_files

# Pokemon-shaped cards: attacks open into items and their fields
_CARDS = [
    {"name": "Pika", "attacks": [{"name": "Zap", "cost": ["L"]}]},
    {"name": "Char", "attacks": [{"name": "Burn", "cost": ["R", "C"]}], "hp": 70},
    {"name": "Plain"},
]


def _tree_and_registry(
    tmp_path: Path, kind: ChunkerKind = ChunkerKind.TREE
) -> tuple[KeyTree, KeyRegistry]:
    files = game_files(tmp_path, GameId.POKEMON, _CARDS, kind)
    snapshots = {GameId.POKEMON: files.chunk_snapshot}
    registry = key_registry_of(snapshots)
    return key_tree_of(snapshots, registry), registry


def _id(registry: KeyRegistry, key: str) -> int:
    return registry.id_of(GameId.POKEMON, key)


class TestKeyTreeOf:
    def test_a_deep_keys_ancestors_nearest_first(self, tmp_path: Path) -> None:
        tree, registry = _tree_and_registry(tmp_path)

        ancestors = tree.ancestors_of(_id(registry, "attacks[*].cost"))

        assert ancestors == (_id(registry, "attacks[*]"), _id(registry, "attacks"))

    def test_a_keys_descendants(self, tmp_path: Path) -> None:
        tree, registry = _tree_and_registry(tmp_path)

        descendants = tree.descendants_of(_id(registry, "attacks"))

        assert set(descendants) == {
            _id(registry, "attacks[*]"),
            _id(registry, "attacks[*].name"),
            _id(registry, "attacks[*].cost"),
        }
        assert list(descendants) == sorted(descendants)

    def test_top_level_keys_have_no_ancestors(self, tmp_path: Path) -> None:
        tree, registry = _tree_and_registry(tmp_path)

        for key in ("name", "attacks", "hp"):
            assert tree.ancestors_of(_id(registry, key)) == ()

    def test_a_field_runs_keys_are_all_top_level(self, tmp_path: Path) -> None:
        tree, registry = _tree_and_registry(tmp_path, ChunkerKind.FIELD)

        assert set(tree.parents.tolist()) == {KeyRegistry.NO_KEY}
        assert len(tree.parents) == len(registry)

    def test_a_registry_without_the_game_adds_no_parents(self, tmp_path: Path) -> None:
        files = game_files(tmp_path, GameId.POKEMON, _CARDS)

        tree = key_tree_of({GameId.POKEMON: files.chunk_snapshot}, KeyRegistry([]))

        assert tree.parents.tolist() == [KeyRegistry.NO_KEY]

    def test_the_parents_are_read_only(self, tmp_path: Path) -> None:
        tree, _ = _tree_and_registry(tmp_path)

        with pytest.raises(ValueError):
            tree.parents[1] = 2


class TestKeyTree:
    def test_a_cycle_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cycle"):
            KeyTree(np.array([0, 2, 1], dtype=np.int32))

    def test_a_parent_outside_the_registry_is_refused(self) -> None:
        with pytest.raises(ValueError, match="registry id"):
            KeyTree(np.array([0, 5], dtype=np.int32))

    def test_another_dtype_is_refused(self) -> None:
        with pytest.raises(ValueError, match="int32"):
            KeyTree(np.array([0, 0], dtype=np.int64))

    def test_a_parent_for_no_key_is_refused(self) -> None:
        with pytest.raises(ValueError, match="NO_KEY"):
            KeyTree(np.array([1, 0], dtype=np.int32))


class TestSubtreeMask:
    def test_a_key_selects_itself_and_its_descendants(self, tmp_path: Path) -> None:
        tree, registry = _tree_and_registry(tmp_path)
        attacks = _id(registry, "attacks")

        mask = tree.subtree_mask([attacks])

        expected = {attacks, *tree.descendants_of(attacks)}
        assert set(np.flatnonzero(mask).tolist()) == expected

    def test_several_keys_and_none(self, tmp_path: Path) -> None:
        tree, registry = _tree_and_registry(tmp_path)
        keys = [_id(registry, "attacks[*].cost"), _id(registry, "hp")]

        assert set(np.flatnonzero(tree.subtree_mask(keys)).tolist()) == set(keys)
        assert not tree.subtree_mask([]).any()

    def test_no_key_selects_nothing(self, tmp_path: Path) -> None:
        tree, _ = _tree_and_registry(tmp_path)

        assert not tree.subtree_mask([KeyRegistry.NO_KEY]).any()
