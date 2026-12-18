"""Tests for ChunkBatch and KeyRegistry."""

import pytest
import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.game_id import GameId


def _batch(cards: int = 2, slots: int = 3, width: int = 4) -> ChunkBatch:
    return ChunkBatch(
        torch.zeros(cards, slots, width),
        torch.ones(cards, slots),
        torch.zeros(cards, slots, dtype=torch.int32),
    )


class TestChunkBatch:
    def test_a_consistent_batch_reports_its_sizes(self) -> None:
        batch = _batch(2, 3, 4)

        assert batch.card_count == 2
        assert batch.width == 4

    @pytest.mark.parametrize(
        "vectors, weights, key_ids, message",
        [
            (
                torch.zeros(2, 3, 4, dtype=torch.float16),
                torch.ones(2, 3),
                torch.zeros(2, 3, dtype=torch.int32),
                "vectors",
            ),
            (
                torch.zeros(2, 3, 4),
                torch.ones(2, 4),
                torch.zeros(2, 3, dtype=torch.int32),
                "weights",
            ),
            (
                torch.zeros(2, 3, 4),
                torch.ones(2, 3),
                torch.zeros(2, 3, dtype=torch.int64),
                "key_ids",
            ),
            (
                torch.zeros(2, 4),
                torch.ones(2, 3),
                torch.zeros(2, 3, dtype=torch.int32),
                "vectors",
            ),
        ],
    )
    def test_disagreeing_parts_are_refused(
        self,
        vectors: torch.Tensor,
        weights: torch.Tensor,
        key_ids: torch.Tensor,
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            ChunkBatch(vectors, weights, key_ids)


class TestKeyRegistry:
    _NAMES = [(GameId.MTG, "cost"), (GameId.MTG, "name"), (GameId.GUNDAM, "cost")]

    def test_ids_start_at_one_in_name_order(self) -> None:
        registry = KeyRegistry(self._NAMES)

        assert [registry.id_of(game, key) for game, key in self._NAMES] == [1, 2, 3]
        assert len(registry) == 4
        assert registry.names() == tuple(self._NAMES)

    def test_none_and_unknown_names_are_no_key(self) -> None:
        registry = KeyRegistry(self._NAMES)

        assert registry.id_of(GameId.MTG, None) == KeyRegistry.NO_KEY
        assert registry.id_of(GameId.MTG, "power") == KeyRegistry.NO_KEY
        assert registry.id_of(GameId.POKEMON, "cost") == KeyRegistry.NO_KEY

    def test_holds_game_names_the_games_with_keys(self) -> None:
        registry = KeyRegistry(self._NAMES)

        assert registry.holds_game(GameId.MTG) and registry.holds_game(GameId.GUNDAM)
        assert not registry.holds_game(GameId.POKEMON)

    def test_an_empty_registry_holds_only_no_key(self) -> None:
        assert len(KeyRegistry([])) == 1

    def test_a_repeated_name_is_refused(self) -> None:
        with pytest.raises(ValueError, match="mtg:cost"):
            KeyRegistry([(GameId.MTG, "cost"), (GameId.MTG, "cost")])

    def test_equal_names_are_equal_registries(self) -> None:
        assert KeyRegistry(self._NAMES) == KeyRegistry(list(self._NAMES))
        assert hash(KeyRegistry(self._NAMES)) == hash(KeyRegistry(self._NAMES))
        assert KeyRegistry(self._NAMES) != KeyRegistry(self._NAMES[:2])
