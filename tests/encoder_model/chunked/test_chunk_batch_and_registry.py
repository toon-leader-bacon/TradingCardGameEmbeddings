"""Tests for ChunkBatch and KeyRegistry."""

from dataclasses import replace

import pytest
import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.game_id import GameId


def _offsets(*values: int) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32)


def _batch(offsets: torch.Tensor, slots: int = 6, width: int = 4) -> ChunkBatch:
    return ChunkBatch(
        torch.arange(slots * width, dtype=torch.float32).reshape(slots, width),
        torch.ones(slots),
        torch.zeros(slots, dtype=torch.int32),
        offsets,
    )


class TestChunkBatch:
    def test_a_consistent_batch_reports_its_sizes(self) -> None:
        batch = _batch(_offsets(0, 2, 2, 5))

        assert (batch.card_count, batch.slot_count, batch.width) == (3, 6, 4)

    def test_each_slot_knows_its_card_and_padding_gets_b(self) -> None:
        batch = _batch(_offsets(0, 2, 2, 5))

        assert batch.slot_cards.tolist() == [0, 0, 2, 2, 2, 3]
        assert batch.slot_cards.dtype == torch.int32
        assert batch.segment_offsets.tolist() == [0, 2, 2, 5, 6]

    def test_a_batch_of_no_cards_is_all_padding(self) -> None:
        batch = _batch(_offsets(0), slots=2)

        assert batch.card_count == 0
        assert batch.slot_cards.tolist() == [0, 0]
        assert batch.summed_by_card(batch.weights).shape == (0,)

    def test_sums_by_card_skip_padding_and_give_an_empty_card_zero(self) -> None:
        batch = _batch(_offsets(0, 2, 2, 5))

        sums = batch.summed_by_card(batch.vectors)

        assert torch.equal(sums[0], batch.vectors[0:2].sum(0))
        assert torch.equal(sums[1], torch.zeros(4))
        assert torch.equal(sums[2], batch.vectors[2:5].sum(0))
        assert sums.shape == (3, 4)

    def test_a_max_by_segment_gives_an_empty_segment_minus_infinity(self) -> None:
        batch = _batch(_offsets(0, 2, 2, 6))

        maxima = batch.reduced_by_segment(batch.weights, "max")

        assert maxima.tolist() == [1.0, float("-inf"), 1.0, float("-inf")]

    def test_long_padding_is_cut_into_pieces_that_end_at_p(self) -> None:
        batch = _batch(_offsets(0, 3, 10), slots=200)

        ends = batch.segment_offsets[3:].tolist()

        assert len(ends) == 4  # ceil(200 / 64)
        assert ends[-1] == 200
        assert ends == sorted(ends) and ends[0] > 10

    @pytest.mark.parametrize("reduction", ["sum", "max"])
    def test_pieces_reduce_like_one_padding_segment(self, reduction: str) -> None:
        generator = torch.Generator().manual_seed(0)
        offsets = _offsets(0, 3, 3, 10)
        batch = ChunkBatch(
            torch.randn(300, 4, generator=generator),
            torch.ones(300),
            torch.zeros(300, dtype=torch.int32),
            offsets,
        )
        one_padding = torch.cat([offsets, _offsets(300)])

        reduced = batch.reduced_by_segment(batch.vectors, reduction)  # type: ignore[arg-type]

        expected = torch.segment_reduce(
            batch.vectors, reduction, offsets=one_padding, axis=0
        )
        assert reduced.shape == (4, 4)
        assert torch.equal(reduced[:3], expected[:3])
        assert torch.allclose(reduced[3], expected[3])

    def test_values_of_another_slot_count_are_refused(self) -> None:
        with pytest.raises(ValueError, match="6 slots"):
            _batch(_offsets(0, 6)).summed_by_card(torch.ones(5))

    def test_a_replaced_copy_keeps_the_layout(self) -> None:
        batch = _batch(_offsets(0, 2, 2, 5))

        copy = replace(batch, weights=torch.zeros(6))

        assert torch.equal(copy.slot_cards, batch.slot_cards)
        assert not copy.weights.any()

    @pytest.mark.parametrize(
        "vectors, weights, key_ids, offsets, message",
        [
            (
                torch.zeros(3, 4, dtype=torch.float16),
                torch.ones(3),
                torch.zeros(3, dtype=torch.int32),
                _offsets(0, 3),
                "vectors",
            ),
            (
                torch.zeros(3, 4),
                torch.ones(4),
                torch.zeros(3, dtype=torch.int32),
                _offsets(0, 3),
                "weights",
            ),
            (
                torch.zeros(3, 4),
                torch.ones(3),
                torch.zeros(3, dtype=torch.int64),
                _offsets(0, 3),
                "key_ids",
            ),
            (
                torch.zeros(2, 3, 4),
                torch.ones(2, 3),
                torch.zeros(2, 3, dtype=torch.int32),
                _offsets(0, 3),
                "vectors",
            ),
            (
                torch.zeros(3, 4),
                torch.ones(3),
                torch.zeros(3, dtype=torch.int32),
                torch.tensor([0, 3]),
                "card_offsets",
            ),
            (
                torch.zeros(3, 4),
                torch.ones(3),
                torch.zeros(3, dtype=torch.int32),
                torch.zeros(0, dtype=torch.int32),
                "card_offsets",
            ),
        ],
    )
    def test_disagreeing_parts_are_refused(
        self,
        vectors: torch.Tensor,
        weights: torch.Tensor,
        key_ids: torch.Tensor,
        offsets: torch.Tensor,
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            ChunkBatch(vectors, weights, key_ids, offsets)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_sums_by_card_repeat_bit_for_bit_on_the_gpu(self) -> None:
        generator = torch.Generator().manual_seed(0)
        lengths = torch.randint(0, 40, (512,), generator=generator)
        offsets = torch.cat([torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)])
        slots = int(offsets[-1]) + 7
        vectors = torch.randn(slots, 64, generator=generator).cuda()
        batch = ChunkBatch(
            vectors,
            torch.ones(slots, device="cuda"),
            torch.zeros(slots, dtype=torch.int32, device="cuda"),
            offsets.to(torch.int32).cuda(),
        )

        sums = [batch.summed_by_card(vectors) for _ in range(5)]

        assert all(torch.equal(sums[0], s) for s in sums)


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
