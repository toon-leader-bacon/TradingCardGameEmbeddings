"""Tests for the chunk readers and the shared query pooling."""

from dataclasses import replace

import pytest
import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.chunk_readers import (
    ChunkReader,
    MeanChunkReader,
    QueryChunkReader,
)
from src.encoder_model.pooling.query_pooling import pool_by_queries
from tests.encoder_model.chunked.chunk_batch_fakes import packed, ragged


def _batch(vectors: torch.Tensor, weights: torch.Tensor) -> ChunkBatch:
    return packed(vectors, weights)


def _padded_mean(vectors: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """The padded layout's mean reader, the packed one's reference."""
    total = weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return (vectors * weights.unsqueeze(-1)).sum(dim=1) / total


def _padded_query(
    reader: QueryChunkReader, vectors: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """The padded layout's query reader, the packed one's reference."""
    has_weight = (weights > 0).any(dim=1, keepdim=True)
    log_weights = torch.where(has_weight, torch.log(weights), torch.zeros_like(weights))
    pooled = pool_by_queries(vectors, log_weights, reader.queries)
    return pooled * has_weight.to(pooled.dtype)


def _ragged_cards() -> list[torch.Tensor]:
    torch.manual_seed(3)
    return [torch.randn(3, 4), torch.empty(0, 4), torch.randn(1, 4), torch.randn(5, 4)]


def _as_padded(cards: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(c) for c in cards)
    vectors = torch.zeros(len(cards), width, 4)
    weights = torch.zeros(len(cards), width)
    for row, card in enumerate(cards):
        vectors[row, : len(card)] = card
        weights[row, : len(card)] = 1.0
    return vectors, weights


class TestPackedMatchesPadded:
    """Acceptance (packed_slots.md step 1): on the same cards, the packed
    readers give the padded layout's outputs, padding slots and an empty
    card included."""

    def test_the_mean_reader(self) -> None:
        cards = _ragged_cards()
        vectors, weights = _as_padded(cards)

        result = MeanChunkReader(4)(ragged(cards, padding=3))

        assert torch.allclose(result, _padded_mean(vectors, weights), atol=1e-6)

    def test_the_query_reader(self) -> None:
        cards = _ragged_cards()
        vectors, weights = _as_padded(cards)
        reader = QueryChunkReader(4, num_queries=3)

        result = reader(ragged(cards, padding=3))

        assert torch.allclose(
            result, _padded_query(reader, vectors, weights), atol=1e-6
        )

    @pytest.mark.parametrize("reader", [MeanChunkReader(4), QueryChunkReader(4, 3)])
    def test_dimmed_and_dropped_slots_match_too(self, reader: ChunkReader) -> None:
        cards = _ragged_cards()
        vectors, weights = _as_padded(cards)
        weights[0, :3] = torch.tensor([1.0, 0.4, 0.0])  # dimmed and dropped
        weights[3, :5] = torch.tensor([0.0, 0.0, 0.7, 1.0, 0.2])
        batch = ragged(cards, padding=3)
        real = torch.cat([weights[row, : len(c)] for row, c in enumerate(cards)])
        batch = replace(batch, weights=torch.cat([real, torch.zeros(3)]))

        if isinstance(reader, QueryChunkReader):
            expected = _padded_query(reader, vectors, weights)
        else:
            expected = _padded_mean(vectors, weights)

        assert torch.allclose(reader(batch), expected, atol=1e-6)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_the_query_reader_repeats_bit_for_bit_at_run_size(self) -> None:
        generator = torch.Generator().manual_seed(0)
        lengths = torch.randint(0, 64, (1024,), generator=generator)
        offsets = torch.cat([torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)])
        slots = 65_536
        assert int(offsets[-1]) <= slots
        vectors = torch.randn(slots, 64, generator=generator).cuda().requires_grad_()
        weights = torch.rand(slots, generator=generator).cuda()
        batch = ChunkBatch(
            vectors,
            weights,
            torch.zeros(slots, dtype=torch.int32, device="cuda"),
            offsets.to(torch.int32).cuda(),
        )
        torch.manual_seed(1)
        reader = QueryChunkReader(64, num_queries=4).cuda()

        outputs, gradients = [], []
        for _ in range(3):
            result = reader(batch)
            (grad,) = torch.autograd.grad(result.square().sum(), vectors)
            outputs.append(result.detach())
            gradients.append(grad)

        assert all(torch.equal(outputs[0], o) for o in outputs)
        assert all(torch.equal(gradients[0], g) for g in gradients)

    @pytest.mark.parametrize("reader", [MeanChunkReader(4), QueryChunkReader(4, 2)])
    def test_padding_and_an_empty_card_keep_gradients_finite(
        self, reader: ChunkReader
    ) -> None:
        cards = [c.requires_grad_() for c in _ragged_cards()]

        result = reader(ragged(cards, padding=2))
        result.sum().backward()

        assert torch.equal(result[1], torch.zeros(result.shape[1]))
        assert all(c.grad is None or bool(torch.isfinite(c.grad).all()) for c in cards)


class TestMeanChunkReader:
    def test_the_weighted_mean_of_the_chunks(self) -> None:
        vectors = torch.tensor([[[1.0, 0.0], [3.0, 2.0], [100.0, 100.0]]])
        weights = torch.tensor([[1.0, 0.5, 0.0]])

        result = MeanChunkReader(2)(_batch(vectors, weights))

        assert torch.allclose(result, torch.tensor([[(1 + 1.5) / 1.5, 1.0 / 1.5]]))

    def test_a_card_with_no_weight_reads_as_zeros(self) -> None:
        result = MeanChunkReader(2)(_batch(torch.ones(1, 3, 2), torch.zeros(1, 3)))

        assert torch.equal(result, torch.zeros(1, 2))

    def test_chunk_order_does_not_matter_and_gradients_flow(self) -> None:
        vectors = torch.randn(1, 3, 2, requires_grad=True)
        weights = torch.tensor([[1.0, 0.5, 0.0]])
        order = torch.tensor([2, 0, 1])
        reader = MeanChunkReader(2)

        result = reader(_batch(vectors, weights))
        shuffled = reader(_batch(vectors[:, order], weights[:, order]))
        result.sum().backward()

        assert torch.allclose(result, shuffled)
        assert vectors.grad is not None
        assert torch.equal(vectors.grad[0, 2], torch.zeros(2))  # weight 0: no gradient


class TestQueryChunkReader:
    def test_width_is_queries_times_input(self) -> None:
        reader = QueryChunkReader(4, num_queries=3)
        result = reader(_batch(torch.randn(2, 5, 4), torch.ones(2, 5)))

        assert result.shape == (2, 12)

    def test_a_zero_weight_chunk_is_ignored(self) -> None:
        torch.manual_seed(0)
        reader = QueryChunkReader(4, num_queries=2)
        vectors = torch.randn(1, 3, 4)
        changed = vectors.clone()
        changed[0, 2] = 1000.0
        weights = torch.tensor([[1.0, 1.0, 0.0]])

        assert torch.allclose(
            reader(_batch(vectors, weights)), reader(_batch(changed, weights))
        )

    def test_chunk_order_does_not_matter(self) -> None:
        torch.manual_seed(0)
        reader = QueryChunkReader(4, num_queries=2)
        vectors = torch.randn(1, 3, 4)
        weights = torch.tensor([[1.0, 0.5, 0.25]])
        order = torch.tensor([2, 0, 1])

        shuffled = _batch(vectors[:, order], weights[:, order])
        assert torch.allclose(
            reader(_batch(vectors, weights)), reader(shuffled), atol=1e-6
        )

    def test_a_card_with_no_weight_reads_as_zeros_with_finite_gradients(self) -> None:
        reader = QueryChunkReader(4, num_queries=2)
        vectors = torch.randn(2, 3, 4, requires_grad=True)
        weights = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])

        result = reader(_batch(vectors, weights))
        result.sum().backward()

        assert torch.equal(result[0], torch.zeros(8))
        assert vectors.grad is not None and bool(torch.isfinite(vectors.grad).all())
        assert reader.queries.grad is not None
        assert bool(torch.isfinite(reader.queries.grad).all())

    def test_queries_below_one_are_refused(self) -> None:
        with pytest.raises(ValueError, match="num_queries"):
            QueryChunkReader(4, num_queries=0)


class TestPoolByQueries:
    def test_output_is_query_major(self) -> None:
        states = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        queries = torch.tensor([[50.0, 0.0], [0.0, 50.0]])  # each picks one state

        result = pool_by_queries(states, torch.zeros(1, 2), queries)

        assert torch.allclose(result, torch.tensor([[1.0, 0.0, 0.0, 1.0]]), atol=1e-6)

    def test_minus_infinity_excludes_a_state(self) -> None:
        states = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        log_weights = torch.tensor([[0.0, float("-inf")]])

        result = pool_by_queries(states, log_weights, torch.zeros(1, 2))

        assert torch.equal(result, torch.tensor([[1.0, 0.0]]))
