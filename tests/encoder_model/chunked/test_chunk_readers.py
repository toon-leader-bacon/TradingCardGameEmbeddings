"""Tests for the chunk readers and the shared query pooling."""

import pytest
import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.chunk_readers import MeanChunkReader, QueryChunkReader
from src.encoder_model.pooling.query_pooling import pool_by_queries


def _batch(vectors: torch.Tensor, weights: torch.Tensor) -> ChunkBatch:
    return ChunkBatch(vectors, weights, torch.zeros(weights.shape, dtype=torch.int32))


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
