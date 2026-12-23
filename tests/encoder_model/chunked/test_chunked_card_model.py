"""Tests for ChunkedCardModel."""

import dataclasses

import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.chunk_readers import MeanChunkReader, QueryChunkReader
from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.encoder_model.chunked.context_stages import GroupAttention, NoContext
from src.encoder_model.chunked.key_normalization import KeyNormalization
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.chunked.key_statistics import UnseenKeyPolicy
from src.encoder_model.embedding_head import LinearEmbeddingHead
from src.encoder_model.group_attention_spec import GroupAttentionSpec
from src.schema.game_id import GameId
from tests.encoder_model.chunked.chunk_fakes import (
    CPU,
    card,
    frozen_encoder,
    statistics,
)
from src.encoder_model.chunked.frozen_chunk_encoder import FrozenChunkEncoder
from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.encoder_model.feature_cache.frozen_feature_cache import FrozenFeatureCache
from src.encoder_model.feature_cache.tiered_feature_store import TieredFeatureStore
from src.encoder_model.pooling.mean_pooling import MeanPooling
from tests.encoder_model.fakes import HIDDEN, FakeTextEncoder
from tests.encoder_model.feature_cache.cache_fakes import fingerprint, vram_slab
from tests.encoder_model.chunked.chunk_batch_fakes import packed

_REGISTRY = KeyRegistry([(GameId.MTG, "cost"), (GameId.MTG, "name")])


def _model(
    kind: ChunkerKind = ChunkerKind.FIELD, normalization: KeyNormalization | None = None
) -> ChunkedCardModel:
    torch.manual_seed(0)
    return ChunkedCardModel(
        chunker_of(kind),
        frozen_encoder(),
        _REGISTRY,
        normalization,
        QueryChunkReader(HIDDEN, num_queries=2),
        LinearEmbeddingHead(2 * HIDDEN, 4),
        NoContext(4),
    )


class TestEmbed:
    def test_one_embedding_per_card(self) -> None:
        cards = [card({"name": "Bolt", "cost": 1}), card({"name": "Giant"})]

        assert _model().embed(cards).shape == (2, 4)

    def test_embed_is_forward_of_the_cards_chunk_batch(self) -> None:
        model = _model()
        bolt = card({"name": "Bolt", "cost": 1})
        vectors = frozen_encoder().encode(['"name":"Bolt"', '"cost":1'], CPU).float()
        batch = packed(
            vectors.unsqueeze(0),
            torch.ones(1, 2),
            torch.tensor([[2, 1]], dtype=torch.int32),
        )

        assert torch.allclose(
            model.embed([bolt]), model(batch, CardGroups.singletons(1, CPU))
        )

    def test_each_card_is_embedded_independently(self) -> None:
        model = _model()
        bolt = card({"name": "Bolt", "cost": 1})
        alone = model.embed([bolt])
        together = model.embed([card({"name": "x", "a": 1, "b": 2, "c": 3}), bolt])

        assert torch.allclose(alone[0], together[1], atol=1e-6)

    def test_an_empty_card_and_a_whole_card_chunker_work(self) -> None:
        model = ChunkedCardModel(
            chunker_of(ChunkerKind.WHOLE_CARD),
            frozen_encoder(),
            _REGISTRY,
            None,
            MeanChunkReader(HIDDEN),
            LinearEmbeddingHead(HIDDEN, 4),
            NoContext(4),
        )

        result = model.embed([card({}), card({"name": "Bolt"})])

        assert result.shape == (2, 4)
        assert bool(torch.isfinite(result).all())

    def test_unknown_keys_and_other_games_read_as_no_key(self) -> None:
        stats = statistics({(GameId.MTG, "cost"): torch.full((HIDDEN,), 5.0)})
        normalization = KeyNormalization.from_statistics(
            stats, _REGISTRY, UnseenKeyPolicy.RAW
        )
        model = _model(normalization=normalization)
        # A Gundam card's "cost" is not MTG's, so it is not centred by 5
        gundam = model.embed([card({"cost": 1}, GameId.GUNDAM)])
        raw = _model().embed([card({"cost": 1}, GameId.GUNDAM)])

        assert torch.allclose(gundam, raw)

    def test_cards_with_no_chunks_read_as_finite(self) -> None:
        result = _model().embed([card({}), card({})])

        assert result.shape == (2, 4)
        assert bool(torch.isfinite(result).all())

    def test_no_cards_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least one card"):
            _model().embed([])


class TestResidentAndLiveAgree:
    """The live path (embed) and a resident-shaped batch (registry ids, extra
    zero-weight slots) give the same embeddings, per chunker, with key
    normalization, for a held-out game's key too."""

    _NAMES = [(GameId.MTG, "cost"), (GameId.MTG, "name"), (GameId.GUNDAM, "cost")]

    def _normalized_model(self, kind: ChunkerKind) -> ChunkedCardModel:
        registry = KeyRegistry(self._NAMES)
        stats = statistics(
            {(GameId.MTG, "cost"): torch.full((HIDDEN,), 2.0)},
            per_key_scales={(GameId.MTG, "cost"): torch.full((HIDDEN,), 3.0)},
            global_mean=torch.full((HIDDEN,), 0.5),
            global_scale=torch.full((HIDDEN,), 1.5),
        )
        normalization = KeyNormalization.from_statistics(
            stats, registry, UnseenKeyPolicy.GLOBAL_FALLBACK
        )
        torch.manual_seed(0)
        reader_width = HIDDEN
        return ChunkedCardModel(
            chunker_of(kind),
            frozen_encoder(),
            registry,
            normalization,
            QueryChunkReader(reader_width, num_queries=2),
            LinearEmbeddingHead(2 * reader_width, 4),
            NoContext(4),
        )

    def _resident_batch(
        self, model: ChunkedCardModel, cards: list, extra_slots: int
    ) -> ChunkBatch:
        chunks = [model.chunker.chunks_of(c) for c in cards]
        slots = max(len(c) for c in chunks) + extra_slots
        vectors = torch.zeros(len(cards), slots, HIDDEN)
        weights = torch.zeros(len(cards), slots)
        key_ids = torch.zeros(len(cards), slots, dtype=torch.int32)
        for row, (c, card_chunks) in enumerate(zip(cards, chunks)):
            texts = [chunk.text for chunk in card_chunks]
            vectors[row, : len(texts)] = frozen_encoder().encode(texts, CPU).float()
            weights[row, : len(texts)] = 1.0
            for column, chunk in enumerate(card_chunks):
                key_ids[row, column] = model.registry.id_of(c.source_game, chunk.key)
        return packed(vectors, weights, key_ids)

    @pytest.mark.parametrize("kind", list(ChunkerKind))
    def test_live_equals_resident(self, kind: ChunkerKind) -> None:
        model = self._normalized_model(kind)
        cards = [
            card({"name": "Bolt", "cost": 1}),
            card({"cost": 4, "unknown_key": "x"}),
            card({"cost": 2}, GameId.GUNDAM),  # held out: an id with no statistics
        ]

        live = model.embed(cards)
        batch = self._resident_batch(model, cards, extra_slots=3)
        resident = model(batch, CardGroups.singletons(len(cards), CPU))

        assert torch.allclose(live, resident, atol=1e-5)

    def test_global_fallback_differs_from_raw_for_a_held_out_key(self) -> None:
        model = self._normalized_model(ChunkerKind.FIELD)
        held_out = [card({"cost": 2}, GameId.GUNDAM)]
        raw = KeyNormalization.from_statistics(
            statistics({}), model.registry, UnseenKeyPolicy.RAW
        )
        unnormalized = ChunkedCardModel(
            model.chunker,
            frozen_encoder(),
            model.registry,
            raw,
            model.reader,
            model.head,
            model.context,
        )

        assert not torch.allclose(model.embed(held_out), unnormalized.embed(held_out))


class TestCaching:
    def test_a_stamped_cards_chunks_are_never_stored(self) -> None:
        stages = fingerprint(HIDDEN, FeatureStorageDtype.FP16, "fp32", source=None)
        cache = FrozenFeatureCache(
            TieredFeatureStore([vram_slab(10, FeatureStorageDtype.FP16)]), stages, False
        )
        encoder = FrozenChunkEncoder(
            FakeTextEncoder(), None, MeanPooling(HIDDEN), stages, cache
        )
        model = ChunkedCardModel(
            chunker_of(ChunkerKind.FIELD),
            encoder,
            _REGISTRY,
            None,
            MeanChunkReader(HIDDEN),
            LinearEmbeddingHead(HIDDEN, 4),
            NoContext(4),
        )
        stamped = dataclasses.replace(
            card({"name": "Bolt", "cost": 1}), cacheable=False
        )

        model.embed([stamped, card({"name": "Giant"})])

        assert cache.stats().uncacheable == 2
        assert cache.stats().admitted == 1


class TestState:
    def test_frozen_parts_are_not_state_and_no_context_adds_none(self) -> None:
        stats = statistics({(GameId.MTG, "cost"): torch.zeros(HIDDEN)})
        model = _model(
            normalization=KeyNormalization.from_statistics(
                stats, _REGISTRY, UnseenKeyPolicy.GLOBAL_FALLBACK
            )
        )

        prefixes = {name.split(".")[0] for name in model.state_dict()}
        assert prefixes == {"normalization", "reader", "head"}


class TestRefuses:
    def test_a_head_that_does_not_read_the_reader(self) -> None:
        with pytest.raises(ValueError, match="head reads"):
            ChunkedCardModel(
                chunker_of(ChunkerKind.FIELD),
                frozen_encoder(),
                _REGISTRY,
                None,
                QueryChunkReader(HIDDEN, num_queries=2),
                LinearEmbeddingHead(HIDDEN, 4),
                NoContext(4),
            )

    def test_a_reader_for_another_chunk_width(self) -> None:
        with pytest.raises(ValueError, match="reader reads"):
            ChunkedCardModel(
                chunker_of(ChunkerKind.FIELD),
                frozen_encoder(),
                _REGISTRY,
                None,
                MeanChunkReader(HIDDEN + 1),
                LinearEmbeddingHead(HIDDEN + 1, 4),
                NoContext(4),
            )

    def test_a_normalization_of_another_width(self) -> None:
        normalization = KeyNormalization(
            torch.zeros(len(_REGISTRY), HIDDEN + 1),
            torch.ones(len(_REGISTRY), HIDDEN + 1),
        )
        with pytest.raises(ValueError, match="normalization is"):
            _model(normalization=normalization)

    def test_a_normalization_for_another_registry(self) -> None:
        normalization = KeyNormalization(torch.zeros(9, HIDDEN), torch.ones(9, HIDDEN))
        with pytest.raises(ValueError, match="key rows"):
            _model(normalization=normalization)

    def test_a_context_stage_of_another_width(self) -> None:
        with pytest.raises(ValueError, match="context stage reads"):
            ChunkedCardModel(
                chunker_of(ChunkerKind.FIELD),
                frozen_encoder(),
                _REGISTRY,
                None,
                MeanChunkReader(HIDDEN),
                LinearEmbeddingHead(HIDDEN, 4),
                NoContext(5),
            )

    def test_groups_for_another_card_count(self) -> None:
        batch = packed(
            torch.zeros(2, 1, HIDDEN),
            torch.ones(2, 1),
            torch.zeros(2, 1, dtype=torch.int32),
        )

        with pytest.raises(ValueError, match="groups cover 3 cards"):
            _model()(batch, CardGroups.singletons(3, CPU))


class TestGroups:
    def test_no_context_ignores_the_grouping(self) -> None:
        model = _model()
        batch = packed(
            torch.randn(3, 2, HIDDEN, generator=torch.Generator().manual_seed(0)),
            torch.ones(3, 2),
            torch.zeros(3, 2, dtype=torch.int32),
        )
        one_group = CardGroups(torch.zeros(3, dtype=torch.int32), torch.ones(3) * 2)

        assert torch.equal(
            model(batch, one_group), model(batch, CardGroups.singletons(3, CPU))
        )

    def test_group_attention_mixes_only_within_a_group(self) -> None:
        """The whole model with GroupAttention: a card's embedding depends
        on its group mates and on no other card."""
        torch.manual_seed(0)
        model = ChunkedCardModel(
            chunker_of(ChunkerKind.FIELD),
            frozen_encoder(),
            _REGISTRY,
            None,
            QueryChunkReader(HIDDEN, num_queries=2),
            LinearEmbeddingHead(2 * HIDDEN, 4),
            GroupAttention(4, GroupAttentionSpec(1, 2, 8, dropout=0.0)),
        ).eval()
        features = torch.randn(4, 2, HIDDEN, generator=torch.Generator().manual_seed(1))
        changed = features.clone()
        changed[3] = torch.randn(2, HIDDEN, generator=torch.Generator().manual_seed(2))
        weights = torch.ones(4, 2)
        keys = torch.zeros(4, 2, dtype=torch.int32)
        groups = CardGroups(
            torch.tensor([0, 0, 1, 1], dtype=torch.int32), torch.ones(4)
        )

        with torch.no_grad():
            before = model(packed(features, weights, keys), groups)
            after = model(packed(changed, weights, keys), groups)

        assert torch.equal(before[:2], after[:2])
        assert not torch.allclose(before[2], after[2])

    def test_output_dim_is_the_context_stages(self) -> None:
        assert _model().output_dim == 4
