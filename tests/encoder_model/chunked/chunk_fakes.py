"""Shared builders for the chunked model's tests: a frozen chunk encoder
over the fake text encoder, cards, and small key statistics."""

from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.snapshots.stamps import CardSnapshotStamp, ChunkSnapshotStamp
from src.encoder_model.chunked.frozen_chunk_encoder import FrozenChunkEncoder
from src.encoder_model.chunked.key_registry import KeyName
from src.encoder_model.chunked.key_statistics import (
    KeyScales,
    KeyStatistics,
    KeyStatisticsStamp,
)
from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.encoder_model.feature_cache.frozen_feature_cache import FrozenFeatureCache
from src.encoder_model.feature_cache.tiered_feature_store import TieredFeatureStore
from src.encoder_model.pooling.mean_pooling import MeanPooling
from src.schema.card import GenericCard, Provenance
from src.schema.data_source import DataSource
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from tests.encoder_model.fakes import HIDDEN, FakeTextEncoder
from tests.encoder_model.feature_cache.cache_fakes import fingerprint, vram_slab

CPU = torch.device("cpu")


def frozen_encoder(
    with_cache: bool = False,
    storage: FeatureStorageDtype = FeatureStorageDtype.FP16,
) -> FrozenChunkEncoder:
    """FakeTextEncoder -> mean pooling, fp32 compute, optionally cached."""
    stages = fingerprint(HIDDEN, storage, "fp32", source=None)
    cache: FrozenFeatureCache | None = None
    if with_cache:
        cache = FrozenFeatureCache(
            TieredFeatureStore([vram_slab(100, storage)]), stages, False
        )
    return FrozenChunkEncoder(
        FakeTextEncoder(), None, MeanPooling(HIDDEN), stages, cache
    )


def card(
    raw_content: dict[str, Any],
    game: GameId = GameId.MTG,
    nocab_uuid: UUID | None = None,
) -> GenericCard:
    """A card of game holding raw_content; nocab_uuid fixes its id (and so
    its holdout tier), a fresh uuid4 otherwise."""
    return GenericCard(
        nocab_uuid=nocab_uuid or uuid4(),
        source_game=game,
        name="card",
        raw_content=raw_content,
        provenance=Provenance(
            data_source=DataSource.SCRYFALL,
            source_id="x",
            fetched_at=datetime.now(timezone.utc),
        ),
    )


def statistics(
    means: dict[KeyName, torch.Tensor],
    per_key_scales: dict[KeyName, torch.Tensor] | None = None,
    global_mean: torch.Tensor | None = None,
    global_scale: torch.Tensor | None = None,
) -> KeyStatistics:
    """Key statistics with a placeholder stamp, width HIDDEN; scales only
    when per_key_scales is given (global scale ones unless given)."""
    stamp = KeyStatisticsStamp(
        holdout=HoldoutSpec(0, (8, 1, 1), frozenset()),
        frozen_stages=fingerprint(
            HIDDEN, FeatureStorageDtype.FP16, "fp32", source=None
        ),
        chunker=ChunkerKind.FIELD,
        chunker_version=1,
        chunk_snapshots=((GameId.MTG, chunk_snapshot_stamp()),),
    )
    scales = None
    if per_key_scales is not None:
        scales = KeyScales(
            per_key_scales, torch.ones(HIDDEN) if global_scale is None else global_scale
        )
    return KeyStatistics(
        stamp,
        means,
        scales,
        torch.zeros(HIDDEN) if global_mean is None else global_mean,
    )


def chunk_snapshot_stamp() -> ChunkSnapshotStamp:
    """A placeholder field chunk snapshot stamp."""
    return ChunkSnapshotStamp(CardSnapshotStamp("v1", 1), ChunkerKind.FIELD, 1, 1)
