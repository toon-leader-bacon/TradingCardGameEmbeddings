"""Shared builders for the resident model's tests: a ChunkedModelSpec
over the fake text encoder (conftest.py's fake_text_encoders fixture
loads it in place of a pretrained one)."""

import dataclasses
from pathlib import Path
from typing import Any

import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.encoder_model.chunked.context_stages import NoContextSpec
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.whitening.whitening_stats import WhiteningStats
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.training.resident.chunked_model_spec import (
    ChunkedModelSpec,
    FrozenEncoderSpec,
    QueryReaderSpec,
    ResidualMlpHeadSpec,
)
from tests.encoder_model.fakes import HIDDEN

# The whitened token width whitening_stats_file writes
WHITENED = 5

# The fake text encoder's checkpoint name
FAKE_CHECKPOINT = "fake/encoder"

REGISTRY = KeyRegistry([(GameId.MTG, "cost"), (GameId.MTG, "name")])


def model_spec(**changes: Any) -> ChunkedModelSpec:
    """A field-chunked spec over the fake encoder at fp32 (so its
    fingerprint is chunk_fakes' statistics stamp's), a query reader, a
    small residual MLP head and no context; changes replace fields."""
    spec = ChunkedModelSpec(
        chunker=ChunkerKind.FIELD,
        chunker_version=1,
        frozen=FrozenEncoderSpec(FAKE_CHECKPOINT, None, "fp32"),
        key_normalization=None,
        reader=QueryReaderSpec(2),
        head=ResidualMlpHeadSpec(4, hidden_dim=6, num_blocks=1),
        context=NoContextSpec(),
    )
    return dataclasses.replace(spec, **changes)


def whitening_stats_file(path: Path, checkpoint: str = FAKE_CHECKPOINT) -> Path:
    """Write a small random whitening (HIDDEN -> WHITENED) fitted on
    checkpoint to path; returns path."""
    generator = torch.Generator().manual_seed(7)
    WhiteningStats(
        checkpoint=checkpoint,
        holdout=HoldoutSpec.no_holdout(),
        card_count=3,
        mean=torch.randn(HIDDEN, generator=generator),
        projection=torch.randn(HIDDEN, WHITENED, generator=generator),
    ).save(path)
    return path
