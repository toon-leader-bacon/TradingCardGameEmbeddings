"""What one final check entry scores: a trained checkpoint, or a control
built from one.

FinalEncoderKind is a Strategy over three variants, each loading a
FinalEncoder from a checkpoint directory:

    TrainedCheckpoint  the checkpoint as trained (load_chunked_checkpoint)
    UntrainedControl   its architecture, frozen stages, key registry and
                       key normalization, trainable weights freshly
                       initialised under a seed: what training adds
    FrozenMeanControl  each card's frozen chunk vectors, averaged by their
                       weights: the text encoder alone, nothing trained

Every variant's FinalEncoder carries the checkpoint's rebuilt model,
whose chunker, frozen stages and registry build the X it is scored over,
so a control and its checkpoint are scored over the same X.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import torch

from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.model_spec import FeatureCacheSpec
from src.training.resident.chunked_checkpoint import (
    load_chunked_checkpoint,
    load_untrained_chunked_model,
)
from src.training.resident.canonical_reading import BatchEmbedder


class FinalEncoder(NamedTuple):
    """What one entry is scored with.

    model: the rebuilt model (its chunker, frozen stages and registry
        build X).
    embedder: what the scorer runs (the model itself, or a control over
        the same batches).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    model: ChunkedCardModel
    embedder: BatchEmbedder


class FrozenMeanEmbedder:
    """Satisfies BatchEmbedder: each card's frozen chunk vectors, averaged
    by their weights (padding weighs 0). No key embedding, no key
    normalization, nothing trained: the text encoder alone."""

    def __call__(self, batch: ChunkBatch, groups: CardGroups) -> torch.Tensor:
        """Inputs: batch (vectors [B, C, d], weights [B, C]); groups
            (unused: each card is embedded alone).
        Output: float32 [B, d]; a card whose weights are all 0 is a zero
            row. Side effects: device work. Exceptions: none.

        Example:
            >>> FrozenMeanEmbedder()(batch, groups).shape
            torch.Size([1024, 768])
        """
        weights = batch.weights.unsqueeze(2)
        total = (batch.vectors * weights).sum(dim=1)
        count = batch.weights.sum(dim=1, keepdim=True)
        return total / torch.clamp(count, min=torch.finfo(total.dtype).tiny)


class FinalEncoderKind(ABC):
    """Strategy: how one final check entry turns its checkpoint directory
    into what is scored."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The kind as scores.csv records it ("trained",
        "untrained_seed<seed>", "frozen_mean"). Inputs: none.
        Output: str. Side effects: none. Exceptions: none."""

    @property
    def checks_trained_games(self) -> bool:
        """Whether its numbers mean "trained" for the games its checkpoint
        trained (only then are the scored games checked against
        trained_games.json; a control trains nothing). Inputs: none.
        Output: bool. Side effects: none. Exceptions: none."""
        return False

    @abstractmethod
    def loaded(
        self,
        directory: Path,
        device: torch.device,
        feature_cache: FeatureCacheSpec | None,
    ) -> FinalEncoder:
        """The FinalEncoder this kind makes of directory's checkpoint, in
        eval mode on device.

        Inputs: directory (save_chunked_model's), device, feature_cache.
        Output: FinalEncoder.
        Side effects: reads the directory; loads the text encoder.
        Exceptions: as load_chunked_checkpoint.
        """


@dataclass(frozen=True)
class TrainedCheckpoint(FinalEncoderKind):
    """The checkpoint as trained."""

    @property
    def name(self) -> str:
        """See FinalEncoderKind. Inputs: none. Output: "trained".
        Side effects: none. Exceptions: none."""
        return "trained"

    @property
    def checks_trained_games(self) -> bool:
        """See FinalEncoderKind: True. Inputs: none. Output: bool.
        Side effects: none. Exceptions: none."""
        return True

    def loaded(
        self,
        directory: Path,
        device: torch.device,
        feature_cache: FeatureCacheSpec | None,
    ) -> FinalEncoder:
        """See FinalEncoderKind: the trained model, scored as itself.

        Example:
            >>> TrainedCheckpoint().loaded(Path("runs/x/best"), device, None).embedder
        """
        model = load_chunked_checkpoint(directory, device, feature_cache)
        return FinalEncoder(model, model)


@dataclass(frozen=True)
class UntrainedControl(FinalEncoderKind):
    """The checkpoint's model with fresh trainable weights (seed: their
    initialisation's)."""

    seed: int

    @property
    def name(self) -> str:
        """See FinalEncoderKind. Inputs: none. Output:
        "untrained_seed<seed>". Side effects: none. Exceptions: none."""
        return f"untrained_seed{self.seed}"

    def loaded(
        self,
        directory: Path,
        device: torch.device,
        feature_cache: FeatureCacheSpec | None,
    ) -> FinalEncoder:
        """See FinalEncoderKind: load_untrained_chunked_model under seed,
        scored as itself.

        Example:
            >>> UntrainedControl(0).loaded(Path("runs/x/best"), device, None)
        """
        model = load_untrained_chunked_model(
            directory, device, feature_cache, self.seed
        )
        return FinalEncoder(model, model)


@dataclass(frozen=True)
class FrozenMeanControl(FinalEncoderKind):
    """The checkpoint's frozen stages alone, chunk vectors averaged."""

    @property
    def name(self) -> str:
        """See FinalEncoderKind. Inputs: none. Output: "frozen_mean".
        Side effects: none. Exceptions: none."""
        return "frozen_mean"

    def loaded(
        self,
        directory: Path,
        device: torch.device,
        feature_cache: FeatureCacheSpec | None,
    ) -> FinalEncoder:
        """See FinalEncoderKind: the checkpoint's model rebuilt for its X
        (untrained: its weights are never used, so encoder.pt is not
        read), scored through FrozenMeanEmbedder.

        Example:
            >>> FrozenMeanControl().loaded(Path("runs/x/best"), device, None)
        """
        model = load_untrained_chunked_model(directory, device, feature_cache, 0)
        return FinalEncoder(model, FrozenMeanEmbedder())
