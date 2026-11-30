"""KeyStatistics: per key name, the mean (and optionally a scale) of its
chunk vectors, plus the global mean and scale; what they were fitted on;
and the UnseenKeyPolicy for keys without statistics.

A data normalization's statistics, not trained weights, like token
whitening's: fitted elsewhere (training, on TRAIN-tier cards of training
games only) and applied by KeyNormalization (key_normalization.py).
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Mapping

import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.snapshots.stamps import ChunkSnapshotStamp
from src.encoder_model.chunked.key_registry import KeyName
from src.encoder_model.feature_cache.frozen_stage_fingerprint import (
    FrozenStageFingerprint,
)
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec


class UnseenKeyPolicy(StrEnum):
    """What a key without statistics gets (NO_KEY included).

    GLOBAL_FALLBACK: centred by the global mean and, when the statistics
        have scales, scaled by the global scale, like a fitted key.
    RAW: left as it is.
    """

    GLOBAL_FALLBACK = "global_fallback"
    RAW = "raw"


@dataclass(frozen=True)
class KeyStatisticsStamp:
    """What a set of key statistics was fitted on. A run refuses them
    unless the holdout, frozen stages and chunker equal its own and each
    fitted game's chunk snapshot stamp equals its snapshot of that game.

    holdout: the TRAIN tier they were fitted on.
    frozen_stages: the stages that made the vectors.
    chunker, chunker_version: how the cards were chunked.
    chunk_snapshots: (game, its chunk snapshot stamp) per fitted game,
        ordered by game (a tuple, so the stamp is hashable).
    """

    holdout: HoldoutSpec
    frozen_stages: FrozenStageFingerprint
    chunker: ChunkerKind
    chunker_version: int
    chunk_snapshots: tuple[tuple[GameId, ChunkSnapshotStamp], ...]

    def __post_init__(self) -> None:
        """Refuse chunk_snapshots that are not one entry per game, in game
        order (so equal fits always give equal stamps).

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if a game repeats or the order is not
            ascending by game value.
        """
        games = [game.value for game, _ in self.chunk_snapshots]
        if games != sorted(set(games)):
            raise ValueError(
                f"key statistics' chunk snapshots must be one per game in game "
                f"order, got {games}"
            )

    def require_fits(self, run: "KeyStatisticsStamp") -> None:
        """Raise unless statistics with this stamp fit a run described by
        run: the holdout, frozen stages, chunker and chunker version equal
        run's, and every game this stamp was fitted on is in run's chunk
        snapshots with the same stamp (run's other games, e.g. held-out
        ones, are not compared). The snapshot stamp carries the binder
        version, so re-ingesting a fitted game makes statistics stale.

        Inputs: run (the run's own stamp, its chunk_snapshots every game
            it builds X for).
        Output: none. Side effects: none.
        Exceptions: ValueError naming every mismatch.

        Example:
            >>> statistics.stamp.require_fits(run_stamp)
        """
        problems: list[str] = []
        if self.holdout != run.holdout:
            problems.append("another holdout")
        if self.frozen_stages != run.frozen_stages:
            problems.append(f"other frozen stages ({self.frozen_stages.describe()})")
        if (self.chunker, self.chunker_version) != (run.chunker, run.chunker_version):
            problems.append(f"chunker {self.chunker.value} v{self.chunker_version}")
        run_snapshots = dict(run.chunk_snapshots)
        for game, snapshot_stamp in self.chunk_snapshots:
            if game not in run_snapshots:
                problems.append(f"{game.value}, which the run lacks")
            elif run_snapshots[game] != snapshot_stamp:
                problems.append(f"another {game.value} chunk snapshot")
        if problems:
            raise ValueError(
                "these key statistics were fitted on "
                + "; ".join(problems)
                + "; refit them for this run"
            )


@dataclass(frozen=True, eq=False)
class KeyScales:
    """Per-dimension scales: one per fitted key, and the global one (what
    an id without statistics gets under GLOBAL_FALLBACK). Every vector
    finite and > 0; flooring them is the fitting step's job.

    per_key: float32 [d] per fitted key name.
    global_scale: float32 [d].
    """

    per_key: Mapping[KeyName, torch.Tensor]
    global_scale: torch.Tensor


@dataclass(frozen=True, eq=False)
class KeyStatistics:
    """Per fitted key name, the mean of its chunk vectors, the global mean
    over every fitted chunk, and optionally the scales.

    means: float32 [d] per fitted key.
    scales: KeyScales for exactly the keys of means, or None (centre
        only: every key scaled by 1).
    global_mean: float32 [d].
    """

    stamp: KeyStatisticsStamp
    means: Mapping[KeyName, torch.Tensor]
    scales: KeyScales | None
    global_mean: torch.Tensor

    def __post_init__(self) -> None:
        """Refuse statistics whose parts disagree: every vector float32 [d]
        on the CPU, scales (when given) for exactly the keys of means, and
        every scale finite and > 0.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the first disagreement.
        """
        width = self.width
        centres = {"global mean": self.global_mean}
        centres.update({f"mean of {name}": mean for name, mean in self.means.items()})
        for label, vector in centres.items():
            _require_cpu_vector(label, vector, width)
        if self.scales is None:
            return

        # Scales: the same keys, each a usable divisor
        if set(self.scales.per_key) != set(self.means):
            raise ValueError("key statistics' scales and means name other keys")
        scales = {"global scale": self.scales.global_scale}
        scales.update(
            {f"scale of {name}": s for name, s in self.scales.per_key.items()}
        )
        for label, vector in scales.items():
            _require_cpu_vector(label, vector, width)
            if not bool(torch.all(torch.isfinite(vector) & (vector > 0))):
                raise ValueError(f"key statistics' {label} is not finite and > 0")

    @property
    def width(self) -> int:
        """d. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return int(self.global_mean.shape[0])


def _require_cpu_vector(label: str, vector: torch.Tensor, width: int) -> None:
    """Raise unless vector is float32 [width] on the CPU.

    Private helper - single consumer is KeyStatistics.__post_init__.
    Inputs: label (for the message), vector, width. Output: none.
    Side effects: none. Exceptions: ValueError naming label.
    """
    if (
        vector.shape != (width,)
        or vector.dtype != torch.float32
        or vector.device.type != "cpu"
    ):
        raise ValueError(
            f"key statistics' {label} is {vector.dtype} {tuple(vector.shape)} "
            f"on {vector.device}, want float32 ({width},) on the CPU"
        )
