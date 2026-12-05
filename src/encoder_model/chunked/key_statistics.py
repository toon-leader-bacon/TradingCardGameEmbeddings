"""KeyStatistics: per key name, the mean (and optionally a scale) of its
chunk vectors, plus the global mean and scale; what they were fitted on;
and the UnseenKeyPolicy for keys without statistics.

A data normalization's statistics, not trained weights, like token
whitening's: fitted elsewhere (training, on TRAIN-tier cards of training
games only) and applied by KeyNormalization (key_normalization.py).
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping

import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.snapshots.stamps import ChunkSnapshotStamp, StaleSnapshotError
from src.encoder_model.chunked.key_registry import KeyName, key_name_pairs, key_names_of
from src.encoder_model.feature_cache.frozen_stage_fingerprint import (
    FrozenStageFingerprint,
)
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec

# A key statistics file's format tag (load refuses any other) and keys
_FILE_FORMAT = "key_statistics/1"
_FILE_KEYS = ("format", "stamp", "names", "means", "global_mean", "scales")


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

    def save(self, path: Path) -> None:
        """Write to path (parents created), loadable with load(): plain
        types and tensors only, so load can use weights_only. Keys are
        [game, key] pairs beside one stacked [K, d] tensor per field; the
        stamp's holdout is HoldoutSpec.to_json, its frozen stages
        FrozenStageFingerprint.to_json, its chunk snapshot stamps their
        schema metadata as text.

        Inputs: path. Output: none.
        Side effects: creates path's parent directory; writes path.
        Exceptions: OSError on a write failure.

        Example:
            >>> statistics.save(Path("data/key_statistics/run.pt"))
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        names = list(self.means)
        payload = {
            "format": _FILE_FORMAT,
            "stamp": _stamp_payload(self.stamp),
            "names": key_name_pairs(names),
            "means": _stacked(names, self.means, self.width),
            "global_mean": self.global_mean,
            "scales": (
                None
                if self.scales is None
                else _scales_payload(names, self.scales, self.width)
            ),
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path) -> "KeyStatistics":
        """Read a file save() wrote.

        Inputs: path. Output: KeyStatistics (CPU tensors).
        Side effects: reads path.
        Exceptions: FileNotFoundError if absent; ValueError if it is not a
            key statistics file of this format, a part is malformed, or
            the statistics fail __post_init__.

        Example:
            >>> KeyStatistics.load(Path("data/key_statistics/run.pt")).width
            768
        """
        raw: Any = torch.load(path, map_location="cpu", weights_only=True)
        _require_payload(path, raw)

        # Names, then each field unstacked by name
        names = key_names_of(raw["names"], str(path))
        means = _unstacked(names, raw["means"])
        scales = None if raw["scales"] is None else _scales_of(names, raw["scales"])
        if not isinstance(raw["global_mean"], torch.Tensor):
            raise ValueError(f"{path}: the global mean is not a tensor")
        return cls(
            stamp=_stamp_of(path, raw["stamp"]),
            means=means,
            scales=scales,
            global_mean=raw["global_mean"],
        )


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


def _stamp_payload(stamp: KeyStatisticsStamp) -> dict[str, object]:
    """stamp as plain values: the holdout's and frozen stages' JSON, the
    chunker and its version, and per game its chunk snapshot stamp's
    schema metadata decoded to text.

    Private helper - single consumer is KeyStatistics.save.
    Inputs: stamp. Output: dict. Side effects: none. Exceptions: none.
    """
    snapshots = [
        [
            game.value,
            {
                key.decode(): value.decode()
                for key, value in snapshot_stamp.to_schema_metadata().items()
            },
        ]
        for game, snapshot_stamp in stamp.chunk_snapshots
    ]
    return {
        "holdout": stamp.holdout.to_json(),
        "frozen_stages": stamp.frozen_stages.to_json(),
        "chunker": stamp.chunker.value,
        "chunker_version": stamp.chunker_version,
        "chunk_snapshots": snapshots,
    }


def _stamp_of(path: Path, payload: Any) -> KeyStatisticsStamp:
    """The stamp _stamp_payload wrote.

    Private helper - single consumer is KeyStatistics.load.
    Inputs: path (for messages), payload. Output: KeyStatisticsStamp.
    Side effects: none.
    Exceptions: ValueError for a malformed payload (an unknown game or
        chunker, unreadable JSON, a stale snapshot stamp).
    """
    try:
        snapshots = tuple(
            (
                GameId(game),
                ChunkSnapshotStamp.from_schema_metadata(
                    {key.encode(): value.encode() for key, value in metadata.items()}
                ),
            )
            for game, metadata in payload["chunk_snapshots"]
        )
        return KeyStatisticsStamp(
            holdout=HoldoutSpec.from_json(payload["holdout"]),
            frozen_stages=FrozenStageFingerprint.from_json(payload["frozen_stages"]),
            chunker=ChunkerKind(payload["chunker"]),
            chunker_version=int(payload["chunker_version"]),
            chunk_snapshots=snapshots,
        )
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        StaleSnapshotError,
    ) as error:
        raise ValueError(f"{path}: malformed key statistics stamp: {error}") from error


def _stacked(
    names: list[KeyName], vectors: Mapping[KeyName, torch.Tensor], width: int
) -> torch.Tensor:
    """vectors[name] for each name, stacked: float32 [len(names), width]
    ([0, width] for no names).

    Private helper - consumers are KeyStatistics.save and _scales_payload.
    Inputs: names, vectors, width. Output: Tensor. Side effects: none.
    Exceptions: none.
    """
    if not names:
        return torch.zeros((0, width), dtype=torch.float32)
    return torch.stack([vectors[name] for name in names])


def _scales_payload(
    names: list[KeyName], scales: KeyScales, width: int
) -> dict[str, torch.Tensor]:
    """scales as {"per_key": stacked in names' order, "global_scale"}.

    Private helper - single consumer is KeyStatistics.save.
    Inputs: names, scales, width. Output: dict. Side effects: none.
    Exceptions: none.
    """
    return {
        "per_key": _stacked(names, scales.per_key, width),
        "global_scale": scales.global_scale,
    }


def _require_payload(path: Path, raw: object) -> None:
    """Raise unless raw is a dict with this format's tag and every key.

    Private helper - single consumer is KeyStatistics.load.
    Inputs: path (for the message), raw. Output: none. Side effects: none.
    Exceptions: ValueError naming path.
    """
    if (
        not isinstance(raw, dict)
        or raw.get("format") != _FILE_FORMAT
        or any(key not in raw for key in _FILE_KEYS)
    ):
        raise ValueError(
            f"{path} is not a {_FILE_FORMAT} key statistics file "
            f"(want keys {_FILE_KEYS})"
        )


def _unstacked(names: list[KeyName], stacked: object) -> dict[KeyName, torch.Tensor]:
    """A [len(names), d] tensor -> name -> its row (each row a copy).

    Private helper - consumers are KeyStatistics.load and _scales_of.
    Inputs: names, stacked. Output: dict. Side effects: none.
    Exceptions: ValueError if stacked is not a 2-D tensor with one row
        per name.
    """
    if (
        not isinstance(stacked, torch.Tensor)
        or stacked.dim() != 2
        or stacked.shape[0] != len(names)
    ):
        raise ValueError(f"key statistics need one row per key name ({len(names)})")
    return {name: stacked[row].clone() for row, name in enumerate(names)}


def _scales_of(names: list[KeyName], payload: Any) -> KeyScales:
    """The KeyScales _scales_payload wrote.

    Private helper - single consumer is KeyStatistics.load.
    Inputs: names, payload. Output: KeyScales. Side effects: none.
    Exceptions: ValueError for a malformed payload.
    """
    if not isinstance(payload, dict) or not isinstance(
        payload.get("global_scale"), torch.Tensor
    ):
        raise ValueError("key statistics' scales are malformed")
    return KeyScales(_unstacked(names, payload.get("per_key")), payload["global_scale"])
