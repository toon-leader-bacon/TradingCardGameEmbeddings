"""Fitting KeyStatistics from a run's X: per key, the mean (and
optionally a floored per-dimension scale) of its chunk vectors over the
cards that hold it, and the global mean and scale over every chunk, on
TRAIN-tier cards of the training games only (the tables' games less the
holdout's held-out games).

The stamp is derived here, never passed in: the tables fix the frozen
stages, the chunker and each game's chunk snapshot; the holdout fixes the
games and rows. statistics_stamp_of gives a run the same stamp for its
own games, which KeyStatisticsStamp.require_fits compares against.

A chunk shared by many cards counts once per card, so a key's mean is
its average over the cards as they are drawn. Masked chunks belong to no
card and never count.
"""

from typing import Iterable, Mapping, NamedTuple

import numpy as np
import torch

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.encoder_model.chunked.key_registry import KeyName, KeyRegistry
from src.encoder_model.chunked.key_statistics import (
    KeyScales,
    KeyStatistics,
    KeyStatisticsStamp,
)
from src.schema.game_id import GameId
from src.schema.holdout import CardTier, HoldoutSpec
from src.training.chunk_inputs.chunk_tables import ChunkTables

_TRAIN_TIER = frozenset({CardTier.TRAIN})


class _KeyMoments(NamedTuple):
    """Private - per registry id, over the fitted chunks, float64 CPU:
    sums [K, d], squares [K, d] (sums of squares) and counts [K]."""

    sums: torch.Tensor
    squares: torch.Tensor
    counts: torch.Tensor


def statistics_stamp_of(
    tables: ChunkTables, holdout: HoldoutSpec, games: Iterable[GameId]
) -> KeyStatisticsStamp:
    """The stamp of statistics over games of tables under holdout: the
    tables' frozen stages and chunker, and each game's chunk snapshot
    stamp in game order. For a run, games is every game it builds X for.

    Inputs: tables, holdout, games (each in tables).
    Output: KeyStatisticsStamp.
    Side effects: none.
    Exceptions: ValueError if tables lack a game.

    Example:
        >>> run_stamp = statistics_stamp_of(tables, holdout, tables.games)
        >>> statistics.stamp.require_fits(run_stamp)
    """
    chunker, chunker_version = tables.chunker
    ordered = sorted(set(games), key=lambda game: game.value)
    return KeyStatisticsStamp(
        holdout=holdout,
        frozen_stages=tables.frozen_stages,
        chunker=chunker,
        chunker_version=chunker_version,
        chunk_snapshots=tuple((game, tables.chunks_of(game).stamp) for game in ordered),
    )


def fit_key_statistics(
    tables: ChunkTables,
    card_snapshots: Mapping[GameId, CardSnapshot],
    holdout: HoldoutSpec,
    scale_floor: float | None,
) -> KeyStatistics:
    """Key statistics over the TRAIN-tier cards of the tables' training
    games (every game of the tables less holdout's held-out games).

    Inputs: tables (the run's X); card_snapshots (at least each training
        game's, the ones its X was built from); holdout; scale_floor (None:
        centre only; else each key's and the global per-dimension standard
        deviation, floored at this value > 0, is its scale).
    Output: KeyStatistics (CPU, float32) with a mean for every key that
        has a chunk on a TRAIN-tier card, stamped by statistics_stamp_of
        over the training games.
    Side effects: none (one holdout.tier_of per card).
    Exceptions: ValueError if scale_floor is not > 0, no game is a
        training game, a training game's card snapshot is missing or not
        the one its X was built from, or no TRAIN-tier card holds a chunk.

    Example:
        >>> statistics = fit_key_statistics(tables, card_snapshots, holdout, 1e-3)
    """
    # Validate inputs; the training games and their TRAIN-tier rows
    if scale_floor is not None and not scale_floor > 0:
        raise ValueError(f"scale_floor must be > 0, got {scale_floor}")
    train_rows = _train_rows_of(tables, card_snapshots, holdout)

    # Sum, square-sum and count each key's chunk vectors over every game
    moments = _key_moments(tables, train_rows)
    if int(moments.counts.sum()) == 0:
        raise ValueError("no TRAIN-tier card holds a chunk; nothing to fit")

    # Per key and global: the mean, and the floored deviation as the scale
    stamp = statistics_stamp_of(tables, holdout, train_rows.keys())
    return _statistics_of(tables.registry, moments, stamp, scale_floor)


def _train_rows_of(
    tables: ChunkTables,
    card_snapshots: Mapping[GameId, CardSnapshot],
    holdout: HoldoutSpec,
) -> dict[GameId, torch.Tensor]:
    """Each training game's TRAIN-tier card rows, int64 on the tables'
    device.

    Private helper - single consumer is fit_key_statistics.
    Inputs: as fit_key_statistics. Output: dict game -> rows.
    Side effects: none.
    Exceptions: ValueError if no game is a training game, or a training
        game's card snapshot is missing or not its X's.
    """
    games = [game for game in tables.games if game not in holdout.held_out_games]
    if not games:
        raise ValueError("every game of the tables is held out; nothing to fit")
    result: dict[GameId, torch.Tensor] = {}
    for game in games:
        card_snapshot = card_snapshots.get(game)
        if card_snapshot is None:
            raise ValueError(f"no card snapshot for training game {game.value}")
        if card_snapshot.stamp != tables.chunks_of(game).stamp.card_snapshot:
            raise ValueError(f"{game.value}'s card snapshot is not the one its X used")
        rows = np.flatnonzero(card_snapshot.tier_mask(holdout, _TRAIN_TIER))
        result[game] = torch.from_numpy(rows).to(tables.device)
    return result


def _key_moments(
    tables: ChunkTables, train_rows: Mapping[GameId, torch.Tensor]
) -> _KeyMoments:
    """Per registry id, the sum and square-sum of its chunk vectors and
    their count, over train_rows' cards (pad chunks excluded), in float64,
    returned on the CPU. Each distinct chunk is weighted by how many of
    the rows hold it, so memory is O(distinct chunks x d), not one row per
    chunk occurrence.

    Private helper - single consumer is fit_key_statistics.
    Inputs: tables, train_rows. Output: _KeyMoments.
    Side effects: none. Exceptions: none.
    """
    key_count, width = len(tables.registry), tables.frozen_stages.width
    device = tables.device
    sums = torch.zeros((key_count, width), dtype=torch.float64, device=device)
    squares = torch.zeros((key_count, width), dtype=torch.float64, device=device)
    counts = torch.zeros(key_count, dtype=torch.float64, device=device)

    # Each game: how many of its rows hold each chunk (the pad never
    # counts), then every chunk's weighted moments, accumulated by key
    for game, rows in train_rows.items():
        chunks = tables.chunks_of(game)
        held = chunks.card_chunks[rows].reshape(-1).long()
        uses = torch.bincount(held, minlength=chunks.pad_row + 1).double()
        uses[chunks.pad_row] = 0.0
        keys = chunks.chunk_key_ids.long()
        vectors = chunks.table.double()
        weighted = vectors * uses.unsqueeze(1)
        sums.index_add_(0, keys, weighted)
        squares.index_add_(0, keys, weighted * vectors)
        counts.index_add_(0, keys, uses)
    return _KeyMoments(sums.cpu(), squares.cpu(), counts.cpu())


def _statistics_of(
    registry: KeyRegistry,
    moments: _KeyMoments,
    stamp: KeyStatisticsStamp,
    scale_floor: float | None,
) -> KeyStatistics:
    """The moments as KeyStatistics: a mean per key with a count > 0
    (NO_KEY's chunks count only toward the global moments), scales when
    scale_floor is set.

    Private helper - single consumer is fit_key_statistics.
    Inputs: as named. Output: KeyStatistics. Side effects: none.
    Exceptions: none.
    """
    sums, squares, counts = moments
    means: dict[KeyName, torch.Tensor] = {}
    deviations: dict[KeyName, torch.Tensor] = {}

    # Per fitted key (ids from 1; NO_KEY is not a key)
    for key_id, name in enumerate(registry.names(), start=1):
        count = float(counts[key_id])
        if count == 0:
            continue
        means[name] = (sums[key_id] / count).float()
        if scale_floor is not None:
            deviations[name] = _deviation(
                sums[key_id], squares[key_id], count, scale_floor
            )

    # Global, over every fitted chunk
    total = float(counts.sum())
    global_mean = (sums.sum(dim=0) / total).float()
    if scale_floor is None:
        return KeyStatistics(stamp, means, None, global_mean)
    global_scale = _deviation(sums.sum(dim=0), squares.sum(dim=0), total, scale_floor)
    return KeyStatistics(stamp, means, KeyScales(deviations, global_scale), global_mean)


def _deviation(
    total: torch.Tensor, squares: torch.Tensor, count: float, floor: float
) -> torch.Tensor:
    """The per-dimension population standard deviation from moments,
    floored at floor.

    Private helper - single consumer is _statistics_of.
    Inputs: total and squares (float64 [d] sums), count (> 0), floor (> 0).
    Output: float32 [d]. Side effects: none. Exceptions: none.
    """
    mean = total / count
    variance = (squares / count - mean * mean).clamp_min(0.0)
    return variance.sqrt().clamp_min(floor).float()
