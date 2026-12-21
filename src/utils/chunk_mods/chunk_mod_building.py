"""ChunkModContext: what a chunk mod spec is built against.

A spec is what a run config names (src/training/config_parsing/
chunk_mod_parsing.py): parameters only, checked when parsed, before
anything loads. Its staged(context) (staged_chain.py) builds its host
forms for one run's X; the context is the run: its tables, its key
statistics and the rows chunks may be borrowed from.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.encoder_model.chunked.key_statistics import KeyStatistics
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.key_statistics_fit import statistics_stamp_of


@dataclass(frozen=True, eq=False)
class ChunkModContext:
    """What a spec is built against; ChunkModContext.of is the way to make
    one, so its statistics always fit its run.

    tables: the run's X (registry, key tree, games, device).
    statistics: the run's key statistics, or None when the run has none
        (a spec needing them refuses then).
    lending_rows: game -> the card rows chunks may be borrowed from
        (int64, on the host): the TRAIN-tier rows of each training game
        that has any, so nothing of a held-out game or a VALIDATION or
        TEST card reaches a training input.
    """

    tables: ChunkTables
    statistics: KeyStatistics | None
    lending_rows: Mapping[GameId, np.ndarray]

    @classmethod
    def of(
        cls,
        tables: ChunkTables,
        card_snapshots: Mapping[GameId, CardSnapshot],
        holdout: HoldoutSpec,
        statistics: KeyStatistics | None,
    ) -> "ChunkModContext":
        """The context of a run: its statistics checked against it, and
        its lending rows.

        Inputs: tables, card_snapshots (at least each training game's),
            holdout, statistics (None: the run has none).
        Output: ChunkModContext.
        Side effects: one host read of each training game's rows.
        Exceptions: ValueError if statistics do not fit the run
            (KeyStatisticsStamp.require_fits), or as
            ChunkTables.train_rows_of.

        Example:
            >>> context = ChunkModContext.of(tables, card_snapshots, holdout, stats)
        """
        # Validate: statistics must have been fitted for this run
        if statistics is not None:
            run_stamp = statistics_stamp_of(tables, holdout, tables.games)
            statistics.stamp.require_fits(run_stamp)

        # Lending rows: training games with at least one TRAIN-tier row
        train_rows = tables.train_rows_of(card_snapshots, holdout)
        lending = {
            game: rows.cpu().numpy()
            for game, rows in train_rows.items()
            if rows.numel()
        }
        return cls(tables, statistics, MappingProxyType(lending))
