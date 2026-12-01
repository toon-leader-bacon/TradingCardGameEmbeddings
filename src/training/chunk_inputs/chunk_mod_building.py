"""Building chunk mods from their specs: the context a spec is built in,
the SpecOf Factory Method, BuiltAsIs, and chain_of (a config's mod chain
-> ChunkMods).

A spec is what a run config names (src/training/config_parsing/
chunk_mod_parsing.py): parameters only, checked when parsed, before
anything loads. built(context) gives the object for one run's X. A spec
whose object needs nothing beyond its parameters is that object
(BuiltAsIs); one that needs the run's tensors (key means, key groups,
lending rows) builds a separate object holding them.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Protocol, Self, Sequence, TypeVar

import torch

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.encoder_model.chunked.key_statistics import KeyStatistics
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.training.chunk_inputs.card_assembler import ChunkMod
from src.training.chunk_inputs.chunk_tables import ChunkTables
from src.training.chunk_inputs.key_statistics_fit import statistics_stamp_of

_BuiltT_co = TypeVar("_BuiltT_co", covariant=True)


@dataclass(frozen=True, eq=False)
class ChunkModContext:
    """What a spec is built against; ChunkModContext.of is the way to make
    one, so its statistics always fit its run.

    tables: the run's X (registry, games, device).
    statistics: the run's key statistics, or None when the run has none
        (a spec needing them refuses then).
    lending_rows: game -> the card rows chunks may be borrowed from
        (int64 on the tables' device): the TRAIN-tier rows of each
        training game that has any, so nothing of a held-out game or a
        VALIDATION or TEST card reaches a training input.
    """

    tables: ChunkTables
    statistics: KeyStatistics | None
    lending_rows: Mapping[GameId, torch.Tensor]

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
        Side effects: none.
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
        lending = {game: rows for game, rows in train_rows.items() if rows.numel()}
        return cls(tables, statistics, MappingProxyType(lending))


class SpecOf(Protocol[_BuiltT_co]):
    """Factory Method: a configured spec -> the object it builds for one
    run (a ChunkMod, a ChunkSelection or a ChunkEdit)."""

    def built(self, context: ChunkModContext) -> _BuiltT_co:
        """Inputs: context. Output: the built object, for the tables'
        device. Side effects: none. Exceptions: ValueError if it cannot
        fit the context."""
        ...


# A config's mod entry
ChunkModSpec = SpecOf[ChunkMod]


class BuiltAsIs:
    """Mixin: a spec that needs nothing from the run is its own built
    object."""

    def built(self, context: ChunkModContext) -> Self:
        """Itself. Inputs: context (unused). Output: self.
        Side effects: none. Exceptions: none."""
        return self


def chain_of(
    specs: Sequence[ChunkModSpec], context: ChunkModContext
) -> tuple[ChunkMod, ...]:
    """A config's mod chain built for one run, in order, ready for
    CardAssembler.assemble.

    Inputs: specs (one named chain, in order), context.
    Output: tuple of ChunkMod (() for an empty chain: the canonical cards).
    Side effects: none (copies the tensors a mod needs to the device).
    Exceptions: ValueError, prefixed with the entry's index, if a spec
        cannot be built in context.

    Example:
        >>> mods = chain_of(chains["deck_masked"], context)
        >>> batch = assembler.assemble(GameId.MTG, rows, mods, generator)
    """
    result: list[ChunkMod] = []

    # Build each spec, naming the failing entry
    for index, spec in enumerate(specs):
        try:
            result.append(spec.built(context))
        except ValueError as error:
            raise ValueError(f"chunk mod {index}: {error}") from error
    return tuple(result)
