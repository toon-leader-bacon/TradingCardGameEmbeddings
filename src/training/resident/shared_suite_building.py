"""A run's shared suites built from its config: which chain each game's
suite and the every-card suite are (SharedAugmentations), built in the
run's mod context and staged (src/utils/chunk_mods/shared_suites.py).

A whole-card run gets no shared suites: its key selections name no key
(key_group_selection_of refuses a whole-card run), so the suites are skipped
for every dojo, as if each said `shared_augmentations: off`, and the
skip is logged. A game the section lists that the run does not read is
logged and ignored.
"""

import logging
from types import MappingProxyType
from typing import Mapping

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.schema.game_id import GameId
from src.training.config_parsing.shared_augmentation_parsing import (
    SharedAugmentations,
)
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.shared_suites import (
    NO_SHARED_SUITES,
    SharedSuites,
    builtin_game_suite_specs,
)
from src.utils.chunk_mods.staged_chain import (
    EMPTY_CHAIN,
    ChunkModSpec,
    StagedChain,
    built_staged_chain,
)

_LOG = logging.getLogger(__name__)


def shared_suites_of(
    config: SharedAugmentations,
    chunk_mods: Mapping[str, tuple[ChunkModSpec, ...]],
    context: ChunkModContext,
) -> SharedSuites:
    """The run's shared suites: the every-card chain, and per game of the
    run's tables its named chain, none, or its built-in suite.

    Inputs: config (the parsed section; its chain names are in
        chunk_mods, checked at parse), chunk_mods (the run's chains),
        context (the run's mod context).
    Output: SharedSuites (NO_SHARED_SUITES for a whole-card run).
    Side effects: logs a whole-card skip and any listed game the run
        does not read.
    Exceptions: ValueError naming the suite, for a chain that cannot be
        built in context or is out of stage order.

    Example:
        >>> suites = shared_suites_of(config.shared_augmentations, config.chunk_mods, context)
        >>> suites.game_suite(GameId.MTG).pointer_mods
        (deck mask, extra mask)
    """
    games: dict[GameId, StagedChain] = {}
    tables = context.tables

    # A whole-card run has no keys to select: no shared suites
    kind, _ = tables.chunker
    if kind is ChunkerKind.WHOLE_CARD:
        _LOG.info("whole-card run: shared augmentation suites are off for every dojo")
        if config.chain_names:
            _LOG.warning(
                "whole-card run: shared_augmentations chains %s are not run",
                sorted(config.chain_names),
            )
        return NO_SHARED_SUITES
    unread = sorted(game.value for game in config.games if game not in tables.games)
    if unread:
        _LOG.info("shared_augmentations lists games the run does not read: %s", unread)

    # The every-card suite, then each game's: listed, or built in
    every_card = EMPTY_CHAIN
    if config.every_card is not None:
        every_card = built_staged_chain(
            chunk_mods[config.every_card], context, "shared_augmentations.every_card"
        )
    for game in tables.games:
        if game not in config.games:
            specs = builtin_game_suite_specs(game)
        else:
            chain = config.games[game]
            specs = () if chain is None else chunk_mods[chain]
        if specs:
            where = f"shared_augmentations.games.{game.value}"
            games[game] = built_staged_chain(specs, context, where)
    return SharedSuites(every_card, MappingProxyType(games))
