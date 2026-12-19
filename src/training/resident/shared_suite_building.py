"""A run's shared suites built from its config: which chain each game's
suite and the every-card suite are (SharedAugmentations), built in the
run's mod context and staged (src/utils/chunk_inputs/shared_suites.py).

A whole-card run gets no shared suites: its key selections name no key
(KeyGroupSelection refuses a whole-card run), so the suites are skipped
for every dojo, as if each said `shared_augmentations: off`, and the
skip is logged. A game the section lists that the run does not read is
logged and ignored.
"""

import logging
from types import MappingProxyType
from typing import Mapping, assert_never

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.schema.game_id import GameId
from src.training.config_parsing.shared_augmentation_parsing import (
    NamedSuite,
    NoSuite,
    SharedAugmentations,
    SuiteChoice,
)
from src.utils.chunk_inputs.chunk_mod_building import ChunkModContext, ChunkModSpec
from src.utils.chunk_inputs.shared_suites import (
    SharedSuites,
    builtin_game_suite_specs,
)
from src.utils.chunk_inputs.staged_chain import StagedChain, built_staged_chain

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
    Output: SharedSuites (SharedSuites.none() for a whole-card run).
    Side effects: logs a whole-card skip and any listed game the run
        does not read.
    Exceptions: ValueError naming the suite, for a chain that cannot be
        built in context or is out of stage order.

    Example:
        >>> suites = shared_suites_of(config.shared_augmentations, config.chunk_mods, context)
        >>> suites.game_suite(GameId.MTG).flat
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
        return SharedSuites.none()
    unread = sorted(game.value for game in config.games if game not in tables.games)
    if unread:
        _LOG.info("shared_augmentations lists games the run does not read: %s", unread)

    # The every-card suite, then each game's: listed, or built in
    every_card_specs = _specs_of(config.every_card, chunk_mods)
    every_card = _suite_chain("every_card", every_card_specs, context)
    for game in tables.games:
        choice = config.games.get(game)
        if choice is None:
            specs = builtin_game_suite_specs(game)
        else:
            specs = _specs_of(choice, chunk_mods)
        if specs:
            games[game] = _suite_chain(f"games.{game.value}", specs, context)
    return SharedSuites(every_card, MappingProxyType(games))


def _specs_of(
    choice: SuiteChoice, chunk_mods: Mapping[str, tuple[ChunkModSpec, ...]]
) -> tuple[ChunkModSpec, ...]:
    """The specs a suite choice names: its chain's, or () for none.

    Private helper - consumer is shared_suites_of.
    Inputs: choice, chunk_mods (holding every named chain).
    Output: tuple of ChunkModSpec. Side effects: none. Exceptions: none.
    """
    match choice:
        case NoSuite():
            return ()
        case NamedSuite(chain):
            return chunk_mods[chain]
        case _:
            assert_never(choice)


def _suite_chain(
    where: str, specs: tuple[ChunkModSpec, ...], context: ChunkModContext
) -> StagedChain:
    """specs built in context and staged, errors naming the suite.

    Private helper - consumer is shared_suites_of.
    Inputs: where (e.g. "games.mtg"), specs, context.
    Output: StagedChain. Side effects: none.
    Exceptions: ValueError prefixed "shared_augmentations.<where>: ", as
        built_staged_chain.
    """
    try:
        return built_staged_chain(specs, context)
    except ValueError as error:
        raise ValueError(f"shared_augmentations.{where}: {error}") from error
