"""A run config's `shared_augmentations:` section -> SharedAugmentations,
which chain each game's suite and the every-card suite are
(src/utils/chunk_inputs/shared_suites.py).

    shared_augmentations:
      every_card: light_drop        # a chunk_mods chain name; default none
      games:
        mtg: mtg_heavy              # replaces mtg's built-in suite
        gundam: none                # no game suite for gundam

A game not listed keeps its built-in suite (shared_suites.py; none for a
game without a DECK_MASKS entry). The section is optional: absent, every
game has its built-in suite and there is no every-card suite. A dojo
turns both shared suites off with `shared_augmentations: off` in its own
entry (resident_dojo_parsing.py).
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from src.schema.game_id import GameId
from src.training.config_parsing.config_section import ConfigSection, choice_of

# The config's spelling of "no suite"
NO_SUITE = "none"


@dataclass(frozen=True)
class NamedSuite:
    """A suite is the chunk_mods chain called chain."""

    chain: str


@dataclass(frozen=True)
class NoSuite:
    """No suite."""


# What the config says a suite is (a game not listed keeps its built-in suite)
SuiteChoice = NamedSuite | NoSuite


@dataclass(frozen=True)
class SharedAugmentations:
    """The parsed section.

    every_card: the every-card suite.
    games: the games the config lists -> their suite.
    """

    every_card: SuiteChoice
    games: Mapping[GameId, SuiteChoice]

    @property
    def chain_names(self) -> frozenset[str]:
        """Every chunk_mods chain the section names (the run config
        refuses one that is not in chunk_mods).

        Inputs: none. Output: frozenset of str. Side effects: none.
        Exceptions: none.

        Example:
            >>> parse_shared_augmentations(section).chain_names
            frozenset({'light_drop', 'mtg_heavy'})
        """
        choices = (self.every_card, *self.games.values())
        return frozenset(
            choice.chain for choice in choices if isinstance(choice, NamedSuite)
        )


# What an absent section means
DEFAULT_SHARED_AUGMENTATIONS = SharedAugmentations(NoSuite(), MappingProxyType({}))


def parse_shared_augmentations(section: ConfigSection) -> SharedAugmentations:
    """The `shared_augmentations:` section (possibly empty).

    Inputs: section. Output: SharedAugmentations.
    Side effects: records the keys as read.
    Exceptions: ValueError, naming the location, for an unknown game, a
        value that is not a string, or an unread key.

    Example:
        >>> parse_shared_augmentations(top.optional_section("shared_augmentations"))
        SharedAugmentations(every_card=NamedSuite(chain='light_drop'), games={...})
    """
    games: dict[GameId, SuiteChoice] = {}

    # The every-card suite: a chain name, "none" or absent
    every_card: SuiteChoice = NoSuite()
    if section.has("every_card"):
        every_card = _suite_choice_of(section.required("every_card", str))

    # Each listed game's suite
    if section.has("games"):
        listed = section.required_section("games")
        for key in listed.keys():
            game = choice_of(key, GameId, listed.location_of(key))
            games[game] = _suite_choice_of(listed.required(key, str))
        listed.reject_unread_keys()
    section.reject_unread_keys()
    return SharedAugmentations(every_card, MappingProxyType(games))


def _suite_choice_of(value: str) -> SuiteChoice:
    """NoSuite for NO_SUITE, else the chain called value.

    Private helper - consumer is parse_shared_augmentations.
    Inputs: value. Output: SuiteChoice. Side effects: none.
    Exceptions: none.
    """
    return NoSuite() if value == NO_SUITE else NamedSuite(value)
