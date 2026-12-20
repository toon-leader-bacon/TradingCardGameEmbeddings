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
class SharedAugmentations:
    """The parsed section.

    every_card: the every-card suite's chain name, or None for none.
    games: each game the config lists -> its suite's chain name, or None
        for no suite (a game not listed keeps its built-in suite).
    """

    every_card: str | None
    games: Mapping[GameId, str | None]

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
        return frozenset(chain for chain in choices if chain is not None)


# What an absent section means
DEFAULT_SHARED_AUGMENTATIONS = SharedAugmentations(None, MappingProxyType({}))


def parse_shared_augmentations(section: ConfigSection) -> SharedAugmentations:
    """The `shared_augmentations:` section (possibly empty).

    Inputs: section. Output: SharedAugmentations.
    Side effects: records the keys as read.
    Exceptions: ValueError, naming the location, for an unknown game, a
        value that is not a string, or an unread key.

    Example:
        >>> parse_shared_augmentations(top.optional_section("shared_augmentations"))
        SharedAugmentations(every_card='light_drop', games={...})
    """
    games: dict[GameId, str | None] = {}

    # The every-card suite: a chain name, "none" or absent
    every_card = None
    if section.has("every_card"):
        every_card = _chain_name_of(section.required("every_card", str))

    # Each listed game's suite
    if section.has("games"):
        listed = section.required_section("games")
        for key in listed.keys():
            game = choice_of(key, GameId, listed.location_of(key))
            games[game] = _chain_name_of(listed.required(key, str))
        listed.reject_unread_keys()
    section.reject_unread_keys()
    return SharedAugmentations(every_card, MappingProxyType(games))


def _chain_name_of(value: str) -> str | None:
    """None for NO_SUITE, else value (a chain name).

    Private helper - consumer is parse_shared_augmentations.
    Inputs: value. Output: str | None. Side effects: none.
    Exceptions: none.
    """
    return None if value == NO_SUITE else value
