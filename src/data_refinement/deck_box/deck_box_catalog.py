"""The deck box catalog: a deck box's name, per game, to its live path.

Every game has a main deck box (MAIN_BOX) holding only completed, full
decks (the deck contents rule). Data refinement's metric families keep
custom boxes beside it (partial decks, kingdoms, a family's decks):
ISOTROPIC_BOX (Dominion's isotropic metrics), STS_GG_BOX (the sts_gg
metrics) and REPLAY_DATA_BOX (17lands replay data). A custom box is one
file whatever the game asked for; a box holds each deck under its own
game. Metric writers stamp a box's name in their footer
(version_metadata.py); consumers name a box and never build its path.
"""

from pathlib import Path
from types import MappingProxyType
from typing import Final, Mapping, NamedTuple

from src.data_refinement.deck_box.deck_box import DeckBox
from src.schema.game_id import GameId

MAIN_BOX: Final = "main"
ISOTROPIC_BOX: Final = "isotropic"
STS_GG_BOX: Final = "sts_gg"
REPLAY_DATA_BOX: Final = "replay_data"

# The custom boxes' files (their metric folders' deck_box_path.py modules
# re-export these)
ISOTROPIC_DECK_BOX_PATH: Final = Path("data/metrics/isotropic/deck_box.db")
STS_GG_DECK_BOX_PATH: Final = Path("data/metrics/sts_gg/deck_box.db")
REPLAY_DATA_DECK_BOX_PATH: Final = Path(
    "data/metrics/seventeenlands/replay_data/deck_box.db"
)


class _CustomBox(NamedTuple):
    """One custom box: its file (whatever the game) and the games it holds
    decks of."""

    path: Path
    games: frozenset[GameId]


# Every custom box; the main box holds every game's decks at
# DeckBox.default_output_path(game)
_CUSTOM_BOXES: Final[Mapping[str, _CustomBox]] = MappingProxyType(
    {
        ISOTROPIC_BOX: _CustomBox(
            ISOTROPIC_DECK_BOX_PATH, frozenset({GameId.DOMINION})
        ),
        STS_GG_BOX: _CustomBox(
            STS_GG_DECK_BOX_PATH, frozenset({GameId.SLAY_THE_SPIRE_2})
        ),
        REPLAY_DATA_BOX: _CustomBox(REPLAY_DATA_DECK_BOX_PATH, frozenset({GameId.MTG})),
    }
)


def deck_box_path(game: GameId, box: str) -> Path:
    """The live path of game's deck box named box.

    Inputs: game, box (a catalog name).
    Output: Path (not checked to exist).
    Side effects: none.
    Exceptions: KeyError naming the box and the known names, for a name
        the catalog does not know, or naming the game for a custom box
        holding none of its decks.

    Example:
        >>> deck_box_path(GameId.MTG, MAIN_BOX)
        PosixPath('data/final/decks/mtg.db')
    """
    # Validate: a known name holding this game's decks
    if not is_box_name(box):
        raise KeyError(_unknown_box_message(box))
    if box not in boxes_of(game):
        raise KeyError(f"deck box {box!r} holds no {game.value} decks")

    # Looked up at call time, so a patched default path is honoured
    if box == MAIN_BOX:
        return DeckBox.default_output_path(game)
    return _CUSTOM_BOXES[box].path


def boxes_of(game: GameId) -> tuple[str, ...]:
    """The catalog boxes holding game's decks: MAIN_BOX first, then its
    custom boxes in name order.

    Inputs: game. Output: tuple of names. Side effects: none.
    Exceptions: none.

    Example:
        >>> boxes_of(GameId.DOMINION)
        ('main', 'isotropic')
    """
    custom = sorted(box for box, entry in _CUSTOM_BOXES.items() if game in entry.games)
    return (MAIN_BOX, *custom)


def is_box_name(box: str) -> bool:
    """Whether box is a catalog name.

    Inputs: box. Output: bool. Side effects: none. Exceptions: none.

    Example:
        >>> is_box_name(ISOTROPIC_BOX)
        True
    """
    return box == MAIN_BOX or box in _CUSTOM_BOXES


def require_box_of(game: GameId, box: str) -> None:
    """Raise unless box is a catalog name holding game's decks.

    Inputs: game, box. Output: none. Side effects: none.
    Exceptions: ValueError naming the box (and the known names, for an
        unknown one) or the game.

    Example:
        >>> require_box_of(GameId.DOMINION, ISOTROPIC_BOX)
    """
    if not is_box_name(box):
        raise ValueError(_unknown_box_message(box))
    if box not in boxes_of(game):
        raise ValueError(f"deck box {box!r} holds no {game.value} decks")


def _unknown_box_message(box: str) -> str:
    """The error text for a name outside the catalog.

    Private helper - callers are deck_box_path and require_box_of.
    Inputs: box. Output: str. Side effects: none. Exceptions: none.
    """
    known = sorted((MAIN_BOX, *_CUSTOM_BOXES))
    return f"deck box {box!r} is not in the deck box catalog {known}"
