"""The deck box catalog: a deck box's name, per game, to its live path.

Every game has a main deck box (MAIN_BOX) holding only completed, full
decks (the deck contents rule). Data refinement may add custom boxes
beside it (draft pools, kingdoms and the like); they join this catalog,
and today's per-metric path constants move into it, when the resident
metric dojos first read one (plans/resident_metric_dojos.md). Consumers
name a box; they never build its path.
"""

from pathlib import Path
from typing import Callable, Final, Mapping

from src.data_refinement.deck_box.deck_box import DeckBox
from src.schema.game_id import GameId

MAIN_BOX: Final = "main"

# Each box's live path, per game
_BOX_PATHS: Final[Mapping[str, Callable[[GameId], Path]]] = {
    MAIN_BOX: DeckBox.default_output_path,
}


def deck_box_path(game: GameId, box: str) -> Path:
    """The live path of game's deck box named box.

    Inputs: game, box (a catalog name).
    Output: Path (not checked to exist).
    Side effects: none.
    Exceptions: KeyError naming the box and the known names, for a name
        the catalog does not know.

    Example:
        >>> deck_box_path(GameId.MTG, MAIN_BOX)
        PosixPath('data/final/decks/mtg.db')
    """
    path_of = _BOX_PATHS.get(box)
    if path_of is None:
        raise KeyError(
            f"deck box {box!r} is not in the deck box catalog {sorted(_BOX_PATHS)}"
        )
    return path_of(game)
