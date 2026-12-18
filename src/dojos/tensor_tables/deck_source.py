"""DeckSourceId: which decks a dojo reads, a game plus a deck box name.

Its own module because the dojo contract (ResidentDojo.deck_sources)
names it and deck_table.py builds from it. A plain value: it opens
nothing.
"""

from pathlib import Path
from typing import NamedTuple

from src.data_refinement.deck_box import deck_box_catalog
from src.data_refinement.snapshots.deck_snapshot import DeckSnapshot
from src.schema.game_id import GameId


class DeckSourceId(NamedTuple):
    """A deck source: game, and box (a deck box catalog name; MAIN_BOX for
    the game's main box)."""

    game: GameId
    box: str

    @classmethod
    def main(cls, game: GameId) -> "DeckSourceId":
        """game's main deck box.

        Inputs: game. Output: DeckSourceId(game, MAIN_BOX).
        Side effects: none. Exceptions: none.

        Example:
            >>> DeckSourceId.main(GameId.MTG)
            DeckSourceId(game=<GameId.MTG: 'mtg'>, box='main')
        """
        return cls(game, deck_box_catalog.MAIN_BOX)

    def deck_box_path(self) -> Path:
        """The live deck box's path, from the catalog.

        Inputs: none. Output: Path. Side effects: none (opens nothing).
        Exceptions: KeyError for a box the catalog does not know.

        Example:
            >>> DeckSourceId.main(GameId.MTG).deck_box_path()
            PosixPath('data/final/decks/mtg.db')
        """
        return deck_box_catalog.deck_box_path(self.game, self.box)

    def snapshot_directory(self) -> Path:
        """Where this source's deck snapshot lives
        (DeckSnapshot.default_directory).

        Inputs: none. Output: Path. Side effects: none. Exceptions: none.

        Example:
            >>> DeckSourceId(GameId.DOMINION, "isotropic").snapshot_directory()
            PosixPath('data/derived/deck_snapshots/dominion/isotropic')
        """
        return DeckSnapshot.default_directory(self.game, self.box)

    def label(self) -> str:
        """The source as text, for logs, records and errors: "<game>" for a
        main box, "<game>/<box>" otherwise.

        Inputs: none. Output: str. Side effects: none. Exceptions: none.

        Example:
            >>> DeckSourceId.main(GameId.MTG).label()
            'mtg'
        """
        if self.box == deck_box_catalog.MAIN_BOX:
            return self.game.value
        return f"{self.game.value}/{self.box}"
