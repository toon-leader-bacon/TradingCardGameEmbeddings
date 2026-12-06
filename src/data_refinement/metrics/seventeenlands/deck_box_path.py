"""Where replay_data's metrics-private DeckBox lives.

scripts/run_metrics.py's replay_data run writes it (combat aggression
profile stores each game's deck there); that metric's dojo reads it back.
game_data has no private box: its deck dojos read the canonical MTG box
(data/final/decks/mtg.db). draft_data has no decks.
The path itself lives in the deck box catalog
(src/data_refinement/deck_box/deck_box_catalog.py).
"""

from src.data_refinement.deck_box.deck_box_catalog import REPLAY_DATA_DECK_BOX_PATH

__all__ = ["REPLAY_DATA_DECK_BOX_PATH"]
