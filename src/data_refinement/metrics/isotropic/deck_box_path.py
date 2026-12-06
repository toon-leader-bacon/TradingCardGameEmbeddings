"""Where the isotropic metrics' private DeckBox lives.

scripts/run_metrics.py's isotropic runs write it (partial decks, final
decks and kingdoms); deck-level isotropic dojos read it back to verify
each metric was built from the same box.
The path itself lives in the deck box catalog
(src/data_refinement/deck_box/deck_box_catalog.py).
"""

from src.data_refinement.deck_box.deck_box_catalog import ISOTROPIC_DECK_BOX_PATH

__all__ = ["ISOTROPIC_DECK_BOX_PATH"]
