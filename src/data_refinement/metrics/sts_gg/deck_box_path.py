"""Where the sts_gg metrics' private DeckBox lives.

scripts/run_metrics.py's run_sts_gg writes it; deck-level sts_gg dojos
read it back to verify each metric was built from the same box (see
sts_gg/README.md's "Deck references").
The path itself lives in the deck box catalog
(src/data_refinement/deck_box/deck_box_catalog.py).
"""

from src.data_refinement.deck_box.deck_box_catalog import STS_GG_DECK_BOX_PATH

__all__ = ["STS_GG_DECK_BOX_PATH"]
