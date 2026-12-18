"""Default train-only augmentations per game: which card fields to jitter
and how often.

Each game's deck-defining mask table is data knowledge kept in
src/utils/chunk_inputs/deck_masks.py (shared with the chunk mods' deck key
groups); here each of its outcomes becomes a FieldMask. The preflight
tally report (scripts/run_training.py) flags a mask that stops matching.

A game's default applies to every dojo over that game's cards (contrastive
and metric dojos alike; a metric dojo runs it after its own task mods, see
src/training/dojo_catalog.py); a run config can replace it per dojo
(`mods:`). Masking the deck-defining
field (the one field that nearly identifies which deck a card came from)
keeps same-deck contrastive positives from being solved by that field
alone. A game with no entry gets no augmentation.
"""

from typing import Mapping

from src.dojos.mods.card_field_mods import FieldMask
from src.dojos.mods.mod_specs import (
    ModSpec,
    RandomKeyMaskSpec,
    WeightedFieldMaskSpec,
)
from src.schema.game_id import GameId
from src.utils.chunk_inputs.deck_masks import DECK_MASKS, FieldPaths
from src.utils.drop_table import DropTable


def _field_mask(paths: FieldPaths) -> FieldMask:
    """One deck mask outcome as a FieldMask (validated on construction).

    Private helper - single consumer is DEFAULT_AUGMENTATIONS.
    Inputs: paths. Output: FieldMask. Side effects: none.
    Exceptions: as FieldMask validation.
    """
    return FieldMask(paths)


def _standard_augmentations(masks: DropTable[FieldMask]) -> tuple[ModSpec, ...]:
    """The game's weighted masks, then a small chance of one more random
    key masked. No key-order shuffle: every shuffled card is a new text,
    stamped do-not-cache, so it defeated the feature cache (see
    src/dojos/TODO.md for a bounded, cacheable shuffle).

    Inputs: masks. Output: tuple of ModSpec. Side effects: none.
    Exceptions: none.
    """
    return (
        WeightedFieldMaskSpec(masks),
        RandomKeyMaskSpec(probability=0.1),
    )


DEFAULT_AUGMENTATIONS: Mapping[GameId, tuple[ModSpec, ...]] = {
    game: _standard_augmentations(paths.mapped(_field_mask))
    for game, paths in DECK_MASKS.items()
}


def default_augmentations_for(game: GameId) -> tuple[ModSpec, ...]:
    """game's default augmentation specs; () for a game with none.

    Inputs: game. Output: tuple of ModSpec.
    Side effects: none. Exceptions: none.

    Example:
        >>> [type(spec).__name__ for spec in default_augmentations_for(GameId.GWENT)]
        ['WeightedFieldMaskSpec', 'RandomKeyMaskSpec']
    """
    return DEFAULT_AUGMENTATIONS.get(game, ())
