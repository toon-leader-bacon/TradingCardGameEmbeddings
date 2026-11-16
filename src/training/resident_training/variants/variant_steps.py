"""The steps a VariantRecipe chains: small, frozen, game-free edits of one
card.

Each step satisfies VariantStep: applied_to(card, rng, deck_fields)
returns a new card (or card itself when nothing changed), draws only from
rng, never mutates, and may raise on odd data; VariantFactory is the
best-effort guard around it. The game's deck-defining fields are handed
in by the factory, so a parsed step carries no game data and one recipe
serves every game.
"""

import random
from dataclasses import dataclass
from typing import Protocol

from src.dojos.mods.card_field_mods import FieldMask, shuffle_top_level_keys
from src.dojos.mods.mod import MASK_TOKEN
from src.schema.card import GenericCard


class VariantStep(Protocol):
    """One edit of a card, applied before serialization."""

    def applied_to(
        self, card: GenericCard, rng: random.Random, deck_fields: FieldMask | None
    ) -> GenericCard:
        """card with this step applied.

        Inputs: card, rng (the slot's random state; the only source of
            draws), deck_fields (the game's deck-defining field group, or
            None for a game without one).
        Output: a new GenericCard, or card itself if unchanged.
        Side effects: advances rng.
        Exceptions: any, on odd data (the factory catches it).
        """
        ...


@dataclass(frozen=True)
class MaskDeckFields:
    """Mask the game's deck-defining field group (FieldMask.applied_to).
    Fallback, per card: when the game has no group, or this card has none
    of its fields (FieldMask.fits is False), mask one random key instead,
    so the slot is never a silent copy of the canonical text."""

    def applied_to(
        self, card: GenericCard, rng: random.Random, deck_fields: FieldMask | None
    ) -> GenericCard:
        """See VariantStep. Draws from rng only on the fallback.

        Example:
            >>> MaskDeckFields().applied_to(mtg_card, rng, deck_defining_fields(GameId.MTG))
        """
        # The game's group, when the card has any of it
        if deck_fields is not None and deck_fields.fits(card):
            return deck_fields.applied_to(card)
        # Fallback: one random key, as MaskRandomKeys(1)
        return _card_with_random_keys_masked(card, rng, 1)


@dataclass(frozen=True)
class MaskRandomKeys:
    """Mask count distinct top-level keys, drawn uniformly from the keys the
    card has that are not already masked (an earlier step may have masked
    some). Fewer when the card has fewer such keys.

    count: >= 1.
    """

    count: int

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if count < 1."""
        # bool subclasses int; `true` is not a count
        if isinstance(self.count, bool) or self.count < 1:
            raise ValueError(
                f"mask_random_keys count must be at least 1, got {self.count}"
            )

    def applied_to(
        self, card: GenericCard, rng: random.Random, deck_fields: FieldMask | None
    ) -> GenericCard:
        """See VariantStep; deck_fields is not read.

        Example:
            >>> MaskRandomKeys(1).applied_to(card, rng, None).raw_content
            {'name': '[MASK]', 'power': 3}
        """
        return _card_with_random_keys_masked(card, rng, self.count)


@dataclass(frozen=True)
class ShuffleKeys:
    """Reorder the top-level keys: shuffle_top_level_keys, the edit
    ShuffleKeysMod makes."""

    def applied_to(
        self, card: GenericCard, rng: random.Random, deck_fields: FieldMask | None
    ) -> GenericCard:
        """See VariantStep; deck_fields is not read.

        Example:
            >>> list(ShuffleKeys().applied_to(card, rng, None).raw_content)
            ['power', 'name', 'faction']
        """
        return shuffle_top_level_keys(card, rng)


def _card_with_random_keys_masked(
    card: GenericCard, rng: random.Random, count: int
) -> GenericCard:
    """card with min(count, available) distinct top-level keys masked, drawn
    uniformly (one rng.sample) from the keys whose value is not already
    MASK_TOKEN. card itself when no such key exists.

    Private helper - consumers are MaskRandomKeys and MaskDeckFields'
    fallback.

    Inputs: card, rng, count (>= 1).
    Output: GenericCard. Side effects: advances rng.
    Exceptions: as FieldMask.applied_to.

    Example:
        >>> _card_with_random_keys_masked(card, random.Random(0), 1).raw_content
        {'name': '[MASK]', 'power': 3}
    """
    # Keys an earlier step has not masked already
    keys = [key for key, value in card.raw_content.items() if value != MASK_TOKEN]
    if not keys:
        return card
    chosen = rng.sample(keys, min(count, len(keys)))
    return FieldMask.of_keys(*chosen).applied_to(card)
