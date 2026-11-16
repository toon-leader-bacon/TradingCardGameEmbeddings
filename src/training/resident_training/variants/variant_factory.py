"""VariantFactory: one card -> its V texts, the slots of X.

Every slot comes from a VariantRecipe: an ordered tuple of VariantSteps
applied to the card, then serialize_card_to_json. A recipe with no steps
is the canonical text, exactly what CardEmbeddingPipeline.embed encodes
and evaluation sees. Slot 0 is the TEST slot.

Deterministic by construction: slot i of a card is made with
card_variant_rng(i, card.nocab_uuid, VARIANT_FACTORY_SALT), so the same
recipe in the same slot gives the same text in every run (and the
feature cache keeps it), and two slots with the same recipe still give
different texts.

Never edit VARIANT_FACTORY_SALT: every cached variant text depends on it.
It is a literal, not mod_salt of a class name, so a rename cannot
silently change every text. Generated once with secrets.randbits(32),
2026-11-16.
"""

import logging
import math
import random
from dataclasses import dataclass, field

from src.dojos.mods.card_field_mods import FieldMask
from src.dojos.mods.variant_seeds import MAX_VARIANTS, card_variant_rng
from src.encoder_model.card_serialization import serialize_card_to_json
from src.schema.card import GenericCard
from src.training.resident_training.variants.variant_steps import VariantStep

_logger = logging.getLogger(__name__)

VARIANT_FACTORY_SALT: int = 0x10C2B26C

# The slot every TEST batch draws: recipes[0]
TEST_SLOT = 0


@dataclass(frozen=True)
class VariantRecipe:
    """How one slot's text is made.

    name: the recipe's config name (unique within a VariantSpec).
    steps: applied in order, then serialized; () is the canonical text.
    weight: the slot's TRAIN draw weight, >= 0 (finite).
    """

    name: str
    steps: tuple[VariantStep, ...]
    weight: float

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: TypeError if steps is not a tuple (a list would make the
            frozen recipe mutable and unhashable); ValueError for an empty
            name or a weight that is negative or not finite."""
        if not isinstance(self.steps, tuple):
            raise TypeError("steps must be a tuple of VariantSteps")
        if not self.name:
            raise ValueError("a recipe needs a name")
        # `not 0 <= w < inf` also rejects NaN
        if not 0 <= self.weight < math.inf:
            raise ValueError(
                f"recipe {self.name!r}: weight must be finite and >= 0, "
                f"got {self.weight}"
            )

    @property
    def canonical(self) -> bool:
        """True when the recipe has no steps. Inputs: none. Output: bool.
        Side effects: none. Exceptions: none."""
        return not self.steps


@dataclass(frozen=True)
class VariantSpec:
    """The slots of X: slot i is recipes[i]; slot 0 is the TEST slot.

    recipes: 1..MAX_VARIANTS recipes, names unique, at most one canonical
        (two would make identical slots), weights summing to more than 0.
        The default is V = 1, slot 0 canonical.
    """

    recipes: tuple[VariantRecipe, ...] = field(
        default=(VariantRecipe("canonical", (), 1.0),)
    )

    def __post_init__(self) -> None:
        """Validate the recipe set (see the class docstring).

        Inputs: none. Output: none. Side effects: none.
        Exceptions: TypeError if recipes is not a tuple (a list would
            make the spec mutable); ValueError for no recipes, more than
            MAX_VARIANTS, a duplicate name, more than one canonical recipe,
            or all weights zero.
        """
        # A list would make the frozen spec mutable
        if not isinstance(self.recipes, tuple):
            raise TypeError("recipes must be a tuple of VariantRecipes")
        if not 1 <= len(self.recipes) <= MAX_VARIANTS:
            raise ValueError(
                f"want 1 to {MAX_VARIANTS} recipes, got {len(self.recipes)}"
            )
        names = [recipe.name for recipe in self.recipes]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"recipe names repeat: {repeated}")
        canonical = [recipe.name for recipe in self.recipes if recipe.canonical]
        if len(canonical) > 1:
            raise ValueError(
                f"recipes {canonical} all have no steps; at most one may be "
                "canonical (they would make identical slots)"
            )
        if sum(recipe.weight for recipe in self.recipes) <= 0:
            raise ValueError("at least one recipe weight must be positive")

    @property
    def count(self) -> int:
        """V, the slot count. Inputs: none. Output: int in
        [1, MAX_VARIANTS]. Side effects: none. Exceptions: none."""
        return len(self.recipes)

    @property
    def canonical_slot(self) -> int | None:
        """The slot of the canonical recipe, or None when no recipe is
        canonical (the head then never trains on the text evaluation
        embeds; allowed, and the script logs it). The constructor allows
        at most one canonical recipe, so the slot is unique.

        Inputs: none. Output: int or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> VariantSpec(ladder).canonical_slot
            0
        """
        for slot, recipe in enumerate(self.recipes):
            if recipe.canonical:
                return slot
        return None

    def weights(self) -> tuple[float, ...]:
        """Each slot's TRAIN draw probability: the weights normalized to sum
        to 1, length V.

        Inputs: none. Output: tuple[float, ...]. Side effects: none.
        Exceptions: none (the constructor refused all-zero weights).

        Example:
            >>> VariantSpec(ladder).weights()
            (0.25, 0.25, 0.25, 0.25)
        """
        total = sum(recipe.weight for recipe in self.recipes)
        return tuple(recipe.weight / total for recipe in self.recipes)


@dataclass(frozen=True)
class VariantTally:
    """What a factory made, per slot, so a silent no-op is visible.

    cards: cards the factory made texts for.
    canonical_slot: the spec's canonical_slot, copied in by the factory, so
        the tally is read without its spec.
    equal_to_canonical: per slot, texts identical to the card's canonical
        text (for a non-canonical recipe, a no-op; for the canonical slot,
        every card).
    step_failures: per slot, steps that raised (the card was kept as it
        was before that step).
    """

    cards: int
    canonical_slot: int | None
    equal_to_canonical: tuple[int, ...]
    step_failures: tuple[int, ...]

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if equal_to_canonical and step_failures
            differ in length, or canonical_slot is outside them."""
        slots = len(self.equal_to_canonical)
        if len(self.step_failures) != slots:
            raise ValueError(
                f"equal_to_canonical has {slots} slots, step_failures "
                f"{len(self.step_failures)}"
            )
        if self.canonical_slot is not None and not 0 <= self.canonical_slot < slots:
            raise ValueError(
                f"canonical_slot {self.canonical_slot} is outside [0, {slots})"
            )

    @property
    def slot_count(self) -> int:
        """V, the slots tallied. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return len(self.equal_to_canonical)

    def slots_mostly_canonical(self) -> tuple[int, ...]:
        """The non-canonical slots where more than half of the texts equal
        the canonical text: a renamed key at ingestion, or a step that
        rarely applies. The script logs a warning for each.

        Inputs: none.
        Output: slot indexes, ascending; () when cards is 0.
        Side effects: none. Exceptions: none.

        Example:
            >>> tally.slots_mostly_canonical()
            (2,)
        """
        if self.cards == 0:
            return ()
        return tuple(
            slot
            for slot, equal in enumerate(self.equal_to_canonical)
            if slot != self.canonical_slot and 2 * equal > self.cards
        )


class VariantFactory:
    """Turns one card into its V texts under one VariantSpec, for one game
    (deck_fields is that game's group). Keeps a running tally, as a Mod
    keeps its ModTally. build_card_inputs makes one per game itself, so
    the tally is per game.

    A recipe is data (a tuple of steps); this class is its only
    interpreter, so the best-effort guard and the tally live in one place.
    """

    def __init__(self, spec: VariantSpec, deck_fields: FieldMask | None) -> None:
        """Inputs: spec, deck_fields (deck_defining_fields(game)).
        Output: none. Side effects: none. Exceptions: none."""
        self._spec = spec
        self._deck_fields = deck_fields
        self._cards = 0
        self._equal_to_canonical = [0] * spec.count
        self._step_failures = [0] * spec.count

    @property
    def spec(self) -> VariantSpec:
        """The spec the factory was built with. Inputs: none.
        Output: VariantSpec. Side effects: none. Exceptions: none."""
        return self._spec

    def texts_of(self, card: GenericCard) -> tuple[str, ...]:
        """card's V texts: slot i is recipes[i]'s steps applied to card, in
        order, with card_variant_rng(i, card.nocab_uuid,
        VARIANT_FACTORY_SALT), then serialize_card_to_json. Same card and
        spec, same texts, in any factory and any run.

        Inputs: card (one card of the factory's game).
        Output: tuple[str, ...] of length V.
        Side effects: updates the tally; logs the first step failure at
            warning level, later ones at debug.
        Exceptions: none for card data (a step that raises is skipped).

        Example:
            >>> VariantFactory(VariantSpec(), None).texts_of(card)
            ('{"name":"Bear","power":3}',)
        """
        result: list[str] = []
        self._cards += 1

        # The reference every slot is compared against
        canonical_text = serialize_card_to_json(card)

        # Make each slot's text from its own fixed random state
        for slot, recipe in enumerate(self._spec.recipes):
            rng = card_variant_rng(slot, card.nocab_uuid, VARIANT_FACTORY_SALT)
            variant = self._card_after_steps(card, recipe, rng, slot)
            text = (
                canonical_text if variant is card else serialize_card_to_json(variant)
            )
            if text == canonical_text:
                self._equal_to_canonical[slot] += 1
            result.append(text)

        return tuple(result)

    def tally(self) -> VariantTally:
        """A snapshot of the running tally, with the spec's canonical_slot
        copied in. Inputs: none.
        Output: VariantTally. Side effects: none. Exceptions: none.

        Example:
            >>> factory.tally().step_failures
            (0, 0, 0, 0)
        """
        return VariantTally(
            cards=self._cards,
            canonical_slot=self._spec.canonical_slot,
            equal_to_canonical=tuple(self._equal_to_canonical),
            step_failures=tuple(self._step_failures),
        )

    def _card_after_steps(
        self,
        card: GenericCard,
        recipe: VariantRecipe,
        rng: random.Random,
        slot: int,
    ) -> GenericCard:
        """Private helper - single consumer is texts_of. The best-effort
        guard (as CardFieldMod._guarded_modified_card): a step that raises
        leaves the card as it was before that step, counts one failure for
        slot, and the next step runs.

        Inputs: card, recipe, rng (the slot's), slot.
        Output: GenericCard (card itself when no step changed it).
        Side effects: advances rng; may count failures and log.
        Exceptions: none.
        """
        result = card
        for step in recipe.steps:
            try:
                result = step.applied_to(result, rng, self._deck_fields)
            except Exception as error:  # best effort: odd data must not stop a run
                first = sum(self._step_failures) == 0
                self._step_failures[slot] += 1
                log = _logger.warning if first else _logger.debug
                log(
                    "recipe %r: step %r raised on card %r (card kept as before "
                    "the step): %r",
                    recipe.name,
                    step,
                    card.name,
                    error,
                )
        return result
