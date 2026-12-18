"""A CardLookup that hides cards outside a split's visible holdout tiers.

Wraps any CardLookup (Decorator) so a dojo building TRAIN-split examples
literally cannot see VALIDATION or TEST cards: every read method treats
such a card as a miss, the same way it treats an unknown card. This is a
read-side filter, not the runtime write-protection wrapper CardLookup's
own docstring rejects.

Each card's tier is computed once per lookup and memoized (a SHA-256
per call otherwise, about a fifth of a contrastive batch's build time).
A card's tier is a pure function of the spec and its uuid, so the memo
never goes stale.
"""

from typing import Iterable
from uuid import UUID

from src.data_refinement.card_binder.card_lookup import CardLookup
from src.schema.card import GenericCard
from src.schema.data_source import DataSource
from src.schema.game_id import GameId
from src.schema.holdout import CardTier, HoldoutSpec
from src.schema.splits import Split


class VisibleCardLookup:
    """CardLookup restricted to the tiers visible from one Split.

    Inputs (constructor): inner (the full CardLookup), spec (HoldoutSpec
        assigning tiers), view (the Split whose visibility applies).
    Output: n/a.
    Side effects: reads delegate to inner; memoizes each card's tier.
    Exceptions: none of its own; inner's exceptions propagate (e.g.
        get_by_name_single(strict=True) on an ambiguous name).

    Example:
        >>> train_view = VisibleCardLookup(binder, spec, Split.TRAIN)
        >>> train_view.get_by_uuid(a_validation_tier_uuid) is None
        True
    """

    def __init__(self, inner: CardLookup, spec: HoldoutSpec, view: Split) -> None:
        self._inner = inner
        self._spec = spec
        self._visible = spec.visible_tiers(view)
        # Grows to at most the cards seen; a dict write is atomic, so a
        # lookup shared across threads only ever repeats a computation
        self._tiers: dict[UUID, CardTier] = {}

    def get_by_uuid(self, nocab_uuid: UUID) -> GenericCard | None:
        """See CardLookup.get_by_uuid(); None if the card is hidden."""
        return self._visible_or_none(self._inner.get_by_uuid(nocab_uuid))

    def source_games_of(self, nocab_uuids: Iterable[UUID]) -> dict[UUID, GameId]:
        """See CardLookup.source_games_of(); hidden cards are absent."""
        return {
            nocab_uuid: source_game
            for nocab_uuid, source_game in self._inner.source_games_of(
                nocab_uuids
            ).items()
            if self._is_visible_uuid(nocab_uuid, source_game)
        }

    def get_by_name(self, source_game: GameId, name: str) -> list[GenericCard]:
        """See CardLookup.get_by_name(); hidden cards are omitted."""
        return self._only_visible(self._inner.get_by_name(source_game, name))

    def get_by_name_single(
        self, source_game: GameId, name: str, strict: bool = True
    ) -> GenericCard | None:
        """See CardLookup.get_by_name_single(); None if the card is hidden."""
        return self._visible_or_none(
            self._inner.get_by_name_single(source_game, name, strict)
        )

    def get_by_alias(
        self, source_game: GameId, data_source: DataSource, source_id: str
    ) -> GenericCard | None:
        """See CardLookup.get_by_alias(); None if the card is hidden."""
        return self._visible_or_none(
            self._inner.get_by_alias(source_game, data_source, source_id)
        )

    def get_by_name_regex(self, source_game: GameId, pattern: str) -> list[GenericCard]:
        """See CardLookup.get_by_name_regex(); hidden cards are omitted."""
        return self._only_visible(self._inner.get_by_name_regex(source_game, pattern))

    def all_uuids(self, source_game: GameId | None = None) -> Iterable[UUID]:
        """See CardLookup.all_uuids(); hidden cards are omitted."""
        # One batch existence check, so no card is copied
        return list(self.source_games_of(self._inner.all_uuids(source_game)))

    def all_cards(self, source_game: GameId) -> Iterable[GenericCard]:
        """See CardLookup.all_cards(); hidden cards are omitted."""
        return self._only_visible(self._inner.all_cards(source_game))

    def version_for(self, source_game: GameId) -> str:
        """See CardLookup.version_for() - forwarded unfiltered: this
        describes the underlying store's content, not a per-split view
        of it, so holdout visibility does not apply here."""
        return self._inner.version_for(source_game)

    def _is_visible(self, card: GenericCard) -> bool:
        return self._is_visible_uuid(card.nocab_uuid, card.source_game)

    def _is_visible_uuid(self, nocab_uuid: UUID, source_game: GameId) -> bool:
        """Whether the card's tier is visible from this view, its tier
        memoized on first sight. Inputs: nocab_uuid, source_game.
        Output: bool. Side effects: may add one memo entry.
        Exceptions: none."""
        # A uuid belongs to exactly one game, so it alone keys the memo
        tier = self._tiers.get(nocab_uuid)
        if tier is None:
            tier = self._spec.tier_of(nocab_uuid, source_game)
            self._tiers[nocab_uuid] = tier
        return tier in self._visible

    def _visible_or_none(self, card: GenericCard | None) -> GenericCard | None:
        if card is not None and self._is_visible(card):
            return card
        return None

    def _only_visible(self, cards: Iterable[GenericCard]) -> list[GenericCard]:
        return [card for card in cards if self._is_visible(card)]
