"""Small hand-built games for the resident trainer's tests: cards with fixed
ids, a card lookup over them, and a CardSnapshot with a sentinel row."""

from datetime import datetime, timezone
from typing import Any, cast
from uuid import UUID

from src.data_refinement.card_binder.card_lookup import CardLookup
from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.stamps import CardSnapshotStamp
from src.schema.card import GenericCard, Provenance
from src.schema.data_source import DataSource
from src.schema.game_id import GameId
from src.schema.holdout import HeldOutGames, HoldoutSpec
from tests.dojos.mods.card_ids import content_uuid

SENTINEL_UUID = UUID(int=0)
STAMP = CardSnapshotStamp("binder-v1", 1)
HOLDOUT = HoldoutSpec(seed=0, tier_ratios=(8, 1, 1), held_out_games=HeldOutGames())


def card_of(raw_content: dict[str, Any], game: GameId = GameId.MTG) -> GenericCard:
    """A card with a content-derived id (the same every run)."""
    return GenericCard(
        nocab_uuid=content_uuid((game, raw_content)),
        source_game=game,
        name=str(raw_content.get("name", "card")),
        raw_content=raw_content,
        provenance=Provenance(
            DataSource.SCRYFALL, "src-id", datetime(2026, 1, 1, tzinfo=timezone.utc)
        ),
    )


def mtg_cards(count: int) -> list[GenericCard]:
    """count distinct MTG cards with the deck-defining fields and three
    other keys."""
    return [
        card_of(
            {
                "name": f"Card {index}",
                "set": "abc",
                "legalities": {"standard": "legal"},
                "mana_cost": f"{{{index % 5}}}",
                "type_line": "Creature",
                "oracle_text": f"Does thing {index}.",
            }
        )
        for index in range(count)
    ]


class DictCardLookup:
    """get_by_uuid over a fixed list of cards (all build_card_inputs reads)."""

    def __init__(self, cards: list[GenericCard]) -> None:
        self._cards = {card.nocab_uuid: card for card in cards}

    def get_by_uuid(self, nocab_uuid: UUID) -> GenericCard | None:
        return self._cards.get(nocab_uuid)


def lookup_of(cards: list[GenericCard]) -> CardLookup:
    """A CardLookup for build_card_inputs (only get_by_uuid is read)."""
    return cast(CardLookup, DictCardLookup(cards))


def snapshot_of(
    cards: list[GenericCard], game: GameId = GameId.MTG, sentinel_row: int = 0
) -> CardSnapshot:
    """A CardSnapshot over cards in order, with the sentinel inserted at
    sentinel_row; no Arrow table behind it."""
    uuids = [card.nocab_uuid for card in cards]
    uuids.insert(sentinel_row, SENTINEL_UUID)
    return CardSnapshot(game, STAMP, uuids, sentinel_row, None)
