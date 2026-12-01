"""Default train-only augmentations per game: which card fields to jitter
and how often.

This is data knowledge: each game's raw_content keys are chosen by its
card-binder ingestion stage (named per section below), so a key renamed
there must be renamed here. The preflight tally report
(scripts/run_training.py) flags a mask that stops matching.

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
from src.utils.drop_table import DropTable

# Weights below were checked against each game's final deck box on
# 2026-10-01: for a field that nearly names the deck, two cards of one deck
# share its value far more often than two random deck cards (Gwent faction
# 70% vs 15%, StS2 color 76% vs 16%, MTG set 62% vs 4%, Pokemon set 62% vs
# 2%, FaB class 46% vs 13%), so that field is masked about half the time.

# gwent_one (card_binder/gwent_one/ingestion_stage.py). A deck is one
# faction plus neutrals; faction-duo (15 cards) names the faction too.
_GWENT_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (25, FieldMask()),
        (50, FieldMask.of_keys("faction", "faction-duo")),
        (15, FieldMask.of_keys("name")),
        (10, FieldMask.of_keys("category")),
    ]
)

# spire_codex (card_binder/spire_codex/ingestion_stage.py). A run is one
# character's cards (color) plus colorless ones.
_STS2_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (25, FieldMask()),
        (50, FieldMask.of_keys("color")),
        (15, FieldMask.of_keys("name")),
        (10, FieldMask.of_keys("upgrade_description")),
    ]
)

# cardvault_fabtcg (card_binder/cardvault_fabtcg/ingestion_stage.py). The
# deck-defining class is a word inside typebox (the leaned card has no
# classes/talents keys), so it is reachable only by masking the whole
# typebox; back_face exists on ~3% of deck cards.
_FAB_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (35, FieldMask()),
        (25, FieldMask.of_keys("name")),
        (
            10,
            DropTable.of(
                [
                    (1, FieldMask((("back_face", "name"),))),
                    (1, FieldMask.of_keys("back_face")),
                ]
            ),
        ),
        (30, FieldMask.of_keys("typebox")),
    ]
)

# scryfall (card_binder/scryfall/ingestion_stage.py). The MTG deck box holds
# 17lands limited decks: one set, usually two colors. set (and legalities,
# which track the set's age) nearly names the deck, so it is masked most;
# mana_cost spells out the colors too, so it is sometimes masked with them.
_MTG_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (25, FieldMask()),
        (50, FieldMask.of_keys("set", "legalities")),
        (
            15,
            DropTable.of(
                [
                    (1, FieldMask.of_keys("colors", "color_identity")),
                    (1, FieldMask.of_keys("colors", "color_identity", "mana_cost")),
                ]
            ),
        ),
        (10, FieldMask.of_keys("name")),
    ]
)

# pokemon_tcg (card_binder/pokemon_tcg/ingestion_stage.py). Theme decks are
# built from one set (regulationMark tracks the set too) around one or two
# energy types, with whole evolution lines, so each of those nearly pairs
# a deck's cards by itself.
_POKEMON_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (25, FieldMask()),
        (45, FieldMask.of_keys("set", "regulationMark")),
        (10, FieldMask.of_keys("types")),
        (10, FieldMask.of_keys("evolvesFrom", "evolvesTo")),
        (10, FieldMask.of_keys("name")),
    ]
)

# dominiontabs (card_binder/dominiontabs/ingestion_stage.py). A final deck
# is drawn from a random ten-card kingdom plus the base cards, so no field
# names the deck; set is not ingested. description carries the card's
# identity and is never masked.
_DOMINION_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (45, FieldMask()),
        (20, FieldMask.of_keys("name")),
        (15, FieldMask.of_keys("cost", "potcost", "debtcost")),
        (20, FieldMask.of_keys("types")),
    ]
)


# hearthstonejson (card_binder/hearthstonejson/ingestion_stage.py). A deck
# is one class plus neutrals, so cardClass is the deck-defining field;
# classes (multiclass cards) and runeCost (Death Knight only) name it too.
# Set by analogy with Gwent before Hearthstone had decks; measured
# 2026-11-11 and kept: cardClass 57% vs 19%, set 24% vs 14%.
_HEARTHSTONE_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (25, FieldMask()),
        (50, FieldMask.of_keys("cardClass", "classes", "runeCost")),
        (15, FieldMask.of_keys("name")),
        (10, FieldMask.of_keys("set")),
    ]
)

# The games below were measured on 2026-11-11 over each deck box (up to
# 20k sampled decks): share of same-deck card pairs with equal values vs
# pairs from two random decks. Fields at about 1x (type, rarity, cost,
# stats) are left to the random key mask.

# One Piece (tcgjson binder, Limitless decks). A deck is one leader's one
# or two colors: color 80% vs 16%; types (crew) 15% vs 3%.
_ONE_PIECE_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (25, FieldMask()),
        (50, FieldMask.of_keys("color")),
        (15, FieldMask.of_keys("types")),
        (10, FieldMask.of_keys("name")),
    ]
)

# Digimon (tcgjson binder, Limitless decks). color 48% vs 10%, and the
# digivolve colors repeat it (24% vs 7%); set 15% vs 2%; digimon_type and
# attribute 6% vs 1% and 21% vs 10%.
_DIGIMON_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (25, FieldMask()),
        (
            45,
            FieldMask.of_keys("color", "digivolve_1_color", "digivolve_2_color"),
        ),
        (15, FieldMask.of_keys("set")),
        (15, FieldMask.of_keys("digimon_type", "attribute")),
    ]
)

# Gundam (tcgcsv binder, Limitless decks). color 52% vs 23%; traits 10%
# vs 3%, and link_condition names a trait's pilots (3x).
_GUNDAM_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (30, FieldMask()),
        (45, FieldMask.of_keys("color")),
        (15, FieldMask.of_keys("traits", "link_condition")),
        (10, FieldMask.of_keys("name")),
    ]
)

# Dragon Ball Super Fusion World (tcgcsv binder, Limitless decks). Decks
# are one color: 100% vs 25%. cost spells the color out ("2(R)"), so it is
# masked with it (11% vs 3%); traits 17% vs 6%.
_DB_FUSION_WORLD_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (25, FieldMask()),
        (50, FieldMask.of_keys("color", "cost")),
        (15, FieldMask.of_keys("traits")),
        (10, FieldMask.of_keys("name")),
    ]
)

# Dragon Ball Super Masters (tcgcsv binder, Limitless decks; only 367
# decks). color 74% vs 17%; energy_cost spells the color out ("2(YY)"),
# so it is masked with it; special_traits and character 1.7x and 5.3x.
_DB_MASTERS_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (25, FieldMask()),
        (50, FieldMask.of_keys("color", "energy_cost")),
        (15, FieldMask.of_keys("special_traits", "character")),
        (10, FieldMask.of_keys("name")),
    ]
)

# Battle Spirits Saga (tcgcsv binder, Limitless decks). color 57% vs 19%;
# family 6% vs 1%.
_BATTLE_SPIRITS_SAGA_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (30, FieldMask()),
        (45, FieldMask.of_keys("color")),
        (15, FieldMask.of_keys("family")),
        (10, FieldMask.of_keys("name")),
    ]
)

# Star Wars: Unlimited (tcgjson binder, Limitless decks). aspects 26% vs
# 7%; set is 64% vs 55% (few sets yet), not deck-naming; traits 1.6x.
_STAR_WARS_UNLIMITED_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (35, FieldMask()),
        (40, FieldMask.of_keys("aspects")),
        (15, FieldMask.of_keys("traits")),
        (10, FieldMask.of_keys("name")),
    ]
)

# Lorcana (tcgjson binder, Limitless decks). A deck is two inks: ink 49%
# vs 16%. Nothing else is above 1.3x.
_LORCANA_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (30, FieldMask()),
        (50, FieldMask.of_keys("ink")),
        (10, FieldMask.of_keys("classifications")),
        (10, FieldMask.of_keys("name")),
    ]
)

# Yu-Gi-Oh (YGOPRODeck binder and decks). No field nearly names a deck:
# archetypes live in the name and text, not a field. monster_type 14% vs
# 3%, attribute 17% vs 10%; the name carries the archetype.
_YUGIOH_MASKS: DropTable[FieldMask] = DropTable.of(
    [
        (50, FieldMask()),
        (30, FieldMask.of_keys("monster_type", "attribute")),
        (20, FieldMask.of_keys("name")),
    ]
)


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


# Each game's deck-defining mask table: the one source of both the object
# trainer's default augmentations and the chunk mods' key groups
_DECK_MASKS: Mapping[GameId, DropTable[FieldMask]] = {
    GameId.GWENT: _GWENT_MASKS,
    GameId.SLAY_THE_SPIRE_2: _STS2_MASKS,
    GameId.FLESH_AND_BLOOD: _FAB_MASKS,
    GameId.MTG: _MTG_MASKS,
    GameId.POKEMON: _POKEMON_MASKS,
    GameId.DOMINION: _DOMINION_MASKS,
    GameId.HEARTHSTONE: _HEARTHSTONE_MASKS,
    GameId.ONE_PIECE: _ONE_PIECE_MASKS,
    GameId.DIGIMON: _DIGIMON_MASKS,
    GameId.GUNDAM: _GUNDAM_MASKS,
    GameId.DRAGON_BALL_FUSION_WORLD: _DB_FUSION_WORLD_MASKS,
    GameId.DRAGON_BALL_MASTERS: _DB_MASTERS_MASKS,
    GameId.BATTLE_SPIRITS_SAGA: _BATTLE_SPIRITS_SAGA_MASKS,
    GameId.STAR_WARS_UNLIMITED: _STAR_WARS_UNLIMITED_MASKS,
    GameId.LORCANA: _LORCANA_MASKS,
    GameId.YUGIOH: _YUGIOH_MASKS,
}

DEFAULT_AUGMENTATIONS: Mapping[GameId, tuple[ModSpec, ...]] = {
    game: _standard_augmentations(masks) for game, masks in _DECK_MASKS.items()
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


def deck_key_groups_for(game: GameId) -> dict[frozenset[str], float]:
    """game's deck-defining mask table as top-level key groups and their
    chances: each FieldMask outcome becomes the set of its paths' first
    steps (a nested path such as FaB's ("back_face", "name") masks its
    whole top-level key), and outcomes that become the same set add their
    chances. The empty set is "mask nothing". {} for a game with no table.

    Inputs: game. Output: dict key group -> chance (summing to 1).
    Side effects: none. Exceptions: none.

    Example:
        >>> deck_key_groups_for(GameId.GUNDAM)[frozenset({"color"})]
        0.45
    """
    table = _DECK_MASKS.get(game)
    if table is None:
        return {}
    result: dict[frozenset[str], float] = {}

    # Each outcome's top-level keys; equal groups add their chances
    for mask, chance in table.outcome_probabilities().items():
        group = frozenset(str(path[0]) for path in mask.paths)
        result[group] = result.get(group, 0.0) + chance
    return result
