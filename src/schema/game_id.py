"""The fixed set of trading card games this system onboards.

GameId / GenericCard / GenericDeck form a thin identity envelope
(nocab_uuid / provenance / source_game / name) plus a free-form
raw_content blob, rather than a rigid shared schema that would force
semantically different per-game concepts (MTG mana cost vs. Pokemon
HP) into shared fields.
"""

from enum import Enum


class GameId(str, Enum):
    """Which trading card game a GenericCard/GenericDeck belongs to.

    Extensible per new game onboarded — adding a game to this system
    means adding a case here plus a CardIngestionStage for at least
    one raw source of that game's cards.

    Inputs: none (enum).
    Output: n/a.
    Side effects: none.
    Exceptions: none.
    """

    MTG = "mtg"
    POKEMON = "pokemon"
    YUGIOH = "yugioh"
    HEARTHSTONE = "hearthstone"
    GWENT = "gwent"
    SLAY_THE_SPIRE_2 = "slay_the_spire_2"  # Slay the Spire 2 (see
    # src/data_retrieval/spire_codex/downloader.py and
    # src/data_refinement/card_binder/spire_codex/ingestion_stage.py).
    FLESH_AND_BLOOD = "flesh_and_blood"  # Flesh and Blood (see
    # src/data_retrieval/cardvault_fabtcg/card_downloader.py and
    # src/data_refinement/card_binder/cardvault_fabtcg/ingestion_stage.py).
    DOMINION = "dominion"  # Dominion, the board/deckbuilding game (see
    # src/data_retrieval/dominiontabs/downloader.py and
    # src/data_refinement/card_binder/dominiontabs/ingestion_stage.py).
    LORCANA = "lorcana"  # Disney Lorcana (see
    # src/data_retrieval/tcgjson/downloader.py and
    # src/data_refinement/card_binder/tcgjson/ingestion_stage.py).
    # The tcgjson games, like LORCANA (cards from
    # src/data_refinement/card_binder/tcgjson/; YUGIOH above is one too).
    DIGIMON = "digimon"
    ONE_PIECE = "one_piece"
    STAR_WARS_UNLIMITED = "star_wars_unlimited"
    UNION_ARENA = "union_arena"
    RIFTBOUND = "riftbound"
    # The tcgcsv games, cards from src/data_refinement/card_binder/tcgcsv/
    # (TCGplayer's catalog via tcgcsv.com; src/data_retrieval/tcgcsv/).
    GUNDAM = "gundam"  # the Gundam Card Game (Bandai, 2025)
    DRAGON_BALL_FUSION_WORLD = "dragon_ball_fusion_world"  # Dragon Ball
    # Super Card Game Fusion World
    DRAGON_BALL_MASTERS = "dragon_ball_masters"  # Dragon Ball Super Card
    # Game, called Masters since Fusion World launched
    BATTLE_SPIRITS_SAGA = "battle_spirits_saga"


_GAMES: tuple[GameId, ...] = tuple(GameId)
_GAME_INDICES: dict[GameId, int] = {game: index for index, game in enumerate(_GAMES)}


def game_index_of(game: GameId) -> int:
    """game's index in GameId's declaration order: a compact int for host
    and device arrays (segment games). Run-local only, never stored:
    adding a game to the enum can reorder it.

    Inputs: game. Output: int. Side effects: none. Exceptions: none.

    Example:
        >>> game_at(game_index_of(GameId.MTG)) is GameId.MTG
        True
    """
    return _GAME_INDICES[game]


def game_at(index: int) -> GameId:
    """The game at index in GameId's declaration order (game_index_of's
    inverse).

    Inputs: index. Output: GameId. Side effects: none.
    Exceptions: IndexError for an index outside [0, len(GameId)) (a
        negative one too: -1 marks no game in the step buffers).

    Example:
        >>> game_at(0) is GameId.MTG
        True
    """
    if not 0 <= index < len(_GAMES):
        raise IndexError(f"no game at index {index}")
    return _GAMES[index]
