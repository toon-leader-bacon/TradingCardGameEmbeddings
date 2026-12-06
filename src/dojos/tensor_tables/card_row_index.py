"""CardRowIndex: nocab_uuid bytes -> card row, per game.

The only place in the tensor tables where a card's permanent identity
becomes a row of the run's card snapshot. Built once per run from the
card snapshots; the Tensorizer reads it for every card column.
"""

from typing import Mapping, NamedTuple

import numpy as np

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.columns import UUID_WIDTH
from src.schema.game_id import GameId

# What rows_of returns for a uuid that is not a card of the game
UNKNOWN_ROW = -1


class GameKeys(NamedTuple):
    """One game's part of the index.

    keys: the snapshot's uuids as a sortable 1-D array, in row order
        (strictly ascending). unknown_row: the Unknown sentinel's row.
    """

    keys: np.ndarray
    unknown_row: int


class CardRowIndex:
    """Per game, the snapshot's card uuids as sorted 16-byte keys, so a
    lookup is a binary search (the snapshot's rows are already ordered by
    nocab_uuid bytes, so the row is the key's position)."""

    def __init__(self, games: Mapping[GameId, GameKeys]) -> None:
        """Hold already-built keys; use of() to build them.

        Inputs: games (per game, its keys and Unknown row).
        Output: none. Side effects: none. Exceptions: none.
        """
        self._games = games

    @classmethod
    def of(cls, card_snapshots: Mapping[GameId, CardSnapshot]) -> "CardRowIndex":
        """The index over every run game's card snapshot.

        Inputs: card_snapshots (the run's, by game).
        Output: CardRowIndex.
        Side effects: none (views the snapshots' uuid bytes; one key array
            per game).
        Exceptions: ValueError if a snapshot's uuids are not strictly
            ascending (its rows would not be the keys' positions).

        Example:
            >>> index = CardRowIndex.of({GameId.MTG: shelf.card_snapshot(GameId.MTG)})
        """
        games: dict[GameId, GameKeys] = {}

        # Each game's uuids as sortable keys, checked ascending
        for game, snapshot in card_snapshots.items():
            keys = sortable_keys(snapshot.uuid_bytes)
            _require_strictly_ascending(game, keys)
            games[game] = GameKeys(keys, snapshot.unknown_index)

        return cls(games)

    def rows_of(self, game: GameId, uuid_bytes: np.ndarray) -> np.ndarray:
        """Each uuid's card row in game's snapshot.

        Inputs: game (a run game), uuid_bytes (uint8 [n, 16], nocab_uuid
            bytes; a string column is converted by its column encoder
            before this).
        Output: np.ndarray int32 [n]: the row, or UNKNOWN_ROW for a uuid
            the snapshot lacks and for the Unknown sentinel's own uuid (it
            stands for a missing card, never names one).
        Side effects: none.
        Exceptions: ValueError for a game outside the index or uuid_bytes
            of another dtype or shape.

        Example:
            >>> index.rows_of(GameId.MTG, uuid_bytes)
            array([  812, 20031,    -1], dtype=int32)
        """
        # Validate inputs
        game_keys = self._game_keys(game)

        # Binary search each key
        result = positions_of(game_keys.keys, uuid_bytes).astype(np.int32)

        # The Unknown sentinel is not a card
        result[result == game_keys.unknown_row] = UNKNOWN_ROW
        return result

    def _game_keys(self, game: GameId) -> GameKeys:
        """game's part of the index.

        Private helper - single consumer is rows_of.
        Inputs: game. Output: GameKeys. Side effects: none.
        Exceptions: ValueError naming the game and the index's games.
        """
        if game not in self._games:
            games = sorted(known.value for known in self._games)
            raise ValueError(
                f"game {game.value!r} is not in the card row index {games}"
            )
        return self._games[game]


def positions_of(keys: np.ndarray, uuid_bytes: np.ndarray) -> np.ndarray:
    """Each uuid's position among keys (sortable_keys of strictly
    ascending uuids), by binary search.

    Inputs: keys, uuid_bytes (uint8 [n, 16]).
    Output: int64 [n], the position or -1 (UNKNOWN_ROW) for a uuid
        absent from keys.
    Side effects: none.
    Exceptions: ValueError for uuid_bytes of another dtype or shape.

    Example:
        >>> positions_of(sortable_keys(snapshot.uuid_bytes), uuid_bytes)
        array([812,  -1])
    """
    _require_uuid_bytes(uuid_bytes)
    result = np.full(len(uuid_bytes), UNKNOWN_ROW, dtype=np.int64)

    # Keep each searched position whose key matches
    wanted = sortable_keys(uuid_bytes)
    positions = np.searchsorted(keys, wanted)
    in_range = positions < len(keys)
    found = in_range.copy()
    found[in_range] = keys[positions[in_range]] == wanted[in_range]
    result[found] = positions[found]
    return result


def sortable_keys(uuid_bytes: np.ndarray) -> np.ndarray:
    """uint8 [n, 16] uuid bytes as a 1-D array whose numpy order is the
    bytes' lexicographic order (a contiguous fixed-width bytes view), so
    searchsorted and == work on it.

    Inputs: uuid_bytes (uint8 [n, 16]). Output: np.ndarray [n].
    Side effects: none (copies only when the input is not contiguous).
    Exceptions: none.

    Example:
        >>> keys = sortable_keys(np.array([[0] * 15 + [2], [0] * 15 + [1]], np.uint8))
        >>> np.argsort(keys).tolist()
        [1, 0]
    """
    # A fixed-width bytes dtype compares lexicographically; every key is
    # exactly UUID_WIDTH bytes, so its null padding never merges two keys
    contiguous = np.ascontiguousarray(uuid_bytes)
    return contiguous.view(f"S{UUID_WIDTH}").reshape(len(contiguous))


def _require_strictly_ascending(game: GameId, keys: np.ndarray) -> None:
    """Raise unless keys are strictly ascending.

    Private helper - single consumer is of.
    Inputs: game (for the message), keys. Output: none.
    Side effects: none. Exceptions: ValueError naming the game.
    """
    if len(keys) > 1 and not bool(np.all(keys[:-1] < keys[1:])):
        raise ValueError(
            f"{game.value} card snapshot's uuids are not strictly ascending; "
            "its rows are not the index's positions"
        )


def _require_uuid_bytes(uuid_bytes: np.ndarray) -> None:
    """Raise unless uuid_bytes is uint8 of shape [n, 16].

    Private helper - single consumer is positions_of.
    Inputs: uuid_bytes. Output: none. Side effects: none.
    Exceptions: ValueError naming the dtype and shape found.
    """
    if (
        uuid_bytes.dtype != np.uint8
        or uuid_bytes.ndim != 2
        or uuid_bytes.shape[1] != UUID_WIDTH
    ):
        raise ValueError(
            f"uuid bytes must be uint8 [n, {UUID_WIDTH}], not "
            f"{uuid_bytes.dtype} {list(uuid_bytes.shape)}"
        )
