"""KeyRegistry: a run's one key-id space, (game, key) <-> id.

Training builds it at run start from the games' chunk snapshots; the
chunked model holds it, and a checkpoint records it by name, so ids are
run-local and never versioned. Id 0 is NO_KEY: whole-card chunks,
padding, and any key the registry does not hold.
"""

from typing import ClassVar, Sequence

from src.schema.game_id import GameId

# A key's name: the game it belongs to and its text
KeyName = tuple[GameId, str]


class KeyRegistry:
    """Ids for (game, key) names: id i + 1 is names[i]; id 0 is NO_KEY."""

    NO_KEY: ClassVar[int] = 0

    def __init__(self, names: Sequence[KeyName]) -> None:
        """Inputs: names (distinct (game, key) pairs, in id order from 1).
        Output: none (constructor). Side effects: none.
        Exceptions: ValueError if a name repeats.

        Example:
            >>> KeyRegistry([(GameId.MTG, "cost"), (GameId.MTG, "name")]).id_of(GameId.MTG, "name")
            2
        """
        self._names: tuple[KeyName, ...] = tuple(names)
        self._id_of_name = {
            name: key_id for key_id, name in enumerate(self._names, start=1)
        }
        if len(self._id_of_name) != len(self._names):
            repeated = sorted(
                {
                    f"{game.value}:{key}"
                    for game, key in self._names
                    if self._names.count((game, key)) > 1
                }
            )
            raise ValueError(f"key names repeat: {', '.join(repeated)}")

    def id_of(self, game: GameId, key: str | None) -> int:
        """key's id in game; NO_KEY for None or a name the registry lacks.

        Inputs: game, key. Output: int.
        Side effects: none. Exceptions: none.

        Example:
            >>> registry.id_of(GameId.MTG, None)
            0
        """
        if key is None:
            return self.NO_KEY
        return self._id_of_name.get((game, key), self.NO_KEY)

    def names(self) -> tuple[KeyName, ...]:
        """Exactly the constructor's names, ids 1..len(self) - 1 in order
        (NO_KEY excluded): what a checkpoint records.

        Inputs: none. Output: tuple of (GameId, str).
        Side effects: none. Exceptions: none.
        """
        return self._names

    def __len__(self) -> int:
        """K: the id count, NO_KEY included. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return len(self._names) + 1

    def __eq__(self, other: object) -> bool:
        """Equal when both hold the same names in the same order.
        Inputs: other. Output: bool. Side effects: none.
        Exceptions: none."""
        return isinstance(other, KeyRegistry) and self._names == other._names

    def __hash__(self) -> int:
        """Hash of the names. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return hash(self._names)
