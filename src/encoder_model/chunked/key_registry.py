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
        self._games = frozenset(game for game, _ in self._names)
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

    def holds_game(self, game: GameId) -> bool:
        """Whether some name is game's (the model's run had game's keys).

        Inputs: game. Output: bool. Side effects: none. Exceptions: none.

        Example:
            >>> registry.holds_game(GameId.GUNDAM)
            False
        """
        return game in self._games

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


def key_name_pairs(names: Sequence[KeyName]) -> list[list[str]]:
    """names as plain [game, key] pairs, in order: how files record key
    names (a checkpoint's registry, a key statistics file).

    Inputs: names. Output: list of [GameId value, key].
    Side effects: none. Exceptions: none.

    Example:
        >>> key_name_pairs([(GameId.MTG, "cost")])
        [['mtg', 'cost']]
    """
    return [[game.value, key] for game, key in names]


def key_names_of(pairs: object, where: str) -> list[KeyName]:
    """The key names key_name_pairs wrote.

    Inputs: pairs (a list of [game, key] string pairs), where (for
        messages, e.g. a file path).
    Output: list[KeyName], in order.
    Side effects: none.
    Exceptions: ValueError naming where for a value that is not a list
        of two-string pairs, or an unknown game.

    Example:
        >>> key_names_of([["mtg", "cost"]], "key_registry.json")
        [(<GameId.MTG: 'mtg'>, 'cost')]
    """
    if not isinstance(pairs, list):
        raise ValueError(f"{where}: key names must be a list of [game, key] pairs")
    result: list[KeyName] = []

    # Each pair is two strings, the first a known game
    for pair in pairs:
        if not (
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(part, str) for part in pair)
        ):
            raise ValueError(f"{where}: {pair!r} is not a [game, key] pair")
        try:
            game = GameId(pair[0])
        except ValueError as error:
            raise ValueError(f"{where}: {pair[0]!r} is not a game") from error
        result.append((game, pair[1]))
    return result
