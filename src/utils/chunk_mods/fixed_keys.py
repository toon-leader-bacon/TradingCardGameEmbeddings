"""FixedKeys: a fixed set of top-level keys per game (a masked-field
dojo's target fields), checked once when made; and top_level_keys, the
one reduction from field paths to the top-level keys a field chunker
gives each its own chunk.

Its registry ids are strict: every key of a game must be a key of the
run that has a masked chunk in the game's X. A key missing there (renamed
in the binder, or a whole-card run) is an error naming the game and the
keys, never a silent "mask what exists", since an unmasked field can
give a label away.
"""

from dataclasses import dataclass
from typing import Collection, Mapping

import numpy as np

from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.card_factory import FieldPath
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables


@dataclass(frozen=True)
class FixedKeys:
    """Hashable and immutable; make one with FixedKeys.of.

    pairs: (game, its keys) sorted by game; each key set non-empty, no
        game twice.
    """

    pairs: tuple[tuple[GameId, frozenset[str]], ...]

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for no game, a game twice, a game with no
        key, or pairs out of game order."""
        games = [game for game, _ in self.pairs]
        if not games:
            raise ValueError("fixed keys name no game")
        if games != sorted(set(games), key=lambda game: game.value):
            raise ValueError("fixed keys need distinct games in game order (use of)")
        for game, keys in self.pairs:
            if not isinstance(keys, frozenset):
                raise ValueError(f"fixed keys of {game.value} must be a frozenset")
            if not keys:
                raise ValueError(f"fixed keys of {game.value} are empty")

    @classmethod
    def of(cls, keys: Mapping[GameId, Collection[str]]) -> "FixedKeys":
        """keys -> FixedKeys.

        Inputs: keys (game -> its top-level keys). Output: FixedKeys.
        Side effects: none. Exceptions: as the constructor, and for a
            bare string where a collection of keys belongs.

        Example:
            >>> FixedKeys.of({GameId.MTG: ["rarity"]}).keys_of(GameId.MTG)
            frozenset({'rarity'})
        """
        for game, names in keys.items():
            if isinstance(names, str):
                raise ValueError(
                    f"fixed keys of {game.value}: a key list, not {names!r}"
                )
        ordered = sorted(keys.items(), key=lambda item: item[0].value)
        return cls(tuple((game, frozenset(names)) for game, names in ordered))

    @property
    def games(self) -> frozenset[GameId]:
        """The games it names. Inputs: none. Output: frozenset.
        Side effects: none. Exceptions: none."""
        return frozenset(game for game, _ in self.pairs)

    def run_games(self, tables: ChunkTables) -> tuple[GameId, ...]:
        """The games it names that tables hold, in game order: the one
        walk every fixed-key form builds over.

        Inputs: tables. Output: tuple of GameId. Side effects: none.
        Exceptions: none.

        Example:
            >>> FixedKeys.of({GameId.MTG: ["rarity"]}).run_games(tables)
            (GameId.MTG,)
        """
        return tuple(game for game, _ in self.pairs if game in tables.games)

    def keys_of(self, game: GameId) -> frozenset[str]:
        """game's keys (empty for a game it does not name).

        Inputs: game. Output: frozenset. Side effects: none.
        Exceptions: none.
        """
        for named, keys in self.pairs:
            if named is game:
                return keys
        return frozenset()

    def key_ids(self, tables: ChunkTables, game: GameId) -> np.ndarray:
        """game's keys as registry ids, sorted, on the host;
        every one a key of the run with a masked chunk in game's X.

        Inputs: tables, game (named here and in tables).
        Output: int64 [n], n >= 1. Side effects: one host read of game's
            masked chunk ids (at build time).
        Exceptions: ValueError naming game and every key that is not
            maskable (a renamed key, or a whole-card run).

        Example:
            >>> FixedKeys.of({GameId.MTG: ["rarity"]}).key_ids(tables, GameId.MTG)
            array([3])
        """
        chunks = tables.chunks_of(game)
        masked = chunks.masked_chunk_ids.tolist()
        ids: list[int] = []
        missing: list[str] = []

        # Each key: a registry id with a masked chunk, or missing
        for key in sorted(self.keys_of(game)):
            key_id = tables.registry.id_of(game, key)
            if key_id == KeyRegistry.NO_KEY or masked[key_id] == chunks.pad_row:
                missing.append(key)
            else:
                ids.append(key_id)
        if missing:
            raise ValueError(
                f"{game.value} has no maskable key {missing} (renamed in the "
                f"binder, or a whole-card run)"
            )
        return np.asarray(sorted(ids), dtype=np.int64)


def top_level_keys(paths: Collection[FieldPath]) -> frozenset[str]:
    """Each path's first step: the top-level key whose chunk holds it.

    Inputs: paths (each at least one step, starting with a key name).
    Output: frozenset. Side effects: none.
    Exceptions: ValueError for an empty path or one starting with an index.

    Example:
        >>> top_level_keys([("attacks", 0, "cost"), ("name",)])
        frozenset({'attacks', 'name'})
    """
    result: set[str] = set()
    for path in paths:
        if not path or not isinstance(path[0], str):
            raise ValueError(f"field path {path!r} does not start with a key name")
        result.add(path[0])
    return frozenset(result)
