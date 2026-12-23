"""FixedKeys: a fixed set of fields per game (a masked-field dojo's
target fields), checked once when made; and top_level_keys, the one
reduction from field paths to the top-level keys a field chunker gives
each its own chunk (the deck masks' groups).

Each field is a KeyLineage: its tree keys, top-level first
(`attacks`, `attacks[*]`, `attacks[*].cost`; one key for a top-level
field). A run masks the deepest of them it holds (a tree run the whole
path, a field run its top-level key), so a nested field never masks
less than its own subtree, and masks only that where the run's trees
reach it.

Its registry ids are strict against leaks: every field of a game must
have a key of the run with a masked chunk in the game's X. A field with
none (its top-level key renamed in the binder, or a whole-card run) is an
error naming the game and the fields, never a silent "mask what exists",
since an unmasked field can give a label away. A renamed nested step is
not an error: the field falls back to an ancestor and masks more, never
less.
"""

from dataclasses import dataclass
from typing import Collection, Mapping

import numpy as np

from src.data_refinement.card_chunking.card_tree import wildcard_lineage_of
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.card_factory import FieldPath
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.game_chunks import GameChunks

# One field as its tree keys, top-level key first (wildcard_lineage_of)
KeyLineage = tuple[str, ...]


@dataclass(frozen=True)
class FixedKeys:
    """Hashable and immutable; make one with FixedKeys.of.

    pairs: (game, its fields) sorted by game; each field set non-empty,
        each field a non-empty KeyLineage, no game twice.
    """

    pairs: tuple[tuple[GameId, frozenset[KeyLineage]], ...]

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for no game, a game twice, a game with no
        field, an empty lineage or one holding a non-string, or pairs out
        of game order."""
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
            for lineage in keys:
                if not (
                    isinstance(lineage, tuple)
                    and lineage
                    and all(isinstance(key, str) for key in lineage)
                ):
                    raise ValueError(
                        f"fixed keys of {game.value}: {lineage!r} is not a key lineage"
                    )

    @classmethod
    def of(cls, keys: Mapping[GameId, Collection[str]]) -> "FixedKeys":
        """keys -> FixedKeys; each key is a one-key lineage, masked exactly
        (a config's fixed_keys, a top-level field).

        Inputs: keys (game -> its keys). Output: FixedKeys.
        Side effects: none. Exceptions: as the constructor, and for a
            bare string where a collection of keys belongs.

        Example:
            >>> FixedKeys.of({GameId.MTG: ["rarity"]}).lineages_of(GameId.MTG)
            frozenset({('rarity',)})
        """
        for game, names in keys.items():
            if isinstance(names, str):
                raise ValueError(
                    f"fixed keys of {game.value}: a key list, not {names!r}"
                )
        return cls._of_lineages(
            {game: [(name,) for name in names] for game, names in keys.items()}
        )

    @classmethod
    def of_paths(cls, paths: Mapping[GameId, Collection[FieldPath]]) -> "FixedKeys":
        """Field paths -> FixedKeys of their lineages (wildcard_lineage_of):
        each path masks its own subtree where a run's trees reach it.

        Inputs: paths (game -> its paths). Output: FixedKeys.
        Side effects: none.
        Exceptions: ValueError as of, or as wildcard_lineage_of.

        Example:
            >>> FixedKeys.of_paths({GameId.POKEMON: [("attacks", 0, "cost")]}
            ...     ).lineages_of(GameId.POKEMON)
            frozenset({('attacks', 'attacks[*]', 'attacks[*].cost')})
        """
        return cls._of_lineages(
            {
                game: [wildcard_lineage_of(path) for path in game_paths]
                for game, game_paths in paths.items()
            }
        )

    @classmethod
    def _of_lineages(
        cls, lineages: Mapping[GameId, Collection[KeyLineage]]
    ) -> "FixedKeys":
        """lineages -> FixedKeys, games in order; a field under another
        field of its game is dropped (the outer one masks it whole, and
        two fills of one subtree would count the field's presence).

        Private helper - callers are of and of_paths.
        Inputs: lineages (game -> its lineages). Output: FixedKeys.
        Side effects: none. Exceptions: as the constructor.
        """
        ordered = sorted(lineages.items(), key=lambda item: item[0].value)
        return cls(tuple((game, _outermost(found)) for game, found in ordered))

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

    def lineages_of(self, game: GameId) -> frozenset[KeyLineage]:
        """game's fields as lineages (empty for a game it does not name).

        Inputs: game. Output: frozenset. Side effects: none.
        Exceptions: none.

        Example:
            >>> FixedKeys.of({GameId.MTG: ["rarity"]}).lineages_of(GameId.GUNDAM)
            frozenset()
        """
        for named, keys in self.pairs:
            if named is game:
                return keys
        return frozenset()

    def key_ids(self, tables: ChunkTables, game: GameId) -> np.ndarray:
        """game's fields as registry ids, sorted and distinct, on the
        host: each field's deepest key that is a key of the run with a
        masked chunk in game's X.

        Inputs: tables, game (named here and in tables).
        Output: int64 [n], n >= 1. Side effects: one host read of game's
            masked chunk ids (at build time).
        Exceptions: ValueError naming game and every field with no
            maskable key (a renamed key, or a whole-card run).

        Example:
            >>> FixedKeys.of({GameId.MTG: ["rarity"]}).key_ids(tables, GameId.MTG)
            array([3])
        """
        chunks = tables.chunks_of(game)
        masked = chunks.masked_chunk_ids.tolist()
        ids: set[int] = set()
        missing: list[str] = []

        # Each field: its deepest key with a masked chunk, or missing
        for lineage in sorted(self.lineages_of(game)):
            key_id = _deepest_maskable(lineage, tables.registry, game, chunks, masked)
            if key_id is None:
                missing.append(lineage[-1])
            else:
                ids.add(key_id)
        if missing:
            raise ValueError(
                f"{game.value} has no maskable key {missing} (renamed in the "
                f"binder, or a whole-card run)"
            )
        return np.asarray(sorted(ids), dtype=np.int64)


def _outermost(lineages: Collection[KeyLineage]) -> frozenset[KeyLineage]:
    """lineages less each one another of them is a proper prefix of.

    Private helper - the caller is FixedKeys._of_lineages.
    Inputs: lineages. Output: frozenset. Side effects: none.
    Exceptions: none.
    """
    found = frozenset(lineages)
    return frozenset(
        lineage
        for lineage in found
        if not any(lineage[:depth] in found for depth in range(1, len(lineage)))
    )


def _deepest_maskable(
    lineage: KeyLineage,
    registry: KeyRegistry,
    game: GameId,
    chunks: GameChunks,
    masked: list[int],
) -> int | None:
    """The registry id of lineage's deepest key that game has with a
    masked chunk; None when it has none.

    Private helper - the caller is FixedKeys.key_ids.
    Inputs: lineage, registry (the run's), game, chunks (game's: its pad
        row means "no masked chunk"), masked (chunks' masked chunk per
        registry id, read once as a list). Output: int | None.
    Side effects: none. Exceptions: none.
    """
    for key in reversed(lineage):
        key_id = registry.id_of(game, key)
        if key_id != KeyRegistry.NO_KEY and masked[key_id] != chunks.pad_row:
            return key_id
    return None


def top_level_keys(paths: Collection[FieldPath]) -> frozenset[str]:
    """Each path's first step: the top-level key whose chunk holds it.

    Inputs: paths (each at least one step, starting with a key name).
    Output: frozenset. Side effects: none.
    Exceptions: ValueError for an empty path or one starting with an index.

    Example:
        >>> top_level_keys([("attacks", 0, "cost"), ("name",)])
        frozenset({'attacks', 'name'})
    """
    return frozenset(wildcard_lineage_of(path)[0] for path in paths)
