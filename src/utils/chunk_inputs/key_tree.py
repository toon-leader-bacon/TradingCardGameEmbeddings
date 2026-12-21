"""KeyTree: the run's keys as a forest, host only: each registry key's
parent key (`attacks[*].cost` -> `attacks[*]` -> `attacks`), and from it
each key's descendants and ancestors. The tables subtree masking reads
(plans/step_planner.md, "Subtree masking"): selecting a key selects its
descendants, and a key deeper than a card's pointers reach is hidden
through its nearest ancestor the card holds.

Parents come from the chunk snapshots' trees, never from parsing key
text: a child chunk's key's parent is its parent chunk's key, so a
top-level key spelt with `.` or `[` is never mistaken for a deep one.
A field or whole-card run's keys are all top-level.
"""

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.data_refinement.snapshots.columns import NO_LOCAL_KEY_ID
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.game_id import GameId


@dataclass(frozen=True, eq=False)
class KeyTree:
    """The registry's keys as a forest.

    parents: int32 [K], registry id -> its parent key's registry id
        (KeyRegistry.NO_KEY for a top-level key, and for NO_KEY itself);
        read-only.
    """

    parents: np.ndarray

    def __post_init__(self) -> None:
        """Refuse parents that are not int32 1-D ids within [0, K), a
        parent for NO_KEY, or a cycle (a key its own ancestor).

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the problem.
        """
        parents = self.parents
        if parents.dtype != np.int32 or parents.ndim != 1:
            raise ValueError(
                f"parents is {parents.dtype} {parents.shape}, want int32 [K]"
            )
        if len(parents) and not (
            0 <= int(parents.min()) and int(parents.max()) < len(parents)
        ):
            raise ValueError("a parent is not a registry id")
        if len(parents) and parents[KeyRegistry.NO_KEY] != KeyRegistry.NO_KEY:
            raise ValueError("NO_KEY is not a key and has no parent")
        # Every key reaches a top-level key within K steps, or there is a cycle
        reached = parents.astype(np.int64)
        for _ in range(len(parents)):
            if (reached == KeyRegistry.NO_KEY).all():
                return
            reached = np.where(reached == KeyRegistry.NO_KEY, reached, parents[reached])
        raise ValueError("the key parents hold a cycle")

    def ancestors_of(self, key_id: int) -> tuple[int, ...]:
        """key_id's ancestors, nearest first (its parent, then its
        parent's parent, ...); () for a top-level key.

        Inputs: key_id (a registry id). Output: tuple of registry ids.
        Side effects: none. Exceptions: IndexError outside [0, K).

        Example:
            >>> tree.ancestors_of(registry.id_of(GameId.POKEMON, "attacks[*].cost"))
            (12, 11)   # attacks[*], attacks
        """
        result: list[int] = []
        # Walk up until a top-level key (a loop: parents are acyclic)
        parent = int(self.parents[key_id])
        while parent != KeyRegistry.NO_KEY:
            result.append(parent)
            parent = int(self.parents[parent])
        return tuple(result)

    def descendants_of(self, key_id: int) -> tuple[int, ...]:
        """key_id's descendants, in registry id order; () for a leaf key.

        Inputs: key_id (a registry id). Output: tuple of registry ids.
        Side effects: none. Exceptions: IndexError outside [0, K).

        Example:
            >>> tree.descendants_of(registry.id_of(GameId.POKEMON, "attacks"))
            (12, 13, 14)   # attacks[*], attacks[*].cost, attacks[*].name
        """
        result = [
            other
            for other in range(len(self.parents))
            if key_id in self.ancestors_of(other)
        ]
        return tuple(result)

    def subtree_mask(self, key_ids: Iterable[int]) -> np.ndarray:
        """key_ids and every descendant of theirs, as a registry mask (the
        one widening of a key set to its subtrees: ExpandFields' skipped
        keys, the absent key fill's present keys, the key-group selections).

        Inputs: key_ids (registry ids; NO_KEY, not a key, selects
            nothing). Output: bool [K].
        Side effects: none. Exceptions: IndexError outside [0, K).

        Example:
            >>> tree.subtree_mask([attacks_id]).sum()
            4   # attacks, attacks[*], attacks[*].cost, attacks[*].name
        """
        selected = np.zeros(len(self.parents), dtype=bool)
        selected[list(key_ids)] = True
        if len(selected):
            selected[KeyRegistry.NO_KEY] = False
        result = selected.copy()

        # Walk every key up its ancestors at once (a loop over levels)
        reached = self.parents.astype(np.int64)
        while (reached != KeyRegistry.NO_KEY).any():
            result |= selected[reached]
            reached = self.parents[reached].astype(np.int64)
        return result


def key_tree_of(
    snapshots: Mapping[GameId, ChunkSnapshot], registry: KeyRegistry
) -> KeyTree:
    """The KeyTree of snapshots' keys over registry: for each chunk with
    children, each child's key gets the chunk's key as its parent (a
    root's children, keyless parent, are top-level).

    Inputs: snapshots (each game's, the ones X is built from), registry
        (holding every key of each snapshot's game, or none of it: a
        game the registry never saw adds no parents).
    Output: KeyTree over len(registry) ids.
    Side effects: none.
    Exceptions: ValueError if a keyed chunk has a keyless child, or one
        key gets two parents (chunker bugs: a key's parent is fixed by
        its path).

    Example:
        >>> key_tree_of(snapshots, tables.registry).ancestors_of(cost_id)
    """
    result = np.full(len(registry), KeyRegistry.NO_KEY, dtype=np.int32)

    # Each game: every (parent chunk, child chunk) edge under a keyed
    # parent (a root's children stay top-level), as local keys
    for game, snapshot in snapshots.items():
        counts = np.diff(snapshot.child_offsets).astype(np.int64)
        parent_local = snapshot.chunk_key_ids[np.repeat(np.arange(len(counts)), counts)]
        child_local = snapshot.chunk_key_ids[snapshot.child_ids]
        keyed = parent_local != NO_LOCAL_KEY_ID
        if (child_local[keyed] == NO_LOCAL_KEY_ID).any():
            raise ValueError(f"a {game.value} chunk with a key has a keyless child")

        # In registry ids (a key the registry lacks adds nothing), each
        # child key set once
        to_registry = np.array(
            [registry.id_of(game, key) for key in snapshot.key_texts], dtype=np.int32
        )
        pairs = np.unique(
            np.stack(
                [to_registry[child_local[keyed]], to_registry[parent_local[keyed]]],
                axis=1,
            ),
            axis=0,
        )
        pairs = pairs[(pairs != KeyRegistry.NO_KEY).all(axis=1)]
        children, uses = np.unique(pairs[:, 0], return_counts=True)
        if (uses > 1).any():
            raise ValueError(f"key id {int(children[uses > 1][0])} has two parent keys")
        result[pairs[:, 0]] = pairs[:, 1]
    result.flags.writeable = False
    return KeyTree(result)
