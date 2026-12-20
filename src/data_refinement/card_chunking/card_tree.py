"""A card's chunk tree: the root is the whole card, its children are the
top-level fields, and nested dicts and lists open into deeper nodes.

- Depth 0: the root, `serialize_card_to_json(card)`, key None.
- Depth 1: one node per top-level key, `field_text(key, value)`, exactly
  FieldChunker's chunks.
- Deeper: a dict value has one child per key; a list holding any dict or
  list has one child per element. Scalars, lists of scalars and empty
  containers are leaves.

A deeper node's text is `field_text(concrete path, value)`, e.g.
`"attacks[1].cost":["Fire","Colorless"]`; its key is the path with list
indices as `[*]`, e.g. `attacks[*].cost`. Path segments below depth 1
escape `\\`, `.`, `[` and `]` with a backslash, so two paths below depth
1 never spell the same key. A top-level key holding `.`, `[` or `]` keeps
its spelling and is a leaf; such a key could still spell a deeper path's
key (`legal.std`), which no binder has today
(experiments/2026-12-19_chunk_forest_shape).
"""

from collections import deque
from dataclasses import dataclass
from typing import Any

from src.data_refinement.card_chunking.card_text import (
    field_text,
    serialize_card_to_json,
)
from src.schema.card import GenericCard

# The characters a path spends on its own structure (the backslash, the
# escape itself, is escaped too: _path_segment)
_PATH_CHARACTERS = (".", "[", "]")


@dataclass(frozen=True)
class ChunkNode:
    """One node of a card's chunk tree.

    key: the wildcard path (e.g. "attacks[*].cost"); None at the root.
    text: the concrete path and its value, exactly what the encoder reads.
    parent: the index of the parent in the tree's nodes; None for a top
        node (the root, or a field when a chunker has no root).
    """

    key: str | None
    text: str
    parent: int | None


@dataclass(frozen=True)
class _PendingNode:
    """A node waiting in card_tree_of's breadth-first queue.

    parent: its parent's index in the tree. concrete_path / wildcard_path:
    its path with list indices as numbers / as `*`. value: its JSON value.
    expandable: whether it opens into children (at depth 1 also needs a
    key free of path characters).
    """

    parent: int
    concrete_path: str
    wildcard_path: str
    value: Any
    expandable: bool


def card_tree_of(card: GenericCard) -> tuple[ChunkNode, ...]:
    """card's whole chunk tree, breadth-first: the root, then the
    depth-1 fields in key order, then each deeper level in order.

    Walks with an explicit queue, not recursion.

    Inputs: card.
    Output: tuple[ChunkNode, ...]; () for an empty raw_content.
    Side effects: none.
    Exceptions: TypeError for a non-JSON-serializable raw_content value.

    Example:
        >>> [n.text for n in card_tree_of(card)]   # {"atk": [{"dmg": 3}]}
        ['{"atk":[{"dmg":3}]}', '"atk":[{"dmg":3}]', '"atk[0]":{"dmg":3}', '"atk[0].dmg":3']
    """
    result: list[ChunkNode] = []
    if not card.raw_content:
        return ()

    # The root, then the top-level fields (a key holding a path
    # character keeps its spelling and stays a leaf)
    result.append(ChunkNode(None, serialize_card_to_json(card), None))
    queue: deque[_PendingNode] = deque()
    for key, value in card.raw_content.items():
        expandable = _is_expandable(value) and not any(
            character in key for character in _PATH_CHARACTERS
        )
        queue.append(_PendingNode(0, key, key, value, expandable))

    # Each node in breadth-first order, queueing its children
    while queue:
        pending = queue.popleft()
        index = len(result)
        result.append(
            ChunkNode(
                pending.wildcard_path,
                field_text(pending.concrete_path, pending.value),
                pending.parent,
            )
        )
        if pending.expandable:
            queue.extend(_children_of(pending, index))
    return tuple(result)


def _is_expandable(value: Any) -> bool:
    """Whether value has children: a non-empty dict, or a list holding
    any dict or list.

    Inputs: value (a JSON value). Output: bool. Side effects: none.
    Exceptions: none.
    """
    if isinstance(value, dict):
        return bool(value)
    if isinstance(value, list):
        return any(isinstance(item, (dict, list)) for item in value)
    return False


def _children_of(pending: _PendingNode, index: int) -> list[_PendingNode]:
    """The children of an expandable node, placed at index in the tree:
    one per dict key (`.segment`, escaped) or per list element (`[i]`,
    key `[*]`), in order.

    Inputs: pending (expandable: its value is a dict or a list), index
        (pending's own index, its children's parent).
    Output: list[_PendingNode]. Side effects: none. Exceptions: none.
    """
    if isinstance(pending.value, dict):
        segments = [
            ("." + _path_segment(key), child) for key, child in pending.value.items()
        ]
        suffixes = [(segment, segment, child) for segment, child in segments]
    else:
        suffixes = [(f"[{i}]", "[*]", child) for i, child in enumerate(pending.value)]
    return [
        _PendingNode(
            index,
            pending.concrete_path + concrete,
            pending.wildcard_path + wildcard,
            child,
            _is_expandable(child),
        )
        for concrete, wildcard, child in suffixes
    ]


def _path_segment(key: str) -> str:
    """A JSON key below depth 1 as a path segment: `\\`, `.`, `[` and `]`
    each escaped with a backslash (the backslash first, so an escape is
    never escaped again).

    Inputs: key. Output: str. Side effects: none. Exceptions: none.
    """
    result = key.replace("\\", "\\\\")
    for character in _PATH_CHARACTERS:
        result = result.replace(character, "\\" + character)
    return result
