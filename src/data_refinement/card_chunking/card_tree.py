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
from src.data_refinement.card_chunking.frontier_depth import (
    AllLeaves,
    FrontierDepth,
    Levels,
)
from src.schema.card import GenericCard
from src.schema.card_factory import FieldPath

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


def tree_frontier_of(
    tree: tuple[ChunkNode, ...], depth: FrontierDepth
) -> tuple[ChunkNode, ...]:
    """The card's frontier at depth: the tree's nodes depth levels below
    the root, plus every leaf reached sooner, in tree order. A keyed top
    node (a FieldChunker field) sits at depth 1, below a root the tree
    does not hold.

    Inputs: tree (a chunk_tree_of output), depth.
    Output: tuple[ChunkNode, ...]; () for an empty tree.
    Side effects: none.
    Exceptions: ValueError for depth 0 on a tree with no root.

    Example:
        >>> [n.key for n in tree_frontier_of(tree, Levels(2))]  # {"n": 1, "atk": [{"dmg": 3}]}
        ['n', 'atk[*]']
    """
    result: list[ChunkNode] = []

    # Validate: depth 0 needs a root
    has_root = tree_root_of(tree) is not None
    if tree and depth == Levels(0) and not has_root:
        raise ValueError("depth 0 reads a card's root; this tree has no root")

    # Each node's depth (a parent comes before its children; a rootless
    # tree's top nodes are depth 1) and whether it is a leaf
    depths: list[int] = []
    parents = {node.parent for node in tree}
    for node in tree:
        if node.parent is None:
            depths.append(0 if has_root else 1)
        else:
            depths.append(depths[node.parent] + 1)

    # The nodes at depth, and the leaves above it
    for index, node in enumerate(tree):
        if _is_on_frontier(depths[index], index not in parents, depth):
            result.append(node)
    return tuple(result)


def _is_on_frontier(node_depth: int, is_leaf: bool, depth: FrontierDepth) -> bool:
    """Whether a node at node_depth is on the frontier at depth: at that
    depth, or a leaf above it (every leaf, for AllLeaves).

    Inputs: node_depth, is_leaf, depth. Output: bool. Side effects: none.
    Exceptions: none.
    """
    if isinstance(depth, AllLeaves):
        return is_leaf
    return node_depth == depth.count or (is_leaf and node_depth < depth.count)


def tree_root_of(tree: tuple[ChunkNode, ...]) -> int | None:
    """The index of the tree's root: its one top node, when that node has
    no key (TreeChunker's root, WholeCardChunker's one chunk); None for
    an empty tree or a rootless one (FieldChunker's fields).

    Inputs: tree (a chunk_tree_of output). Output: 0 or None.
    Side effects: none. Exceptions: none.

    Example:
        >>> tree_root_of(chunker_of(ChunkerKind.FIELD).chunk_tree_of(card)) is None
        True
    """
    if tree and tree[0].parent is None and tree[0].key is None:
        return 0
    return None


def wildcard_lineage_of(path: FieldPath) -> tuple[str, ...]:
    """A field path -> the keys of the tree nodes along it, top-level key
    first, spelt as card_tree_of spells them (list indices as `[*]`, dict
    keys below depth 1 as `.segment`, escaped). A top-level key holding a
    path character is a leaf in every tree, so its lineage is itself.

    Inputs: path (at least one step, the first a key name).
    Output: tuple of keys, one per step (or one, for a leaf top key).
    Side effects: none.
    Exceptions: ValueError for an empty path or one starting with an index.

    Example:
        >>> wildcard_lineage_of(("attacks", 0, "cost"))
        ('attacks', 'attacks[*]', 'attacks[*].cost')
    """
    # Validate: a path starts with a key name
    if not path or not isinstance(path[0], str):
        raise ValueError(f"field path {path!r} does not start with a key name")
    top = path[0]
    if any(character in top for character in _PATH_CHARACTERS):
        return (top,)

    # Each deeper step extends the previous key, spelt as _children_of spells it
    result = [top]
    for step in path[1:]:
        result.append(result[-1] + _wildcard_suffix(step))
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
        suffixes = [
            (_wildcard_suffix(key), _wildcard_suffix(key), child)
            for key, child in pending.value.items()
        ]
    else:
        suffixes = [
            (f"[{i}]", _wildcard_suffix(i), child)
            for i, child in enumerate(pending.value)
        ]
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


def _wildcard_suffix(step: str | int) -> str:
    """One step below depth 1 as its part of a wildcard key: `[*]` for a
    list index, `.segment` (escaped) for a dict key. The one spelling
    card_tree_of and wildcard_lineage_of share.

    Inputs: step. Output: str. Side effects: none. Exceptions: none.
    """
    if isinstance(step, int):
        return "[*]"
    return "." + _path_segment(step)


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
