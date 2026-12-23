# card_chunking

How a card becomes the text the encoder reads: the one compact JSON
spelling of a card and of each of its fields, and the chunkers that
split a card into chunks.

A **chunk** is one piece of a card's text that gets its own vector. The
term is the retrieval-augmented-generation one: a document is split
into chunks, each embedded separately, and the whole document as one
chunk is a normal case. A **field** is one top-level key-value pair of
a card's `raw_content`; the field chunker makes one chunk per field.
A card's **chunk tree** has the whole card at its root, the fields at
depth 1, and nested dicts and lists opened below them; the tree chunker
makes the whole tree.
(Unrelated to the 17lands CSV chunks in `../seventeenlands/`, which are
pieces of a raw file.)

Everything that turns a card into encoder text goes through this
package: the chunk snapshots (`../snapshots/`), the object trainer's
`CardEmbeddingPipeline` and the whitening calibration
(`src/encoder_model/`), and the masking mods (`src/dojos/mods/`). It
imports only `src/schema/`.

## Files

- `card_text.py`: the spelling.
  - `serialize_card_to_json(card)`: the whole card's text, its
    `raw_content` as compact JSON (no spaces after `,` or `:`, non-ASCII
    kept, keys in their order).
  - `field_text(key, value)`: one field's text, `"key":value`, exactly
    as the pair reads inside the whole card's text.
  - `MASK_TOKEN` (`"[MASK]"`): what every masking edit writes in place
    of a hidden value.
- `card_tree.py`: `ChunkNode(key, text, parent)` and
  `card_tree_of(card)`, a card's whole tree, breadth-first (an explicit
  queue, no recursion); `()` for an empty `raw_content`.
  - Depth 0, the root: the whole card's text, key None.
  - Depth 1: one node per top-level key, exactly the field chunks.
  - Deeper: a dict value has one child per key; a list holding any dict
    or list has one child per element. Scalars, lists of scalars and
    empty containers are leaves.
  - A deeper node's text is `field_text(concrete path, value)`
    (`"attacks[1].cost":["Fire","Colorless"]`); its key is the wildcard
    path (`attacks[*].cost`), so one key names the same field on every
    card. Segments below depth 1 escape `\`, `.`, `[` and `]` with a
    backslash; a top-level key holding `.`, `[` or `]` keeps its
    spelling and is a leaf.
  - `parent` is the parent's index in the tree, None for a top node.
  - `wildcard_lineage_of(path)`: a field path's keys along the tree,
    top-level first (`("attacks", 0, "cost")` -> `attacks`, `attacks[*]`,
    `attacks[*].cost`), spelt by the same helper as the tree's keys; a
    top-level key holding a path character is its own lineage.
- `frontier_depth.py`: `FrontierDepth = Levels(count) | AllLeaves`,
  one type for every depth knob (a reader's base depth, an expansion's
  depth); `ROOT_DEPTH` (`Levels(0)`) and `FIELD_DEPTH` (`Levels(1)`);
  `frontier_depth_of(value)` parses a config int (-1 is `AllLeaves`) and
  `depth_value_of(depth)` writes it back.
  `card_tree.tree_frontier_of(tree, depth)` is a card's frontier: the
  nodes at depth plus every leaf above it, in tree order (a rootless
  tree's top nodes sit at depth 1; depth 0 on it is refused), and
  `tree_root_of(tree)` its root's index (None for a rootless tree).
- `chunker_kind.py`: `ChunkerKind` (`field`, `whole_card`, `tree`), the
  name configs, snapshot paths and stamps use.
- `chunkers.py`: `CardChunk(key, text)` (key None for a whole-card
  chunk) and the `Chunker` Strategy (an ABC):
  - `FieldChunker`: one chunk per top-level key, in the card's order;
    key and value encoded together. Nested values stay one chunk.
  - `WholeCardChunker`: one chunk, the whole card's text, key None.
  - `TreeChunker`: `chunk_tree_of` is `card_tree_of`; `chunks_of` is
    the depth-1 nodes, exactly `FieldChunker`'s chunks.
  - every chunker has `kind`, `version`, `has_roots` (False only for
    `FieldChunker`), `frontier_chunks_of(card, depth)` (`chunks_of` at
    `FIELD_DEPTH`, else the tree's frontier as `CardChunk`s: what the
    live path reads at a model's canonical depth), `chunks_of(card)` (`()` for an
    empty `raw_content`), `chunk_tree_of(card)` (by default each chunk
    as a top node with no children: the fields with no root, or the
    whole card's one chunk) and the shared `masked_chunk_of(key)`
    (`"key":"[MASK]"`, spelt like a real field chunk; a wildcard key
    reads `"attacks[*].cost":"[MASK]"`);
  - `chunker_of(kind)`: the one shared, stateless instance per kind.

## How it works

The feature cache is keyed by these exact bytes, so the spelling is
load-bearing: a field chunk is a substring of its card's text, and a
card's field chunks joined with `,` inside `{}` give back the whole
card's text. A tree node below depth 1 is not a substring (its text
spells its whole path); its text holds its path and value, so a node's
children depend only on its text. Changing what a chunker produces for any card means
bumping that chunker's `version`; its chunk snapshots then read as
stale and are rebuilt, and nothing silently mixes texts from two
versions.

## How to run

```python
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of

chunker = chunker_of(ChunkerKind.FIELD)
chunker.chunks_of(card)
# (CardChunk(key='name', text='"name":"Bolt"'), CardChunk(key='cost', text='"cost":1'))
chunker.masked_chunk_of("cost").text      # '"cost":"[MASK]"'
chunker_of(ChunkerKind.WHOLE_CARD).chunks_of(card)
# (CardChunk(key=None, text='{"name":"Bolt","cost":1}'),)
[n.text for n in chunker_of(ChunkerKind.TREE).chunk_tree_of(card)]
# for {"atk": [{"dmg": 3}]}:
# ['{"atk":[{"dmg":3}]}', '"atk":[{"dmg":3}]', '"atk[0]":{"dmg":3}', '"atk[0].dmg":3']
```
