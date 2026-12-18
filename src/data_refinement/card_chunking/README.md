# card_chunking

How a card becomes the text the encoder reads: the one compact JSON
spelling of a card and of each of its fields, and the chunkers that
split a card into chunks.

A **chunk** is one piece of a card's text that gets its own vector. The
term is the retrieval-augmented-generation one: a document is split
into chunks, each embedded separately, and the whole document as one
chunk is a normal case. A **field** is one top-level key-value pair of
a card's `raw_content`; the field chunker makes one chunk per field.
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
- `chunker_kind.py`: `ChunkerKind` (`field`, `whole_card`), the name
  configs, snapshot paths and stamps use.
- `chunkers.py`: `CardChunk(key, text)` (key None for a whole-card
  chunk) and the `Chunker` Strategy (an ABC):
  - `FieldChunker`: one chunk per top-level key, in the card's order;
    key and value encoded together. Nested values stay one chunk.
  - `WholeCardChunker`: one chunk, the whole card's text, key None.
  - every chunker has `kind`, `version`, `chunks_of(card)` (`()` for an
    empty `raw_content`) and the shared `masked_chunk_of(key)`
    (`"key":"[MASK]"`, spelt like a real field chunk);
  - `chunker_of(kind)`: the one shared, stateless instance per kind.

## How it works

The feature cache is keyed by these exact bytes, so the spelling is
load-bearing: a field chunk is a substring of its card's text, and a
card's field chunks joined with `,` inside `{}` give back the whole
card's text. Changing what a chunker produces for any card means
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
```
