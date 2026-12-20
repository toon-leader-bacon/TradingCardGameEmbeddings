# snapshots

Level-2 data refinement: read-only Arrow files compiled from the level-1
stores (`../card_binder/`, `../deck_box/`) in the shape training reads
fastest. A snapshot is never edited. It is stamped with the level-1
versions it was built from, and rebuilt by
`scripts/build_training_snapshots.py` when those change. Training only
reads snapshots: a missing or stale one raises `StaleSnapshotError`
naming that script.

Per game, under `data/derived/` (not in git):

- **Card snapshot**, `card_snapshots/<game>/cards.arrow`: one row per card
  of the game, plus the game's Unknown sentinel (added if the binder lacks
  it), ordered by `nocab_uuid` bytes. Columns: `nocab_uuid
  fixed_size_binary(16)` and `is_unknown bool`.
- **Deck snapshot**, `deck_snapshots/<game>/decks.arrow`: one row per deck
  of the game's published deck box (`data/final/decks/<game>.db`); a
  custom catalog box's (`../deck_box/deck_box_catalog.py`) lives under
  `deck_snapshots/<game>/<box>/` (`DeckSnapshot.default_directory(game,
  box)`). Each is ordered by deck `nocab_uuid` bytes. Columns: `nocab_uuid
  fixed_size_binary(16)` and `cards list<struct<card_index: uint16,
  count: uint8>>`, with one entry per distinct card, ascending by
  index. A deck's name and provenance are not kept.
- **Chunk snapshot**, `chunk_snapshots/<game>/<chunker>/`, one per
  chunker (`../card_chunking/`): the game's distinct chunk texts, each
  card row's chunk ids and root, and each chunk's children in the chunk
  tree. Three files, all carrying the same stamp (format version 2):
  - `chunks.arrow`: one row per distinct chunk text (row = chunk id):
    `text string`, `key_id int32` (`keys.arrow`'s row, -1 for a keyless
    chunk, a root), `child_ids list<int32>` (its children, in tree
    order; empty for a leaf, a masked chunk and every field or
    whole-card chunk). Includes one masked chunk (`"key":"[MASK]"`) per
    key, wildcard keys (`attacks[*].cost`) included.
  - `keys.arrow`: one row per distinct key (row = local key id): `key
    string`, `masked_chunk_id int32`.
  - `card_chunks.arrow`: one row per card snapshot row, in its order:
    `chunk_ids list<int32>`, in the card's key order (the tree's depth-1
    frontier: the fields; a whole-card chunker's one chunk) and
    `root_chunk_id int32` (the tree's root; -1 for the field chunker,
    whose trees have none); the sentinel's list is empty and its root
    -1.

  Chunk and key ids are local to one game and one build, assigned in
  first-seen order over each card row's tree (masked chunks last); a
  field or whole-card tree is its chunks, so their ids are as before
  the tree columns. A node's children depend only on its text, so one
  text with two sets of children is refused. A
  rebuild from the same inputs writes the same files. Texts are
  deduplicated within the game only; the feature cache, keyed by text,
  shares them across games.

## Card ids

There are two ids:
- `nocab_uuid` is a card's permanent identity, shared by the binder, the
  deck boxes and the metrics.
- `card_index` is a row of one card snapshot. It is valid only together
  with that snapshot's stamp, and the card snapshot is the only
  translation between the two ids. The deck snapshot stores indices, and
  its stamp embeds the stamp of the card snapshot those indices point
  into.

The card snapshot is stored rather than recomputed at startup so that a
code change in card ordering can never silently repoint every deck.

## Limits

- `uint16` indices cap a game at 65,536 card rows; the builder raises
  past that. MTG has about 35k.
- `uint8` counts cap a deck entry at 255. Larger counts are clipped
  (StS2 has runs of about 1k cards), and the builder logs one warning
  per build. The deck box keeps the true count.
- A deck card missing from the card snapshot maps to the sentinel's index
  and is logged.
- The deck box's version is a hash of its binder stamp and deck count
  (`DeckBox.version_for`). A change that keeps the count is invisible,
  so the snapshot is not rebuilt; `--force` rebuilds anyway. This risk is
  accepted.
- `int32` list offsets cap a game's card chunk entries at about 2.1
  billion; the chunk builder raises past that.

## Files

- `stamps.py`: `CardSnapshotStamp`, `DeckSnapshotStamp` and
  `ChunkSnapshotStamp` (its card snapshot's stamp, the chunker's kind and
  version, the format version), round-tripped through Arrow schema
  metadata; `StaleSnapshotError`, `StaleDeckBoxError`, `SNAPSHOT_ROOT`.
- `columns.py`: the column names and types the snapshots share, and the
  chunk snapshot's three schemas (the builder writes them, the reader
  checks them).
- `arrow_files.py`: atomic single-batch Arrow IPC writes, memory-mapped
  reads, and fixed-width byte views. Its errors are neutral. It is also
  used by `DeckSplitIndex` (`../../dojos/file_managers/`).
- `card_snapshot.py`: `CardSnapshot`, the reader. It checks the stamp
  against the live binder and builds `card_uuids` (index -> `UUID`)
  once.
- `deck_snapshot.py`: `DeckSnapshot`, the reader. It checks the stamp
  against the live deck box and the open card snapshot, and exposes the
  columns as read-only NumPy views: `deck_uuid_bytes`, `deck_offsets`
  (int32 CSR offsets), `card_indices` and `card_counts`.
- `chunk_snapshot.py`: `ChunkSnapshot`, the reader, and
  `chunk_stamp_for(card_snapshot, chunker)`, the one definition of a
  current chunk snapshot's stamp. `open` checks all three files' stamps
  against the open card snapshot and the chunker, their columns against
  the schemas in `columns.py`, one card row per card snapshot row, and
  every id inside its table. The frozen result exposes `chunk_texts`
  and `key_texts` as lists and `chunk_key_ids`, `masked_chunk_ids`,
  `card_offsets` (int32 CSR offsets) and `card_chunk_ids` as read-only
  NumPy views; `source_game` is its card snapshot's.
- `chunk_snapshot_build.py`: `build_chunk_snapshot(card_lookup,
  card_snapshot, chunker, directory)`. It refuses a lookup whose binder
  version is not the one the card snapshot was built from
  (`StaleSnapshotError`) and a non-sentinel row whose card the lookup
  lacks (`ValueError`).
- `build.py`: `build_card_snapshot` and `build_deck_snapshot`. The deck
  build streams `DeckLookup.deck_card_counts` once, in the box's storage
  order: one sequential pass over `deck_cards`, since reading 40 GB in
  uuid order is one random seek per deck. It then sorts the decks by
  uuid in memory. It refuses a deck box minted against another binder
  (`StaleDeckBoxError`) and a deck read twice (`ValueError`).

## How it works

```mermaid
flowchart LR
    Binder[(CardBinder jsonl)] --> BuildCards[build_card_snapshot] --> Cards[cards.arrow]
    Cards --> CardSnap[CardSnapshot]
    Binder --> BuildChunks[build_chunk_snapshot]
    CardSnap --> BuildChunks --> ChunkFiles[chunks / keys / card_chunks.arrow]
    ChunkFiles --> ChunkSnap[ChunkSnapshot]
    CardSnap --> ChunkSnap
    Box[(DeckBox sqlite)] --> BuildDecks[build_deck_snapshot]
    CardSnap --> BuildDecks --> Decks[decks.arrow]
    Decks --> DeckSnap[DeckSnapshot]
    CardSnap --> DeckSnap
    DeckSnap --> Dealer[DeckBoxDealer, via CardShelf]
```

Files are uncompressed Arrow IPC holding exactly one record batch, so
each column is one contiguous buffer that NumPy wraps without copying.
Each file is written under a temporary name and renamed into place.
Readers memory-map the file, so the OS pages it in as it is read. Read
the arrays, never per-element pyarrow scalars. A rebuild may replace a
file a running process has mapped; that process keeps reading the old
contents until it reopens.

`CardShelf` (`../../training/dojo_recipes/card_shelf.py`) opens each
game's snapshots once per process. Building a contrastive dojo checks
both levels before preflight: the deck box exists, and its snapshots
exist and match it. Checking the deck box version counts its decks,
which takes about 48 s cold on MTG.

## How to run

```
PYTHONPATH=. python3 scripts/build_training_snapshots.py --game mtg
PYTHONPATH=. python3 scripts/build_training_snapshots.py --all
PYTHONPATH=. python3 scripts/build_training_snapshots.py --game mtg --force
```

Run the script after card binder and deck box ingestion. It builds the
card snapshot, then one chunk snapshot per chunker, then the deck
snapshot. A snapshot that is already current is skipped unless
`--force` is given. A game with no published deck box gets no deck
snapshot.

```python
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot

chunks = ChunkSnapshot.open(
    ChunkSnapshot.default_directory(GameId.GUNDAM, ChunkerKind.FIELD),
    card_snapshot, chunker_of(ChunkerKind.FIELD))
row_ids = chunks.card_chunk_ids[chunks.card_offsets[r]:chunks.card_offsets[r + 1]]
[chunks.chunk_texts[i] for i in row_ids]     # card row r's field texts, in order
```
