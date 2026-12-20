"""The snapshots' column names and types, shared by the builders, the
readers and the per-run caches numbered by a snapshot's rows."""

import pyarrow as pa

# Bytes in a nocab_uuid stored as fixed_size_binary
UUID_WIDTH = 16

# Both snapshots: each row's nocab_uuid, fixed_size_binary(UUID_WIDTH)
NOCAB_UUID_COLUMN = "nocab_uuid"

# Card snapshot: true on the game's Unknown sentinel row only
IS_UNKNOWN_COLUMN = "is_unknown"

# Deck snapshot: one (card_index, count) entry per distinct card of a deck
CARDS_COLUMN = "cards"
CARD_INDEX_FIELD = "card_index"
COUNT_FIELD = "count"
CARDS_TYPE = pa.list_(
    pa.struct([(CARD_INDEX_FIELD, pa.uint16()), (COUNT_FIELD, pa.uint8())])
)

# Chunk snapshot, chunks.arrow: one row per distinct chunk text of the game
CHUNK_TEXT_COLUMN = "text"
# ...and its key's local id (keys.arrow's row), NO_LOCAL_KEY_ID for none
CHUNK_KEY_ID_COLUMN = "key_id"
NO_LOCAL_KEY_ID = -1
# Every chunk snapshot id column (key_id, masked_chunk_id, chunk_ids' items)
CHUNK_ID_TYPE = pa.int32()

# ...and its children in the chunk tree (chunks.arrow rows, in tree
# order; empty for a leaf and for every masked chunk)
CHILD_IDS_COLUMN = "child_ids"

# Chunk snapshot, keys.arrow: one row per distinct key of the game's chunks
KEY_TEXT_COLUMN = "key"
MASKED_CHUNK_ID_COLUMN = "masked_chunk_id"

# Chunk snapshot, card_chunks.arrow: one row per card snapshot row, its
# chunk ids (chunks.arrow rows) in the card's key order
CHUNK_IDS_COLUMN = "chunk_ids"
CHUNK_IDS_TYPE = pa.list_(CHUNK_ID_TYPE)
# ...and its tree's root (a chunks.arrow row), NO_ROOT_CHUNK_ID when the
# chunker's trees have no root (FieldChunker) and for the Unknown row
ROOT_CHUNK_ID_COLUMN = "root_chunk_id"
NO_ROOT_CHUNK_ID = -1

# The chunk snapshot's three schemas (stamps are added as metadata): the
# one definition the builder writes and the reader checks
CHUNKS_SCHEMA = pa.schema(
    [
        (CHUNK_TEXT_COLUMN, pa.string()),
        (CHUNK_KEY_ID_COLUMN, CHUNK_ID_TYPE),
        (CHILD_IDS_COLUMN, CHUNK_IDS_TYPE),
    ]
)
KEYS_SCHEMA = pa.schema(
    [(KEY_TEXT_COLUMN, pa.string()), (MASKED_CHUNK_ID_COLUMN, CHUNK_ID_TYPE)]
)
CARD_CHUNKS_SCHEMA = pa.schema(
    [(CHUNK_IDS_COLUMN, CHUNK_IDS_TYPE), (ROOT_CHUNK_ID_COLUMN, CHUNK_ID_TYPE)]
)
