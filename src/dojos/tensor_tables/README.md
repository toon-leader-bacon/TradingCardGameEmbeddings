# tensor_tables

Refined data as tensors for the resident dojos (`../resident/`). Here:
the shared deck tables, one deck source's decks as card rows, built once
per run and read by every dojo that names the source; the card row
index, where a card's uuid becomes a card snapshot row; the table
store, a disk cache of stamped tables that dojos keep between runs; and
the metric tables: a metric file's columns, declared once, tensorized
into typed per-split tables (`MetricDeclaration` -> `Tensorizer` ->
`SplitTables`). The metric dojos that read them are in
`src/dojos/resident/metric/`.

## Files

- `deck_source.py`: `DeckSourceId(game, box)`, a game plus a deck box
  catalog name (`../../data_refinement/deck_box/deck_box_catalog.py`).
  `DeckSourceId.main(game)` is the game's main box (full, completed decks
  only); `deck_box_path()` asks the catalog for the live box's path
  (`KeyError` for an unknown name); `snapshot_directory()` is where its
  deck snapshot lives (`<game>/` or `<game>/<box>/`); `label()` is `"mtg"` or `"mtg/<box>"`
  for logs and errors. A plain value: it opens nothing. Its own module
  because the dojo contract (`ResidentDojo.deck_sources()`) names it.
- `deck_table.py`:
  - `DeckTable`: one source's decks in CSR form. Host, read-only:
    `host_offsets` (int64 `[decks + 1]`), `split_decks` (per split, the
    deck ids in it, ascending; a deck of more than `MAX_DECK_CARDS` =
    `BIN_WIDTH` (256) distinct cards is in none, logged at build: one
    step bin holds a deck whole; interim, see
    `src/data_refinement/deck_box/TODO.md`), `split_codes` (each deck's split as a
    `SPLIT_ORDER` code), `host_visible_counts` (per split, int32
    `[decks]`), `host_copies` (uint8 `[entries]`, each entry's copy
    count, host only), and `host_card_rows` (a view of the pinned card
    rows, for build-time host work). `ids_of(uuid_bytes)` maps deck
    uuids to deck ids by binary search (-1 for a deck it lacks). On the current tier: `offsets`, `card_rows` (int32
    `[entries]`; widen when gathering) and `visible_counts(split)`.
    `nbytes()` (from shapes) and `move_to(tier)` (idempotent; DEVICE
    copies the pinned tensors non-blocking, PINNED drops the device
    copies) make it a StageManager unit. Dojos refer to decks by id and
    read the tensors through the table at each step, since a move
    replaces them.
  - `DeckTable.of(source, deck_snapshot, split_index, holdout, device)`
    builds it on the host (pinned when the device is a GPU).
  - `DeckTables(shelf, card_snapshots, holdout, device)`: the run's
    registry. `table_of(source)` builds a table on the first request and
    returns the same one after; `built()` hands every table to the
    StageManager and closes the registry to new sources. It refuses a
    game outside the run (before any I/O), a deck snapshot over another
    card snapshot than the run's, and a new source after `built()`.
  - `DeckSnapshotShelf`: what opens deck snapshots (per game and box)
    and deck splits once per process; `CardShelf` (`../../training/dojo_recipes/`) satisfies
    it.
- `card_row_index.py`: `CardRowIndex.of(card_snapshots)` holds each
  game's card uuids as sorted 16-byte keys (`CardSnapshot.uuid_bytes`,
  no copy); `rows_of(game, uuid_bytes)` takes uint8 `[n, 16]` and returns
  int32 rows by binary search, `UNKNOWN_ROW` (-1) for a uuid the snapshot
  lacks and for the Unknown sentinel's own uuid. The only place a uuid
  becomes a row. `of` refuses a snapshot whose uuids are not strictly
  ascending; `rows_of` refuses a game outside the index or bytes of
  another shape. All 18 games' snapshots index in about 2 ms.
  `positions_of(keys, uuid_bytes)` is the shared binary search
  (`DeckTable.ids_of` uses it over deck uuids).
- `card_tiers.py`: `tier_ranks(card_snapshot, holdout)`, each card
  row's tier as its index in `TIER_ORDER`, `UNKNOWN_RANK` for the
  sentinel; deck tables order entries by it, metric tables split and
  filter by it.
- `columns.py`: the declaration vocabulary, frozen values only. Inputs
  (`InputColumn(name, encoder, policy, max_missing_fraction,
  min_cards)`): `CardColumn`, `CardListColumn` (optional copies column),
  `DeckColumn` (`distinct`, `always_included`, `excluding`). Policies
  (`MissingCardPolicy`): `DropExample`, `DropCard`, `Placeholder`.
  Labels (`LabelColumn`): `FloatLabel`, `ClassLabel` (`Unmatched` drop or
  fold), `BucketedClassLabel`, `MultiHotLabel`, `DistributionLabel`,
  `MaskedVectorLabel` (values and counts columns, and a buckets column or list positions),
  `PickIndexLabel` (`can_skip`, `many`, `min_options`). Split rules
  (`SplitRule`): `ByCardTier`, `ByRow(seed)`, `ByDeck(input)`,
  `ByGroupColumn(column)`. Each refuses its own impossible values.
- `metric_declaration.py`: `MetricSourceSpec(path, game, game_column)`
  (one game, or a column naming each row's) and `MetricDeclaration(name,
  source, inputs, label, split_rule, anchor)`, which refuses references
  to missing inputs or inputs of the wrong kind, a predicted card (a
  pick's options, a deck's excluded card) that is not the anchor, and
  the tier rule's illegal states (below). `fingerprint()` is its stamp's declaration.
- `metric_source.py`: `MetricSource.open(declaration, card_stamps)`
  reads the footer (`SourceFooter`: binder versions and deck boxes per
  game), keeps the file's run games, and refuses a footer without
  metadata, of the wrong game shape, with no run game, with another
  binder version than a run card snapshot's, or, for a declaration with
  deck inputs, without a deck box name (a file written before footers
  named their box: re-run it). `batches()` streams the declared columns
  only. `version` is the footer's versions and boxes plus the file's
  size and modification time.
- `input_tables.py`: the one family of per-example inputs, numpy on the
  host, used from encoding to storage: `CardInputTable(card_rows)`,
  `CardListInputTable(card_rows, offsets, copies)` (CSR),
  `DeckInputTable(deck_ids, excluded_rows, extra)`; and `ExampleLabels(values,
  mask)`. Each gathers any example ids (lists re-packed), concatenates,
  and writes and reads its arrays (`INPUT_TABLE_KINDS` maps a stored
  kind back to its class).
- `column_encoding.py`: input encoders (Strategy, chosen by
  `input_encoding_of`): Arrow columns -> input tables, the parse
  boundary. Uuids may be 16-byte binary or strings (hex, hyphens
  ignored, any case); a null or malformed uuid is an unknown card.
- `label_encoding.py`: label encoders (Strategy, `label_encoding_of`):
  each decides which rows become examples (`EncodedLabels.source_rows`:
  drops and a pick list's fan-out) and fits its TRAIN statistics.
- `split_assignment.py`: the split rules' pieces: `tier_split_codes`
  (rank -> code, derived from `own_tier`) and `hashed` (a seeded
  splitmix64 over integers or values' text), carved by
  `HoldoutSpec.split_codes_of` (`../../schema/holdout.py`).
- `card_usability.py`: `usable_examples(declaration, inputs, labels,
  context)`, one game and split's examples through the tier rule and
  every input's policy (below).
- `split_tables.py`: `ExampleTable(inputs, labels, count, game_ranges)`
  (sorted by game; `gathered(example_ids)`), `InputCounts`,
  `TensorizeReport`, `LabelStatistics`, and `SplitTables(splits,
  deck_sources, statistics, report)`, a `StoredTable` (`arrays.npz` and
  `header.json`; another layout version or a malformed file is a
  `ValueError`, so the store rebuilds).
- `tensorizer.py`: `Tensorizer(card_rows, card_snapshots, deck_tables,
  holdout)`; `stamp_of(declaration)` and `tables(declaration)`, both
  over the same opened source (`tables` refuses a file that changed in
  between). `DojoBuildContext.tensorizer` (`../resident/dojo_building.py`)
  builds the run's on first use.
- `table_stamp.py`: `TableStamp(source_version, card_snapshots,
  deck_snapshots, holdout, declaration, builder_version)`, everything a
  stored table was built from. `to_json` is canonical (sorted keys, deck
  sources sorted by game and box), `from_json` is its parse step
  (`ValueError` for text that is not JSON or names an unknown game,
  `TypeError` for JSON of another shape, through
  `../../schema/json_checks.py`); `changed_fields(other)` names the
  differing fields. The snapshot stamps write their own fields
  (`to_json_object`, `../../data_refinement/snapshots/stamps.py`).
- `table_store.py`: `StoredTable` (a table that can `save(path)` and
  `load(path)` itself) and `TableStore(directory)`.
  `tables_for(name, stamp, kind, build)` loads the entry `name` when its
  stamp equals `stamp`, else calls `build`, stores the result and returns
  it. `TABLE_STORE_ROOT` is `data/derived/tensor_tables/`; run assembly
  hands a store over it to every dojo (`DojoBuildContext.table_store`).

## How it works

Within each deck, entries (one per distinct card; copy counts beside
them on the host) are ordered by card tier, `holdout.TIER_ORDER` (TRAIN, VALIDATION,
TEST), then the Unknown sentinel, and by ascending card row within a
tier. A split sees nested tiers (TRAIN within VALIDATION within TEST),
so split S's visible entries of deck d are its first
`visible_counts(S)[d]` entries. That costs one int32 per deck and split
instead of a mask per entry and split (MTG's main box has about 176M
entries), and a reader drawing visible cards draws positions in the
prefix. The Unknown sentinel is never visible. `DeckTable.of` refuses a
holdout whose visible tiers do not nest this way.

The order is a counting sort over the four ranks, done in blocks of
whole decks (about 16M entries each): each entry's new position is its
deck's start, plus its deck's entries of lower rank, plus its place
among its deck's entries of its own rank. Each block's card rows are
gathered before the next block starts, so the only full-length array
the build makes is the int32 card rows (and the uint8 copy counts,
gathered through the same order). The same pass counts each deck's
entries per rank, which gives every split's visible counts.
MTG's main box (176M entries, 7.1M decks) builds in about 25 s and
takes 0.79 GiB on the device.

Deck splits come from the shelf's `DeckSplitIndex`
(`../file_managers/deck_split_index.py`, cached on disk), so a run does
not hash every deck again.

### Metric tables

```mermaid
flowchart LR
    F[metric parquet] --> S[MetricSource<br/>footer checked]
    S -->|record batches,<br/>split by game| E[input encoders<br/>label encoder]
    E -->|examples| SP[split codes<br/>one match over SplitRule]
    SP --> U[usable_examples<br/>per split]
    U --> A[accumulate<br/>per split and game]
    A --> T[SplitTables<br/>+ TRAIN statistics + report]
```

A declaration names its **anchor**, the card an example is about: a
`CardColumn` input with `DropExample`, or the picked option of a
`PickIndexLabel` (its options input); deck-shaped examples have none.
The tier rule: an anchor is usable on split S only if its tier is S's
own, so no TRAIN card is ever a VALIDATION or TEST example's subject.
An anchored declaration splits `ByCardTier` (an example's split is its
anchor's tier) or by groups (`ByDeck`, `ByGroupColumn`), where an
off-tier anchor drops its example; never `ByRow`. A declaration that predicts a card (a pick, a deck's
excluded card) anchors on it. `ByCardTier` needs an
anchor and refuses a skippable pick (a skip has no anchor; under a
grouped rule it passes the tier rule).

The label picks the examples first: it drops rows it cannot read and
fans a list of picks out, and the inputs are gathered per example. Then
each example gets a split code: its anchor's tier, its deck's split
(the deck table's `split_codes`, shared with contrastive draws), or a seeded hash
carved by the holdout's deck split ratios (`ByRow` hashes the row's
place in the file with its own seed; `ByGroupColumn` the column's value
with the holdout's seed; a held-out game's rows are TEST). An unknown
anchor or deck has no split (`unsplit` in the report).

Per split, `usable_examples` runs in stages, each counting only the
examples still alive, so an example is counted as dropped once: the tier
rule (`off_tier`), then each input in declaration order. A card
reference is unknown (no card row) or hidden (its tier not visible to
the split). The input's policy then acts: `DropExample` drops the
example, `DropCard` removes the card from its list (a pick index moves
past removed options; a removed pick drops the example), `Placeholder`
puts the game's Unknown sentinel row in its place. `max_missing_fraction`
(unusable share of the raw list) and `min_cards` (usable cards) drop the
rest; a single card is a list of one. A pick whose option was
removed, or whose list is left with fewer than `min_options`, is
dropped on the options input's count; each count (`InputCounts`) is
over the examples alive when its stage ran. A deck's hidden entries stay in
the deck table (each split sees a prefix): its counts come from the
visible counts, and the dojo applies `Placeholder` or `DropCard` when it
builds its order; an unknown deck drops its example.

Each split's examples are concatenated sorted by game (`game_ranges`),
and the label encoder fits `LabelStatistics` on TRAIN: a float label's
mean and population standard deviation, class-like labels' per class or
dimension weights. A split with no examples is an empty table of the
same kinds; no example in any split is an error. The tables' stamp:
the source's version, the card snapshot stamps of its run games, its
deck sources' snapshot stamps, the holdout, the declaration's
fingerprint and `TENSORIZER_VERSION` (a chunker change does not rebuild
them: rows index card snapshots, not chunks).

### The table store

```mermaid
flowchart LR
    R[tables_for name, stamp] --> S{stored stamp.json<br/>parses and equals stamp?}
    S -->|yes| L[kind.load table]
    L -->|loads| OUT[table]
    L -->|OSError / ValueError| B
    S -->|no entry, unreadable, or changed| B[build]
    B --> W[replace_directory:<br/>table, then stamp.json]
    W --> OUT
```

Each entry is a directory, `<directory>/<name>/`, holding `table` (the
table's own file or files) and `stamp.json`. Names are letters, digits,
`.`, `_` and `-` (e.g. `card_average.mtg`), never ending `.tmp` (that is
another entry's staging directory). An entry is written whole
through `replace_directory` (`../../utils/directory_swap.py`), so a
failed build or write leaves the previous entry in place and an
interrupted one never pairs a stamp with a partial table. A missing or
changed stamp logs one info line naming the changed fields; a table
whose `load` raises `OSError` or `ValueError` is rebuilt with a warning.

There is one entry per name, so a run with another holdout or snapshot
rebuilds the entry rather than keeping both. Two processes must not
write the same name at once. On Windows a table whose `load`
memory-maps its files keeps them open, and replacing that entry in the
same process then fails: such a table copies what it reads.

## How to run

```python
deck_tables = DeckTables(CardShelf(), card_snapshots, holdout, device)
table = deck_tables.table_of(DeckSourceId.main(GameId.MTG))
train_decks = table.split_decks[Split.TRAIN]
stage = StageManager(budget, fixed, dojos, heads, deck_tables.built())
```

```python
index = CardRowIndex.of(card_snapshots)
rows = index.rows_of(GameId.MTG, uuid_bytes)        # int32, -1 = not a card

store = TableStore(TABLE_STORE_ROOT)
table = store.tables_for("card_average.mtg", stamp, SplitTables, build_tables)
```

```python
declaration = MetricDeclaration(
    "card_average",
    MetricSourceSpec(path, GameId.MTG),
    (InputColumn("card", CardColumn("nocab_uuid"), DropExample()),),
    FloatLabel("win_rate"),
    ByCardTier(),
    anchor="card",
)
tensorizer = context.tensorizer
tables = context.table_store.tables_for(
    "metric.card_average",
    tensorizer.stamp_of(declaration),
    SplitTables,
    lambda: tensorizer.tables(declaration),
)
train = tables.splits[Split.TRAIN]       # ExampleTable; inputs by name
```
