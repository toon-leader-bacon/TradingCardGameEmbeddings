# tensor_tables

Refined data as tensors for the resident dojos (`../resident/`). Here:
the shared deck tables, one deck source's decks as card rows, built once
per run and read by every dojo that names the source. The metric tables
(declarations, the tensorizer, the table store) join this container with
the resident metric dojos (`plans/resident_metric_dojos.md`).

## Files

- `deck_source.py`: `DeckSourceId(game, box)`, a game plus a deck box
  catalog name (`../../data_refinement/deck_box/deck_box_catalog.py`).
  `DeckSourceId.main(game)` is the game's main box (full, completed decks
  only); `deck_box_path()` asks the catalog for the live box's path
  (`KeyError` for an unknown name); `label()` is `"mtg"` or `"mtg/<box>"`
  for logs and errors. A plain value: it opens nothing. Its own module
  because the dojo contract (`ResidentDojo.deck_sources()`) names it.
- `deck_table.py`:
  - `DeckTable`: one source's decks in CSR form. Host, read-only:
    `host_offsets` (int64 `[decks + 1]`), `split_decks` (per split, the
    deck ids in it, ascending), `host_visible_counts` (per split, int32
    `[decks]`), and `host_card_rows` (a view of the pinned card rows,
    for build-time host work). On the current tier: `offsets`, `card_rows` (int32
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
  - `DeckSnapshotShelf`: what opens deck snapshots and deck splits once
    per process; `CardShelf` (`../../training/dojo_recipes/`) satisfies
    it.

## How it works

Within each deck, entries (one per distinct card; copy counts are not
kept) are ordered by card tier, `holdout.TIER_ORDER` (TRAIN, VALIDATION,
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
the build makes is the int32 card rows. The same pass counts each
deck's entries per rank, which gives every split's visible counts. A
per-entry array added later (copy counts) is gathered in the same loop.
MTG's main box (176M entries, 7.1M decks) builds in about 25 s and
takes 0.79 GiB on the device.

Deck splits come from the shelf's `DeckSplitIndex`
(`../file_managers/deck_split_index.py`, cached on disk), so a run does
not hash every deck again.

## How to run

```python
deck_tables = DeckTables(CardShelf(), card_snapshots, holdout, device)
table = deck_tables.table_of(DeckSourceId.main(GameId.MTG))
train_decks = table.split_decks[Split.TRAIN]
stage = StageManager(budget, fixed, dojos, heads, deck_tables.built())
```
