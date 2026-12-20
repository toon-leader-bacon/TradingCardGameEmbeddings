# Chunk forest and three-stage mods (draft, 2026-12-18)

Research context: `resident_training.md`, V2, "Chunk resolution" (which
depth trains best is an experiment; this plan builds the machinery so
expansion depth is a knob). Companion plan: `step_planner.md`, which
runs stage 1 on the host. The reader that lets chunks see each other
(self-attention before pooling, `resident_training.md` V2) is its own
plan and is not part of this one.

Goal: a card is a collection of pointers into its own chunk tree in X.
A pointer to the card's root is the embedding of the whole card; a
pointer to a leaf is the embedding of one value; any node in between is
the embedding of that subtree. Which nodes a card's pointers name is
chosen per dojo (its base depth) and per field per step (the mod
chain). v1 (one chunk per top-level field) is base depth 1 with no
expansion; whole-card reading is base depth 0. `WholeCardChunker`
stays for existing whole-card snapshots. In code the word is **depth**,
never "resolution".

## Current contracts this builds on (cited, unchanged unless stated)

- `src/data_refinement/card_chunking/` (README): `CardChunk(key: str |
  None, text: str)`; the `Chunker` Strategy (`kind`, `version`,
  `chunks_of(card) -> tuple[CardChunk, ...]`, `masked_chunk_of(key) ->
  CardChunk`); `FieldChunker`, `WholeCardChunker`, `chunker_of(kind)`;
  `field_text(key, value)` spells `"key":value`; `MASK_TOKEN`.
- `src/data_refinement/snapshots/` (README): a chunk snapshot per
  chunker, three files: `chunks.arrow` (one row per distinct chunk
  text, masked chunks last), `keys.arrow` (the key texts and each key's
  `masked_chunk_id`), `card_chunks.arrow` (per card row its chunk ids),
  stamped with `chunk_stamp_for(card_snapshot, chunker)`.
- `src/utils/chunk_inputs/` (README): `GameChunks(table fp16 [N + 1, d],
  card_chunks int32 [n, C_max], chunk_key_ids int32 [N + 1],
  masked_chunk_ids int32 [K], unknown_row)`; `ChunkTables(registry,
  frozen_stages, games)`; `CardAssembler(tables, extra_slots).assemble(
  game, rows, mods, generator) -> ChunkBatch` (gather first,
  `extra_slots` empty slots after `C_max`, then mods in order, then
  every Unknown-row card's weights reset to 0); the `ChunkMod` Strategy
  (`applied_to(batch, game, tables, generator) -> ChunkBatch`,
  `draws_randomly`, `added_slots`); `ChunkSelection.chosen(batch, ...)`
  reads a `ChunkBatch` (`chunk_selections.py`); `SelectedEdit(selection,
  edit)` and `ChunkEdit.edited(batch, ...)` (`chunk_edits.py`);
  `BorrowChunks` with `BorrowSource.ANY_GAME` reads other games' tables
  (`chunk_slot_mods.py`); key statistics are fitted from
  `card_chunks` (`key_statistics_fit.py`).
- `src/encoder_model/chunked/` (README): `ChunkBatch(vectors float32
  [B, C, d], weights float32 [B, C], key_ids int32 [B, C])`;
  `KeyRegistry` of `(GameId, key)` names.
- `src/dojos/resident/` (README): sizes on the host, which rows fill
  the positions may be drawn on the device; no device read while
  building an order. A segment's chain is a `StagedChain` from the
  dojo's `DojoChains` (one composed chain per segment game and split,
  `dojo_chains.py`), built by `DojoBuildContext.dojo_chains(spec, task)`
  (`dojo_building.py`).
- `src/utils/chunk_inputs/` (README, "Stages"): `ModStage` on every
  `ChunkMod`; `StagedChain(size_mods, pointer_mods, vector_mods)`
  holding today's `ChunkMod`s; `staged_chain_of` refuses a chain out of
  stage order; the shared suites (`shared_suites.py`, the run's
  `shared_augmentations:` section) with each `DECK_MASKS` game's
  built-in suite.
- `OrderComposer.batch_of` runs each segment's mods at that game's own
  width (`C_max + extra_slots`), then widens to the run's `chunk_width`
  (`src/training/resident/order_composition.py`).

## Part 1: the chunk forest

### Shape

Each card is a tree of chunks; X for a game is the forest of its
cards' trees, with identical subtrees shared (chunk ids are per
distinct text, as today).

- **Depth 0 (the root):** the whole card, `serialize_card_to_json(card)`,
  key None (`NO_KEY`), as `WholeCardChunker`'s chunk today. Encoded
  like every node: one long text per card.
- **Depth 1:** one child of the root per top-level key, spelt
  `field_text(key, value)`. Exactly today's field chunks (same text and
  key, so feature cache entries and `FixedKeys` configs carry over).
- **Deeper:** a dict value has one child per key; a list that holds any
  dict or list has one child per element. Scalars, lists of scalars and
  empty containers are leaves.

A deeper node's text is its **concrete path** plus its value, key and
value together: `"attacks[1]":{"name":...,"cost":[...]}`,
`"attacks[1].cost":["Fire","Colorless"]`. Its **key** is the path with
list indices replaced by a wildcard: `attacks[*]`, `attacks[*].cost`.
Path segments below depth 1 escape `.`, `[` and `]` inside JSON keys,
so two paths never spell the same key; a top-level key that holds one
of these characters keeps today's spelling and is not expandable. The
key registry holds the wildcard keys, so one key id selects the same
field on every card however many list items it has.

A node's children depend only on its text (the text carries the
concrete path and the value), so child edges are stored per chunk id,
not per card. A node's **frontier at depth k** is the set of nodes k
levels below it, plus any leaf reached sooner (a leaf is its own
frontier at every depth).

A deeper node's text is no longer a substring of the card's text; the
card_chunking README's invariant and `CardChunk.key`'s docstring ("the
top-level key") change with the tree chunker.

### Chunker

The `Chunker` Strategy gains `chunk_tree_of`; a new tree chunker (new
`ChunkerKind`, own `version`) builds whole trees, `FieldChunker`'s are
its fields with no root and no children, and `WholeCardChunker`'s is
its one chunk. `chunks_of(card)` stays as today for those two chunkers;
for the tree chunker it is the depth-1 chunks. Readers of canonical
cards (below) take the frontier at their base depth from the tree.
Boundary (precise; names open):

```python
@dataclass(frozen=True)
class ChunkNode:
    """One node of a card's chunk tree."""
    key: str | None      # wildcard path, e.g. "attacks[*].cost"; None at the root
    text: str            # concrete path + value, what the encoder reads
    parent: int | None   # index of the parent in the tree's nodes; None for a top node
                         # (the root; each field in FieldChunker)

class Chunker(ABC):
    def chunk_tree_of(self, card: GenericCard) -> tuple[ChunkNode, ...]:
        """card's tree, nodes in breadth-first order (top nodes first;
        a tree chunker's depth-1 nodes follow the root, in key order);
        () for an empty raw_content."""
```

The masked chunk of a wildcard key is spelt `"attacks[*].cost":"[MASK]"`
(open until the tree chunker's skeleton).

### Base depth

Every composed chain has a **base depth**: the depth of the nodes a
card's pointers start at before any mod runs (0 = the root, 1 = the
top-level fields, k = the root's frontier at depth k, -1 = every leaf of
the card, the root's frontier at full depth). It is set per dojo in
config (default 1). A run-level canonical base depth (default 1)
serves the readers of canonical cards: the evaluation module, the live
`embed` path, round scoring and the final check. Before the step
planner (build steps 1-2, on the device) only base depths 0 and 1 exist
(`card_roots` and `card_chunks`). With the planner every reader goes
through it (round scoring and the final check as planned dojos over a
fixed card list, `step_planner.md`), so any base depth, -1 included,
serves training and scoring alike; `embed` builds the frontier at the
canonical depth from each card's tree on the host. Setting the
canonical depth equal to a depth experiment's training depth keeps its
scores free of a train/score depth gap; a run whose dojos train at
several depths is scored at the one canonical depth (logged).

A depth is parsed once into one type, shared by base depth and
`ExpandFields`' `depth` (which counts levels below the selected node):

```python
@dataclass(frozen=True)
class Levels:
    count: int        # >= 0; the frontier this many levels down

@dataclass(frozen=True)
class AllLeaves:
    """The frontier at full depth: every leaf below the node."""

FrontierDepth = Levels | AllLeaves   # config spells AllLeaves as -1
```

### Snapshot and X

The chunk snapshot for the tree chunker stores, beside today's files
(whose `card_chunks.arrow` stays each card's depth-1 ids): per card row
its root chunk id, and each distinct chunk's children (CSR over chunk
ids). Masked chunks: one per wildcard key, as today per key. Every node
is encoded into the table (durably, through the feature cache, as X is
today).

On the device, X gains one table and is otherwise unchanged in kind:
the table (now holding every node), `card_roots int32 [n]` (base depth
0), `card_chunks [n, C_max]` (base depth 1), `chunk_key_ids` and
`masked_chunk_ids`. The device `card_roots` and `card_chunks` are
interim only (build steps 1-2, where the device gathers rows); once the
planner writes every step's ids (`step_planner.md`, build step 2) they
leave the device, and only the table and `chunk_key_ids` stay. The Unknown row's card has no chunks (all pad), as
today. The rest of the forest's structure is host-only, since only the
host expands: the step planner's `ForestShapes` (`step_planner.md`,
run-wide ids), built from the same snapshot, hold per card its root id
and per chunk its children and its frontier size at each depth
`0..D_max` (`D_max` the deepest tree).

Key statistics (`KeyMeanBlend`, `KeyScaledNoise`, the model's
`KeyNormalization`) are fitted over each TRAIN card's whole forest,
each node counted once per card, so a deeper key has its own moments
rather than the global fallback.

### Run-wide chunk ids

A chunk id (a pointer) means the same node everywhere in a run: a
borrowed chunk (`ANY_GAME`) or a multi-game step puts several games'
chunks in one buffer. One run-wide id space, each
game's ids offset by its start in one run-wide table `[sum N + 1, d]`,
one shared pad id, each game's Unknown card all pad, one run-wide
device `chunk_key_ids`, and each game's `masked_chunk_ids` holding
run-wide ids; the host `ForestShapes` are built run-wide. Stage-2 mods
still read the
segment's own game's tables (`MaskEdit` reads the segment game's masked
ids, so a chunk borrowed from another game stays unmasked, as today).

### Open in part 1

- **Measured** (`experiments/2026-12-19_chunk_forest_shape`,
  concluded 2026-12-19, 18 binders, 107,612 cards):
  - The cards are nearly flat. 13 of 18 games have no node below depth
    1. Depth comes from MTG (`legalities` on most cards; `card_faces`
    on 896 cards, up to 20 leaves), Pokemon (`attacks`, `abilities`,
    `weaknesses`, `resistances`; 85% of cards reach depth 3), Slay the
    Spire 2 (5 levels on one card), Hearthstone `runeCost` and Flesh
    and Blood `back_face`.
  - X holding every node is 363,547 rows, 0.52 GiB (d 768, fp16),
    against 0.45 GiB for today's roots plus fields: the forest adds
    15.5%. No depth cap is needed; no key passes 32 leaves at p99.
  - Concrete-index texts are 1.02-1.11× the wildcard-spelt count. No
    top-level key holds `.`, `[` or `]`, and no deeper key needs
    escaping today.
  - Long text fields (oracle, attack and ability text) stay whole
    leaves under this definition, so the forest gives little
    granularity below the field. Text-level splitting (sentences) is
    not part of this plan; whether to add it is open.
- The key registry and AbsentKeyFill assume one chunk per key per card
  (`chunk_slot_mods.py`, AbsentKeyFill's note); a wildcard key repeats
  on a card (one chunk per list item). Measured: this happens only for
  MTG `card_faces[*]` (up to 5 per card) and Pokemon `attacks[*]` (up
  to 4, on 60% of cards with attacks) and `abilities[*]`.

## Part 2: three stages of mods

### Shape

```
card rows (host, from a dojo's cursor)
  -> stage 1: size-changing mods on each card's chunk ids     (host)
  -> stage 2: pointer mods on chunk ids and weights            (host)
  -> stage-3 selections: which slots each vector mod edits     (host)
  -> copy to the device; one gather from X
  -> stage 3: vector edits on the selected slots               (device)
  -> the model
```

This is the one path every dojo, round scoring and the final check take
once the step planner lands (`step_planner.md`, "One path"). Before
then (this plan's build steps 1-2) every stage runs on the device as
today's `ChunkMod`s, in the composed stage order; that interim exists
only inside the development branch and is deleted with the old path.

### Contract

```python
class ModStage(Enum):
    SIZE_CHANGING = 1   # changes a card's chunk count
    POINTER = 2         # keeps the count; edits chunk ids and weights
    VECTOR = 3          # keeps the count; edits vectors and weights

class SizeMod(Protocol):
    """A stage-1 mod."""
    stage: ModStage                 # SIZE_CHANGING
    draws_randomly: bool
    def planned(self) -> PlannedMod: ...          # host form (step_planner.md)

class PointerMod(Protocol):
    """A stage-2 mod."""
    stage: ModStage                 # POINTER
    draws_randomly: bool
    def planned(self) -> HostPointerMod: ...      # host form (step_planner.md)

class VectorMod(Protocol):
    """A stage-3 mod: the host chooses its slots, the device edits them."""
    stage: ModStage                 # VECTOR
    draws_randomly: bool
    def selection(self) -> HostSelection: ...     # host: which slots (step_planner.md)
    def device_edit(self) -> VectorEdit: ...      # device: the edit on those slots

```

`StagedChain` (built, `staged_chain.py`) changes its field types from
`tuple[ChunkMod, ...]` to these three protocols when the host forms
land.

Each selection (rate, count, key groups including deck key groups,
fixed keys, and subtree widening) exists once, in numpy, on the host;
today's torch selections and pointer mods are deleted with the old
path, so no mod has two implementations at merge. `ExpandFields` has
only a host form. `added_slots` and `CardAssembler.extra_slots` are replaced
by the step's width limit (`W_max`, `step_planner.md`), and then by the
step-wide slot budget alone (`packed_slots.md` removes `W_max`).

**Stage rule** (built: chunk_inputs README, "Stages"). What remains is
ExpandFields' part of composition.
An augmentation's expansion runs before a task's mask (stage 1 before
stage 2), and subtree masking keeps the mask correct at whatever depth
the expansion left. `DojoBuildContext.dojo_chains` refuses two ExpandFields across
all sources, and it replaces
the chain's ExpandFields with a new one that holds the composed chain's
fixed-key masked keys (`ExpandFields.skipping(keys) -> ExpandFields`,
a new value; mods never mutate). So `SizeMod.planned()` takes no
argument: the ExpandFields in a composed chain already knows the keys
it skips. The run's chain table holds composed chains, one per (dojo, segment
game, split).

### Chain sources: dojo, game and every-card suites

Built (`src/dojos/resident/README.md`, "Chain sources";
`src/training/resident/README.md`, `shared_augmentations:`). Still to
build, with base depth and ExpandFields:

Rules where a shared suite meets a dojo that cannot take it:

- **Base depth 0.** A key-selected mask at the root hides the whole
  card (the ancestor fallback), and `KeyGroupSelection` refuses a
  whole-card run. So a dojo at base depth 0 runs without the shared
  suites, as if `shared_augmentations: off`, and assembly logs it.
  Today the rule is per run: a whole-card run builds no shared suites
  (`shared_suite_building.py`); base depth per dojo (build step 2)
  makes it per dojo.
- **ExpandFields.** Before the step planner (build steps 1-2) no chain
  may hold ExpandFields (it has a host form only), shared suites
  included. A dojo whose own augmentation holds ExpandFields while a
  shared suite does too is refused at config (two ExpandFields), naming
  both chains.

### Placement of today's mods

Built: every mod's `stage` (chunk_inputs README, "Stages"). To come:

| Mod | Stage |
|---|---|
| ExpandFields (new) | 1 |
| Compact or remove chunks (future) | 1 |
| Vector-level mask (future) | 3 |

### Subtree masking

Selecting a key selects its whole subtree. Key selections
(`FixedKeysSpec`, `DeckKeyGroupsSpec`) widen each key group to its
descendant keys (`attacks` -> `attacks`, `attacks[*]`,
`attacks[*].cost`, ...) when the selection is built, after the groups
are sorted by name, so group order is the same in field and tree runs.
The widening uses two registry tables built once per run: each key's
descendants, and `ancestor_in_group [G, K] -> key id` (for each group,
the selected key a slot's key falls under). ExpandFields' own key
selection is not widened.

A masked subtree reads as one pointer to the selected key's masked
chunk: per card and selected key, the first slot in slot order whose
key falls under that key takes the selected key's masked chunk; every
other slot under it drops to weight 0. So a card's own subtree, a
filled chunk and a same-game borrowed chunk of that key all collapse to
one masked chunk, and a masked field reveals neither its children's
count nor their names. This edits ids and weights, so it is a stage-2
mod.

A selected key deeper than a card's pointers reach (`attacks[*].cost`
on a card whose pointer is `attacks`) has no slot of its own, and its
text sits inside an ancestor's chunk. The selection widens to
ancestors too, so the nearest ancestor the card holds is masked: the
dojo's field is always hidden, at the finest depth the card's pointers
allow. At base depth 0 that ancestor is the root, which hides the whole
card, so a masked-field dojo with base depth 0 is refused at assembly.

`MaskedFields` in a tree run masks each label's own wildcard path (not
its top-level key, as `of_paths` collapses it today), so a dojo that
names `attacks[*].cost` hides the costs and shows the rest of each
attack wherever the card is expanded that far.

Every stage keeps today's rules: a new value returned, draws only from
the caller's generator, no device read. Subtree masking is built on the
host with the planner (`step_planner.md`), since only deeper pointers
need it: a field run has no deeper keys, and a masked-field dojo at
base depth 0 is refused.

### Stage-1 mods in a tree run

- **ExpandFields (new).** Selects ids (rate, count or fixed keys) and
  replaces each selected id by its frontier ids `depth` levels down
  (`depth` a `FrontierDepth`: a number, or -1 for every leaf). It never expands inside a key the
  composed chain's fixed-key masks select (that subtree collapses to
  one chunk anyway, so expanding it only spends width on hidden text);
  expanding the masked key's ancestors is allowed, which is how a deep
  masked key gets its own slot. ExpandFields sits in augmentation
  chains only, so TRAIN steps are expanded while validation and scoring
  read at the dojo's base depth. Only fixed-key masks are skipped:
  a rate- or count-selected mask is decided after stage 1 (in stage 2),
  so the expansion cannot know its choice. Its own selection is rate, count or
  fixed keys; deck key groups are refused (no use for expanding the
  deck-defining field, which the game suites mask). A composed chain holds at most one
  ExpandFields (`DojoBuildContext.dojo_chains` refuses two).
- **AbsentKeyFill.** A key counts as present when the key or any of its
  descendant keys is on the card, so a field expanded into children is
  not filled again.
- **BorrowChunks.** Borrows nodes at a configured depth (`depth`,
  default 1) from the lending card's tree.
- Absent cards (the Unknown row, step padding) skip stage 1 and keep
  weight 0; the host writes weight 0 for them after stage 2 as a guard.

## Build order

All on the development branch; the old device path is deleted by
`step_planner.md`'s build step 2, before the branch merges.

1. **Stages.** Built (2026-12-19, branch `chunk_refactor`).
2. Built so far (branch `chunk_refactor`): the tree chunker
   (`card_chunking/card_tree.py`, `TreeChunker`), the snapshot's tree
   columns (format 2), `card_roots`, base depth per dojo and the model's
   canonical depth (0 or 1; `FrontierDepth`), all in the READMEs. Still
   to build in this step: key statistics over the whole forest, and the
   key descendant and ancestor tables.
   **Tree chunker, snapshot and forest X**, per game as today (run-wide
   chunk ids come with the planner, `step_planner.md` build step 2, so
   no device code is adapted to them only to be deleted), the depth-1
   view kept and `card_roots` added (device copies interim only); base depth per dojo and the
   run's canonical base depth (0 or 1 until the planner); key statistics
   over the whole forest; the descendant and ancestor tables (host data
   the planner's subtree masking reads). Field runs stay bit-identical
   (depth-1 texts are unchanged, and a field run has no deeper keys).
   Usable at once for base depth 0 vs 1 (whole card vs fields); deeper
   pointers, base depth -1 and subtree masking come with the step
   planner (`step_planner.md`, which follows these two steps).

## Open

- Measured (part 1, "Open in part 1"): starting `W_max` and `P_max`
  are in `step_planner.md` and `packed_slots.md`.
