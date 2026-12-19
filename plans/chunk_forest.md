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
  building an order. `ChainPair.for_split(split)`: the task chain, then
  on TRAIN the augmentation chain; a segment's chain is
  `tuple[ChunkMod, ...]` (`orders.py`). Task chains are built in code
  through `DojoBuildContext.built_chain` (`dojo_building.py`);
  augmentation chains are parsed from config (`chunk_mod_parsing.py`).
  `MaskedFields.task_specs()` is `(mask the keys, AbsentKeyFill)`
  (`metric/masked_fields.py`).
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

@dataclass(frozen=True)
class StagedChain:
    """A chain split by stage. Built from a flat chain by staged_chain_of,
    which refuses mods out of stage order."""
    size_mods: tuple[SizeMod, ...]
    pointer_mods: tuple[PointerMod, ...]
    vector_mods: tuple[VectorMod, ...]
```

Each selection (rate, count, key groups including deck key groups,
fixed keys, and subtree widening) exists once, in numpy, on the host;
today's torch selections and pointer mods are deleted with the old
path, so no mod has two implementations at merge. `ExpandFields` has
only a host form. In build steps 1-2, before host forms exist,
`StagedChain`'s fields hold today's `ChunkMod`s (typed `tuple[ChunkMod,
...]` there). `added_slots` and `CardAssembler.extra_slots` are replaced
by the step's width limit (`W_max`, `step_planner.md`), and then by the
step-wide slot budget alone (`packed_slots.md` removes `W_max`).

**Stage rule.** `staged_chain_of(mods)` builds a `StagedChain` from a
flat chain and refuses mods out of stage order. Every chain goes
through it, config-parsed (augmentation and the shared suites) and
code-built (task, through `DojoBuildContext.built_chain`) alike. A
segment's sources are then composed by one function,
`composed_chain_of(sources, split) -> StagedChain` ("Chain sources"
below), stage by stage: every source's stage 1 in source order, then
every source's stage 2, and so on. `ChainSources` replaces `ChainPair`
(`ChainPair.for_split` becomes `composed_chain_of`); `DojoBuildContext`
builds each dojo's sources per segment game.
So an augmentation's expansion or borrowing runs before a task's mask,
and subtree masking keeps the mask correct at whatever depth the
expansion left. Composition is where the rules that span both chains
live: it refuses two ExpandFields across all sources, and it replaces
the chain's ExpandFields with a new one that holds the composed chain's
fixed-key masked keys (`ExpandFields.skipping(keys) -> ExpandFields`,
a new value; mods never mutate). So `SizeMod.planned()` takes no
argument: the ExpandFields in a composed chain already knows the keys
it skips. The run's chain table holds composed chains, one per (dojo, segment
game, split).

### Chain sources: dojo, game and every-card suites

A segment's TRAIN chain has four sources, every one through
`staged_chain_of`:

1. **task:** the dojo's required mods (a mask, a fill), code-built.
2. **dojo augmentation:** the config chain the dojo names
   (`augmentation:`), as today.
3. **game suite:** the default augmentations of the segment's game.
4. **every-card suite:** augmentations for every card of every game.

The game and every-card suites add to a dojo's own mods; they never
replace them. All three augmentation sources run on TRAIN only, as
augmentation does today; validation and scoring run the task chain
alone. A chunk borrowed from another game gets the segment's game suite
(the segment's chain is the only one that runs on it).

```python
@dataclass(frozen=True)
class ChainSources:
    """What one segment's chain is composed from."""
    task: StagedChain
    dojo: StagedChain        # empty when the dojo names no augmentation
    game: StagedChain        # empty when the game has no suite, or the dojo opts out
    every_card: StagedChain  # empty when the run has none, or the dojo opts out

def composed_chain_of(sources: ChainSources, split: Split) -> StagedChain:
    """Stage by stage, sources in the order above within each stage;
    TRAIN takes all four, other splits the task only. Refuses two
    ExpandFields across the sources."""
```

Config, in the run file beside `chunk_mods`:

```yaml
shared_augmentations:
  every_card: light_drop        # a chunk_mods chain name; default none
  games:
    mtg: mtg_heavy              # replaces mtg's built-in default
    gundam: none                # no game suite for gundam
```

Each game with a `DECK_MASKS` entry (`src/utils/chunk_inputs/deck_masks.py`)
has a built-in game suite, the resident spelling of the object path's
`DEFAULT_AUGMENTATIONS` (`src/dojos/augmentation_defaults.py`): its deck
mask on one deck key group per card, drawn by its chance
(`DeckKeyGroupsSpec`, the resident form of `WeightedFieldMaskSpec`),
then a 10% chance of one more random key masked (`RandomKeyMaskSpec(0.1)`;
the selection for "one key with a chance" is skeleton detail). Deck key
groups stay top-level keys on purpose (`deck_key_groups_for` collapses
nested paths): a deck mask hides a whole top-level field, and subtree
masking hides its descendants with it. A game without an entry has no
built-in suite. A dojo turns both shared suites off with
`shared_augmentations: off` (ablations); there is no partial opt-out.

Rules where a shared suite meets a dojo that cannot take it:

- **Base depth 0.** A key-selected mask at the root hides the whole
  card (the ancestor fallback), and `KeyGroupSelection` refuses a
  whole-card run. So a dojo at base depth 0 runs without the shared
  suites, as if `shared_augmentations: off`, and assembly logs it.
- **ExpandFields.** Before the step planner (build steps 1-2) no chain
  may hold ExpandFields (it has a host form only), shared suites
  included. A dojo whose own augmentation holds ExpandFields while a
  shared suite does too is refused at config (two ExpandFields), naming
  both chains.

`MaskedFields.task_specs()` is reordered to `(AbsentKeyFill, mask the
keys)`. The output and random stream are the same: the fill writes each
key's masked chunk, which the mask maps to itself, and draws nothing.

### Placement of today's mods

| Mod | Stage |
|---|---|
| ExpandFields (new) | 1 |
| BorrowChunks | 1 (adds) |
| AbsentKeyFill | 1 (adds) |
| Compact or remove chunks (future) | 1 |
| MaskEdit | 2 (swaps an id) |
| DropEdit | 2 (weight) |
| ShuffleChunks | 2 (order) |
| DimEdit | 3 (weight, beside whitening) |
| KeyMeanBlend (regress to mean), KeyScaledNoise | 3 |
| Vector-level mask (future) | 3 |

The order between stages is enforced; within a stage mods run in the
order the chain lists them, and no order is enforced or preferred.
Pointer mods act on the pointers a card holds; none tracks where a
pointer came from.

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
  ExpandFields (`composed_chain_of` refuses two).
- **AbsentKeyFill.** A key counts as present when the key or any of its
  descendant keys is on the card, so a field expanded into children is
  not filled again.
- **BorrowChunks.** Borrows nodes at a configured depth (`depth`,
  default 1) from the lending card's tree.
- Absent cards (the Unknown row, step padding) skip stage 1 and keep
  weight 0; the host writes weight 0 for them after stage 2 as a guard.

### Behaviour changes from stage-by-stage composition

Composition changes the order only where a stage-2/3 mod used to
precede a stage-1 mod. Three cases change:

- Masked fields plus a borrowing augmentation: a same-game borrowed
  chunk of a masked key is now masked (in build step 1, as a second
  masked chunk; once subtree masking lands with the planner, collapsed
  into the key's one masked chunk, so it drops to weight 0), where today
  it stays unmasked as noise
  (`masked_fields.py` docstring, rewritten with the change).
- Self-pair variants plus a borrowing augmentation: a count-selected
  edit now sees the borrowed chunks.
- The chain `jittered` (dim, blend, noise, borrow, shuffle) is out of
  stage order (borrow is stage 1, dim stage 3) and is reordered to
  borrow first. It is a self-pair and
  misfit variants chain (`contrastive_dojo_parsing.py`,
  `contrastive_specs.py`) as well as the documented augmentation
  example (`chunk_mod_parsing.py` docstring, the chunk_inputs README,
  `test_chunk_mod_parsing.py`), so those dojos' variants and draw order
  change.

Every other chain is unchanged. Separately, the built-in game suites
are on by default, so every TRAIN chain of a game with a `DECK_MASKS`
entry gains its deck masks; the golden tests run with every dojo's
`shared_augmentations: off`.

## Build order

All on the development branch; the old device path is deleted by
`step_planner.md`'s build step 2, before the branch merges.

1. **Stages.** `ModStage` on every mod; `staged_chain_of` and
   stage-by-stage composition over `ChainSources`; the game and
   every-card suites (`shared_augmentations:`, the built-in game suites
   from `DECK_MASKS`); `MaskedFields` reordered; `jittered`
   reordered. `StagedChain`'s fields hold today's `ChunkMod`s, all on
   `ChunkBatch`, on the device. Golden test: identical batches under
   fixed seeds for every chain pair not in the three cases above;
   explicit tests for those. Cherry-pickable to `main` on its own.
2. **Tree chunker, snapshot and forest X**, per game as today (run-wide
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
