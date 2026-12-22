# Packed slots and the chunk budget (draft, 2026-12-18)

Depends on the chunk forest and the three mod stages (built; host forms in `step_planner.md`) and
`step_planner.md` (the host planner; built after its build steps
1-3). This
plan replaces the padded `[B, W]` layout with one packed list of slots
per step, so cards trade slots against a step-wide budget `P_max`.

## Goal

A step's VRAM is set by `P_max`, the chunk slots every card of the
step shares; it is the one batch-size knob. `B_max`, the card count, is
a capacity sized for the card-side cost (mostly the context stage), not
a training knob. A narrow card leaves its unused slots to a wide one;
there is no per-card width limit. The planner spends the slots in three
passes: whole examples up to a reserve, `ExpandFields` expansions into
the reserve (and any other room the first pass left), then more whole
examples into whatever is left. The GPU
copies, gathers, applies vector edits to slots the host chose, and runs
the model. A probe step at assembly measures the peak VRAM of a full
step.

## Current contracts this builds on (cited)

- `src/encoder_model/chunked/` (README): `ChunkBatch(vectors float32
  [B, C, d], weights float32 [B, C], key_ids int32 [B, C])`, checked from
  metadata; the `ChunkReader` Strategy (`MeanChunkReader`,
  `QueryChunkReader(input_dim, num_queries)`, PMA-K with `log(weight)`
  added to the scores; every reader ignores order, excludes weight-0
  chunks and gives zeros for a card with no weight); `KeyNormalization`
  (per vector, by key id); `CardGroups(group_ids [B], copies [B])`; the
  `ContextStage` on `[B, D]`; `ChunkedCardModel.forward(batch, groups)`
  and `embed(cards)` (the isolated view).
- `src/utils/chunk_mods/` (README): `RateSelectionSpec`, `CountSelectionSpec`,
  `KeyGroupSelection` / `DeckKeyGroupsSpec`, `FixedKeysSpec`;
  `KeyMeanBlend`, `KeyScaledNoise` (the edits whose device forms stay
  as `VectorEdit`s).
- `ModStage` (`SIZE_CHANGING`, `POINTER`, `VECTOR`, built,
  `src/utils/step_planning/README.md`) and `StagedChain` (built,
  `src/utils/chunk_mods/README.md`); `SizeMod`, `PointerMod`,
  `VectorMod`, run-wide chunk ids and the chain table (`step_planner.md`).
- `step_planner.md`: `StepLimits(max_cards, max_width, max_slots)` with
  `P_max = B_max x W_max` required under the padded layout;
  `ExampleCursor` (`peek`, `advance`, `position`, `rewind`);
  `StepPlanner.plan(candidates, seeds, into) -> StepFill` (one child
  generator per host stage, spawned from `seeds`);
  `HostCardChunks(offsets, chunk_ids, weights, games, absent)` (host
  CSR); `SizeMod.decided / written`; `HostPointerMod`,
  `HostSelection`, the vector mod table and `VectorEdit`; `StepBuffers`
  (`chunk_ids`, `weights` `[B_max, W_max]`, `vector_selections [V,
  B_max, W_max]`, rows, copies, group ids, absent, segment arrays); the
  width clamp; the one path (every dojo, round scoring and the final
  check planned); per-request generators from `SeedSequence((run seed,
  phase index, step))`, one child for stage 1 and one for stage 2 with
  the stage-3 selections.

## Part 1: the packed batch

### Contract

```python
@dataclass(frozen=True)
class ChunkBatch:
    """B cards over P packed slots, card-major: card i owns slots
    [card_offsets[i], card_offsets[i + 1]). Slots past card_offsets[B]
    are padding and belong to no card. Built only by of(...)."""
    vectors: torch.Tensor       # float32 [P, d]
    weights: torch.Tensor       # float32 [P] in [0, 1]; 0 for padding and dropped slots
    key_ids: torch.Tensor       # int32 [P]
    card_offsets: torch.Tensor  # int32 [B + 1]; non-decreasing, [0] == 0, [B] <= P
    slot_cards: torch.Tensor    # int32 [P]; derived from card_offsets, B for padding slots

    @classmethod
    def of(cls, vectors, weights, key_ids, card_offsets) -> "ChunkBatch":
        """Derive slot_cards on the device (fixed shape, no device read)
        and check shapes, dtypes and devices from metadata."""

    @property
    def card_count(self) -> int: ...   # B, from card_offsets' shape
```

`card_offsets` is the one source; `slot_cards` is derived once, in `of`.
The offsets' values are checked on the host, where they are written
(the planner, the packers below), never on the device.

Every step's batch has the run's fixed shapes, `P = P_max` and `B =
B_max` (cards past a step's last real card have empty slot ranges), so
one compiled graph still serves the run. `W_max` is removed: no
tensor has a per-card width, and the step-wide budget already stops one
card from taking the step. (A reader whose cost grows with a card's
width squared, such as the chunk self-attention reader, may bring a
per-card cap back as its own rule; see "Open".)

### Readers and the rest of the model

The `ChunkReader` signature is unchanged (`ChunkBatch -> [B, D]`) and so
are its rules (order ignored, weight-0 slots excluded, zeros for a card
with no weight). `MeanChunkReader` and `QueryChunkReader` reduce per
card at fixed shapes, with no device read; padding slots reach no card.
`KeyNormalization` works per slot, unchanged. `CardGroups`, the
`ContextStage` and everything after the reader are unchanged (`[B]`,
`[B, D]`).

### Producers

Every batch the model sees is packed.

- **Every planned step** (every dojo, dojo scoring, round scoring and
  the final check; `step_planner.md`, "One path"): the planner writes
  packed host buffers (Part 2).
- **`embed(cards)`** packs on the host from each card's chunks (no
  padding inside a card) and pads to its own batch's size (the live path
  is not compiled to the run's shapes).

## Part 2: the packed step buffers

Stages 1 and 2 and the stage-3 selections already run on the host
(`step_planner.md`, "Stages 2 and 3 on the host"); this part only
changes the layout they write. `VectorEdit.edited` takes the packed
batch, with `selected: bool [P]`.

### Step buffers (replacing `step_planner.md`'s step part)

```python
class StepBuffers:
    """One bay's step part: fixed-shape arrays in one pinned block."""
    chunk_ids: np.ndarray          # int32 [P_max]; run-wide ids, shared pad where empty
    weights: np.ndarray            # float32 [P_max]; after stage 2
    card_offsets: np.ndarray       # int32 [B_max + 1]
    vector_selections: np.ndarray  # bool [V, P_max]; stage-3 selections, run vector mod table order
    rows: np.ndarray               # int64 [B_max]
    copies: np.ndarray             # float32 [B_max]
    group_ids: np.ndarray          # int32 [B_max]
    absent: np.ndarray             # bool [B_max]
    segment_bounds: np.ndarray     # int64 [S_max + 1]; segment s is cards [b[s], b[s+1])
    segment_games: np.ndarray      # int16 [S_max]
    segment_chains: np.ndarray     # int32 [S_max]
    segment_count: np.ndarray      # int32 [1]
```

Key ids stay derived on the device (`chunk_key_ids[chunk_ids]`).

## Part 3: the budget

`P_max` binds. The limits become:

```python
@dataclass(frozen=True)
class StepLimits:
    max_slots: int   # P_max: chunk slots per step; the batch-size knob
    max_cards: int   # B_max: card capacity per step; sized for the card-side cost
```

`max_width` and the width clamp go. `B_max` stays because cards are not
free: each costs a head pass and a loss row, and `GroupAttention` runs
over the step's cards as one sequence with a `[B, B]` bias, so its
memory grows with `B_max` squared. Under `NoContext` it can be set high,
so that `P_max` binds first.

### Mandatory and optional slots

A card's stage-1 slots split in two:

- **Mandatory:** its base-depth pointers plus `BorrowChunks` and
  `AbsentKeyFill` additions.
- **Optional:** `ExpandFields`' extra slots. Refusing a card's
  expansion leaves it at its base depth and changes no other mod's
  count (no later stage-1 mod's added count depends on ExpandFields'
  choices; `step_planner.md`).

### Policy

```python
@dataclass(frozen=True)
class SlotDemand:
    """Every peeked card's stage-1 slot demand, example-major."""
    example_offsets: np.ndarray  # int64 [m + 1]; cards of example i
    mandatory: np.ndarray        # int64 [cards]
    optional: np.ndarray         # int64 [cards]
    bounds: ExampleBounds        # from Candidates.bounds (step_planner.md)

@dataclass(frozen=True)
class Admission:
    kept_examples: int           # a prefix of the peeked examples; the cursor advances by it
    expanded: np.ndarray         # bool [cards]; False past the first pass

class SlotBudgetPolicy(Protocol):
    """How a step's slots are spent; chosen in config."""
    def admitted(self, demand: SlotDemand, limits: StepLimits,
                 generator: np.random.Generator) -> Admission: ...
```

**`ReservedExpansion(reserve)`** (the one built; config
`expansion_reserve`, a fraction `r` in `[0, 1)`, default 0.2). Three
passes over the peeked examples, each a cumulative sum:

1. **Examples.** Keep the longest prefix of whole examples whose cards
   fit `B_max` and whose mandatory slots fit `(1 - r) x P_max`; never
   fewer than `min_examples` (when the peek returned that many; a
   scoring pass's last batch may hold fewer), never more than
   `max_examples`.
2. **Expansions.** Give each card kept in pass 1 that has optional
   slots a random priority, sort by it, and admit the longest prefix of
   that order whose optional slots fit in what `P_max` leaves (the
   first expansion that does not fit ends admission).
3. **Top-up.** Extend the pass-1 prefix with further whole examples,
   unexpanded, while their cards fit `B_max`, their mandatory slots
   fit what is still left, and the count stays within `max_examples`.

The peek is capped by what `P_max` can admit, not only by `B_max`: the
planner peeks `min(B_max // min_rows_per_example, P_max //
min_example_slots)` examples, where `min_example_slots` is
`min_rows_per_example` times the narrowest card's mandatory width at
the chain's base depth (from `ForestShapes`, once per chain). So a high
`B_max` under `NoContext` does not grow the per-step pricing work.

`r` is the one policy knob: `r = 0` fills the step with examples and
leaves expansion the crumbs; a high `r` spends most slots on expansion.
"Cards first" and "expansion first" are two settings of it, not two
Strategies. Since unused peeked examples go back to the cursor, nothing
drawn is wasted. A step's leftover slots are at most part of one
example, except when `B_max` binds first or `max_examples` stops the
step (a fixed-G contrastive dojo stops at G examples, so its group count
holds); those leftovers are what the misfit filler would use
(`step_planner.md`, "Not in this plan").

The planner passes `Admission.expanded` (already width-free here) to
every mod's `written` as `expanded`, and checks written sizes against
`decisions.sizes - refund` (`step_planner.md`, "Stage 1 on the
host").
`StepFill` counts slots used, leftover slots, examples kept in pass 1
and in the top-up, and expansions refused for budget, so a tight `P_max`
or a badly set `r` shows in the log window.

Assembly refuses a run whose drafters cannot fill one step: each
drafter declares `max_rows_per_example`, and `min_examples x
max_rows_per_example x (widest card at the chain's base depth + the
chain's most stage-1 additions) <= (1 - r) x P_max`, and `min_examples x
max_rows_per_example <= B_max`.

### Measuring VRAM: the probe step

`P_max` and `B_max` are config values. Starting `P_max` from the
measured forest (`experiments/2026-12-19_chunk_forest_shape`, B = 1,024 × the largest
mean width over games, rounded up to a power of two): 16,384 at base
depth 1 (Digimon, mean 14.3) and 32,768 at full expansion (Pokemon, mean
16.5; the measured need is about 16,900, so the rounding roughly
doubles it). At assembly, after the
StageManager has placed its first window and the fixed bytes are
declared, the trainer runs one probe step at full shapes: every slot
and card real, the run's largest context-stage groups, forward,
backward and optimizer step, on throwaway rows. The model's parameters
and the optimizer's state are snapshotted before the probe and restored
after it, and the probe draws from its own device generator, so the
run's weights and random streams are the same as without it. It records the peak device memory
(`torch.cuda.max_memory_allocated`) and logs it beside the device's
total and the StageManager's resident bytes. The run is refused when
the peak plus the largest window the StageManager may stage passes the
device's memory, so a `P_max` set too high fails at assembly, not in
round 3. The probe's peak is also recorded with the run's hardware
utilization numbers.

## Build order

1. **Packed `ChunkBatch`** and its producers: the planner's packed
   buffers, `embed`; the packed readers and `VectorEdit`s.
   Acceptance: on the same cards, packed readers and model outputs match
   the padded ones (float tolerance); round-scoring scores unchanged.
2. **Budget.** `P_max` binds, `W_max` removed, `SlotDemand`,
   `ReservedExpansion`, the peek cap, the `StepFill` counters, the probe
   step.

## Open

- The chunk self-attention reader (its own plan) must work on packed
  slots: variable-length attention over `card_offsets`, or a bucketed
  unpack inside the reader; a `[P, P]` block mask is too large at the
  expected `P`. Its cost grows with each card's width squared, so that
  plan may bring back a per-card width cap as its own rule.
- The default `expansion_reserve`, once depth experiments show how much
  expansion helps.
- If profiling shows the host stage 2 too slow, see `step_planner.md`,
  "Open".
